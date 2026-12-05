"""Fix10 bounded float64 QR/core-SVD repair of the historical Fisher archive."""

from __future__ import annotations

import copy
import math
import time
from typing import Any

import torch
from torch import Tensor

from numerical_experiment.picar_head_awac.archive import Archive as OriginalArchive
from numerical_experiment.picar_head_awac.archive import _nonnegative
from src.representations import LowRankDiagonalFisher


class Archive(OriginalArchive):
    """Keep F = LL^T + diag(d - rowsum(L**2)) and the original evidence weights.

    Fresh columns are normalized likelihood-score factors (equivalently
    negative NLL-gradient factors). Only compression arithmetic changes. No
    jitter, inverse singular values, or parameter-square matrices are used.
    The caller still owns the retirement/RNG/checkpoint transaction.
    """

    COMPRESSION_METHOD = "fix10_float64_qr_core_svd_storage_v2"

    def __init__(self, diagonal: Tensor, factor: Tensor | None = None, rank: int = 0):
        super().__init__(diagonal, factor, rank)
        eigenvalues, routes = self._spectrum(self.factor)
        self._eigenvalues = eigenvalues
        self._update_diagnostics.update(
            compression_method=self.COMPRESSION_METHOD,
            decomposition_precision="float64",
            decomposition_backends=routes,
            fallback_count=sum(route.endswith(":cpu_fallback") for route in routes),
            fallback_count_total=0,
        )
        self.diagnostics()

    @staticmethod
    def _qr_svd(matrix: Tensor) -> tuple[Tensor, Tensor]:
        # R is at most (rank + chunk_columns)^2; Q is unnecessary for AV_r.
        _, core = torch.linalg.qr(matrix, mode="r")
        _, singular, right = torch.linalg.svd(core, full_matrices=False)
        return singular, right

    @classmethod
    def _decompose(cls, matrix: Tensor) -> tuple[Tensor, Tensor, Tensor, str]:
        if matrix.dtype != torch.float64 or not torch.isfinite(matrix).all():
            raise ValueError("decomposition requires a finite float64 thin matrix")
        route = matrix.device.type + ":qr_core_svd"
        try:
            singular, right = cls._qr_svd(matrix)
        except RuntimeError:
            if matrix.device.type == "cpu":
                raise
            # One bounded retry on a different backend, never a rank-zero rescue.
            matrix = matrix.cpu()
            singular, right = cls._qr_svd(matrix)
            route += ":cpu_fallback"
        if (
            not torch.isfinite(singular).all()
            or not torch.isfinite(right).all()
            or bool((singular < 0).any())
        ):
            raise FloatingPointError("nonfinite or invalid QR/core-SVD output")
        return matrix, singular, right, route

    @classmethod
    def _spectrum(cls, factor: Tensor) -> tuple[Tensor, list[str]]:
        if not factor.shape[1]:
            return torch.empty(0, dtype=torch.float64), []
        _, singular, _, route = cls._decompose(factor.double())
        eigenvalues = singular.square().cpu()
        if not torch.isfinite(eigenvalues).all():
            raise FloatingPointError("factor spectrum overflowed")
        return eigenvalues, [route]

    @staticmethod
    def _lift_storage_factor(diagonal: Tensor, factor: Tensor) -> tuple[Tensor, dict[str, Any]]:
        """Audit storage quantization before entering strict float64 arithmetic."""
        diagonal64, factor64 = diagonal.detach().double(), factor.detach().double()
        energy = factor64.square().sum(1)
        residual = diagonal64 - energy
        integrity = {
            "storage_precision": str(diagonal.dtype),
            "minimum_residual_before_correction": float(residual.min()),
            "negative_residual_mass_before_correction": float((-residual.clamp_max(0)).sum()),
            "roundoff_corrected_rows": int((residual < 0).sum()),
            "tolerance_eps_multiple": 32,
        }
        # The historical rowwise budget belongs to the stored inputs, not to
        # the subsequent QR result. Never increase d to accommodate L rounding.
        tolerance = 32 * torch.finfo(diagonal.dtype).eps * torch.maximum(diagonal64, energy)
        if not torch.isfinite(energy).all() or bool((residual < -tolerance).any()):
            raise ValueError(f"material negative residual at storage boundary: {integrity}")
        bad = residual < 0
        if bool(bad.any()):
            factor64 = factor64.clone()
            scale = (diagonal64[bad] / energy[bad]).sqrt() * (1 - 2 * torch.finfo(torch.float64).eps)
            factor64[bad] *= scale.unsqueeze(1)
        factor64, _ = OriginalArchive._correct_roundoff(diagonal64, factor64)
        integrity["removed_factor_energy"] = float((energy[bad] - factor64[bad].square().sum(1)).sum())
        return factor64, integrity

    @torch.no_grad()
    def update(self, fresh_factor: Tensor, alpha: float, beta: float) -> dict[str, Any]:
        """Compress locally, validate the complete candidate, then publish once.

        Float64 is used across all chunks; alpha and the full fresh diagonal
        are applied once. Truncation moves discarded mass to the residual,
        rather than subtracting it from the full diagonal or trace.
        """
        started = time.perf_counter()
        self._validate(fresh_factor, matrix=True)
        alpha, beta = _nonnegative(alpha, "alpha"), _nonnegative(beta, "beta")
        factor64, storage_integrity = self._lift_storage_factor(self.diagonal, self.factor)
        diagonal64 = alpha * self.diagonal.double()
        fresh_energy = torch.zeros_like(diagonal64)
        # Avoid a second full-size fresh-factor allocation and float32 overflow.
        if beta:
            for chunk in fresh_factor.split(self.FRESH_CHUNK_COLUMNS, dim=1):
                fresh_energy += beta * chunk.double().square().sum(1)
        diagonal64 = diagonal64 + fresh_energy
        if not torch.isfinite(diagonal64).all():
            raise ValueError("updated diagonal overflowed")
        factor = math.sqrt(alpha) * factor64
        tail_trace = 0.0
        largest_discarded = 0.0
        chunks, routes = [], []
        compression_started = time.perf_counter()
        if self.rank and beta:
            for chunk in fresh_factor.split(self.FRESH_CHUNK_COLUMNS, dim=1):
                if not chunk.shape[1]:
                    continue
                chunks.append(chunk.shape[1])
                augmented = torch.cat((factor, math.sqrt(beta) * chunk.double()), dim=1)
                matrix, singular, right, route = self._decompose(augmented)
                routes.append(route)
                retained = min(self.rank, singular.numel())
                discarded = singular[retained:].square()
                tail_trace += float(discarded.sum())
                if discarded.numel():
                    largest_discarded = max(largest_discarded, float(discarded[0]))
                # AV_r preserves exactly zero rows, including degenerate inputs.
                factor = (matrix @ right[:retained].mT).to(self.diagonal.device)
        elif not self.rank:
            tail_trace = float(fresh_energy.sum())
            largest_discarded = None
        compression_seconds = time.perf_counter() - compression_started
        factor, integrity64 = self._correct_roundoff(diagonal64, factor)
        diagonal = diagonal64.to(self.diagonal.dtype)
        factor = factor.to(self.diagonal.dtype)
        if not torch.isfinite(diagonal).all() or not torch.isfinite(factor).all():
            raise ValueError("updated representation overflows storage dtype")
        # A row whose full diagonal underflows to zero cannot retain a factor.
        underflow_rows = (diagonal == 0) & (diagonal64 > 0)
        if bool(underflow_rows.any()):
            factor[underflow_rows] = 0
        factor, integrity = self._correct_roundoff(diagonal, factor)
        representation = LowRankDiagonalFisher(factor, diagonal - factor.square().sum(1))
        eigenvalues, spectrum_routes = self._spectrum(factor)
        routes.extend(spectrum_routes)
        fallback_count = sum(route.endswith(":cpu_fallback") for route in routes)
        candidate = copy.copy(self)
        candidate._diagonal = diagonal
        candidate._representation = representation
        candidate._eigenvalues = eigenvalues
        candidate._solve_cache = None
        candidate._update_diagnostics = {
            **integrity,
            "input_storage_integrity": storage_integrity,
            "float64_integrity": integrity64,
            "storage_underflow_zeroed_rows": int(underflow_rows.sum()),
            "compression_method": self.COMPRESSION_METHOD,
            "decomposition_precision": "float64",
            "decomposition_backends": routes,
            "fallback_count": fallback_count,
            "fallback_count_total": self._update_diagnostics.get("fallback_count_total", 0) + fallback_count,
            "alpha": alpha,
            "beta": beta,
            "fresh_columns": fresh_factor.shape[1],
            "chunk_sizes": chunks,
            "chunk_columns_limit": self.FRESH_CHUNK_COLUMNS,
            "compression_tail_trace": tail_trace,
            "largest_discarded_squared_singular_value": largest_discarded,
            "compression_seconds": compression_seconds,
            "update_seconds": time.perf_counter() - started,
        }
        diagnostic = candidate.diagnostics()
        # Even diagnostic failures/interruptions must precede publication.
        self.__dict__.update(candidate.__dict__)
        return diagnostic

    def diagnostics(self) -> dict[str, Any]:
        """JSON-ready diagnostics of the represented operator, not a dense FIM."""
        with torch.no_grad():
            diagonal = self.diagonal.double()
            energy = self.factor.double().square().sum(1)
            residual = self.residual.double()
            represented = energy + residual
            trace, correlated_trace = float(diagonal.sum()), float(energy.sum())
            eps = torch.finfo(self.diagonal.dtype).eps
            quantum = torch.finfo(self.diagonal.dtype).tiny * eps
            tolerance = 64 * eps * torch.maximum(diagonal, energy) + (self.factor.shape[1] + 2) * quantum
            if (
                not torch.isfinite(represented).all()
                or bool((residual < 0).any())
                or bool(((represented - diagonal).abs() > tolerance).any())
            ):
                raise ValueError("invalid represented Fisher diagonal/residual")
            eigenvalues = self._eigenvalues
            threshold = float(eigenvalues[0]) * max(self.factor.shape) * eps if eigenvalues.numel() else 0.0
            result = {
                **copy.deepcopy(self._update_diagnostics),
                "compression_method": self.COMPRESSION_METHOD,
                "storage_precision": str(self.diagonal.dtype),
                "storage_device": str(self.diagonal.device),
                "rank": self.rank,
                "factor_columns": self.factor.shape[1],
                "realized_rank": int((eigenvalues > threshold).sum()),
                "factor_eigenvalues": eigenvalues.tolist(),
                "trace": trace,
                "correlated_trace": correlated_trace,
                "correlated_trace_fraction": correlated_trace / trace if trace else None,
                "residual_trace": float(residual.sum()),
                "minimum_residual": float(residual.min()),
                "diagonal_max_abs_error": float((represented - diagonal).abs().max()),
                "trace_error": float(represented.sum() - diagonal.sum()),
                "storage_bytes": self._representation.storage_bytes() + self.diagonal.numel() * self.diagonal.element_size(),
            }
            self._finite_diagnostics(result)
            return result

    @staticmethod
    def _finite_diagnostics(value: Any) -> None:
        if isinstance(value, float) and not math.isfinite(value):
            raise FloatingPointError("nonfinite archive diagnostic")
        if isinstance(value, dict):
            for item in value.values():
                Archive._finite_diagnostics(item)
        elif isinstance(value, (tuple, list)):
            for item in value:
                Archive._finite_diagnostics(item)

    @classmethod
    def from_state_dict(
        cls, state: dict[str, Any], device: torch.device | str = "cpu", dtype: torch.dtype = torch.float32
    ) -> Archive:
        # Keep the four historical state keys: the original loader also accepts
        # this state, while cls construction guarantees the repaired subclass.
        diagonal, factor = state["diagonal"], state["factor"]
        load_integrity = None
        if diagonal.dtype == torch.float32 and dtype == torch.float64:
            source = OriginalArchive(diagonal, factor, rank=state["rank"])
            factor, load_integrity = cls._lift_storage_factor(source.diagonal, source.factor)
        archive = cls(diagonal.to(device=device, dtype=dtype),
                      factor.to(device=device, dtype=dtype), rank=state["rank"])
        archive._update_diagnostics.update(copy.deepcopy(state.get("update_diagnostics", {})))
        if load_integrity is not None:
            archive._update_diagnostics["load_storage_integrity"] = load_integrity
        archive.diagnostics()
        return archive
