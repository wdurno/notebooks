"""Read source frozen features with the current-context conditioning contract."""

from collections.abc import Mapping

import torch

from numerical_experiment.picar_alignment_coverage.data import TensorRows


class CurrentContextRows(TensorRows):
    """Reuse all source visual tokens and broadcast only the last context row.

    The immutable source records/tensors remain untouched. Controls, elapsed
    times and spatial metadata are read by the inherited ``history`` method.
    """

    def semantic(self, record, *, next_history=False):
        key = "next_rows" if next_history else "rows"
        if not isinstance(record, Mapping) or key not in record:
            raise ValueError(f"missing frozen history: {key}")
        rows = record[key]
        if not isinstance(rows, (list, tuple)) or not 1 <= len(rows) <= 4:
            raise ValueError("frozen history must contain one to four rows")
        if any(not isinstance(row, Mapping) or "visual" not in row for row in rows):
            raise ValueError("each frozen row requires a visual reference")
        if "context" not in rows[-1]:
            raise ValueError("last frozen row requires a context reference")
        references = [row["visual"] for row in rows] + [rows[-1]["context"]]
        if any(not isinstance(ref, Mapping) or not {"key", "sha256", "bytes"} <= ref.keys()
               for ref in references):
            raise ValueError("malformed frozen tensor reference")
        visuals = [self.get(row["visual"]) for row in rows]
        context = self.get(rows[-1]["context"])
        shape = visuals[0].shape
        if (len(shape) != 2 or min(shape) < 1
                or any(v.shape != shape or not v.is_floating_point() for v in visuals)):
            raise ValueError("frozen visual tokens must have matching nonempty [tokens,width] shapes")
        if context.shape != (shape[1],) or not context.is_floating_point():
            raise ValueError("last context must be a vector matching the visual width")
        if any(v.dtype != context.dtype for v in visuals):
            raise ValueError("frozen visual and context precision must match")
        return torch.stack([torch.cat((v, context[None]), 0) for v in visuals])[None]
