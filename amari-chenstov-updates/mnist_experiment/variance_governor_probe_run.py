"""Immutable resource/fidelity benchmark for Plan 20's bounded H0 repair."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

from mnist_experiment.fisher_memory import artifacts
from mnist_experiment.fisher_memory_regression.runtime import read_json,setup_torch,file_digest
from mnist_experiment.fisher_memory_grid_registration.runner import settings
from mnist_experiment.combined_memory.reproduction.audit import load_checkpoint
from mnist_experiment.variance_governor.config import FAMILY,ROOT,configuration,recipe
from mnist_experiment.variance_governor.runtime import RuntimeBudget,peer_seconds,sources,file_bytes
from mnist_experiment.variance_governor_correlated_probe import benchmark_snapshot


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root",type=Path,default=ROOT)
    parser.add_argument("--root",type=Path,default=FAMILY/"correlated_probe_v1")
    parser.add_argument("--resume",action="store_true")
    args=parser.parse_args(argv)
    cfg=configuration()
    setup_torch(cfg)
    source_id=artifacts._identity(args.source_root)["identity_hash"]
    code=sources()
    for name in ("variance_governor_correlated_probe.py","variance_governor_probe_run.py"):
        path=Path(__file__).parent/name
        code[str(path.relative_to(Path(__file__).resolve().parents[1]))]=file_digest(path)
    identity=dict(protocol="plan20-correlated-probe-v1",allocation_family="plan20",
        role="numerical_probe",source_identity=source_id,sources=code)
    other=peer_seconds(args.root)
    with artifacts.Store(args.root,identity,resume=args.resume,max_active_seconds=36000-other,
            max_bytes=100_000_000_000,free_reserve_bytes=10_000_000_000,
            external_bytes=file_bytes(FAMILY,exclude=args.root)) as store:
        budget=RuntimeBudget(store,other_seconds=other,allocation_seconds=36000.)
        try:
            unit=next(p.name for p in (args.source_root/"units").glob("B--*trajectory-development--grid-0000*"))
            original=load_checkpoint(args.source_root,unit)
            selected=[original["snapshots"][i] for i in sorted(set((0,len(original["snapshots"])//2,len(original["snapshots"])-1)))]
            results=[]
            for index,snapshot in enumerate(selected):
                name=f"snapshot-{index}"
                if store.is_complete(name):
                    results.append(read_json(store.unit_path(name)/"result.json"))
                    continue
                snapshot=dict(snapshot,settings=asdict(settings(cfg,recipe(cfg,"B"))))
                audit=read_json(args.source_root/"units"/f"decision-audit-{index}"/"result.json")
                timing=benchmark_snapshot(snapshot,Q=32,repeats=3,warmup=1,check=budget.check)
                comparison=benchmark_snapshot(snapshot,caps=[audit["selected_cap"]],Q=128,
                    seed=audit["seeds"]["forecast"],repeats=1,warmup=0,check=budget.check)
                cap_index=comparison["correlated"]["caps"].index(audit["selected_cap"])
                predicted=comparison["correlated"]["variances"][cap_index]
                actual=audit["actual_variance"]
                ratio=predicted/actual if actual>0 else None
                result=dict(snapshot_n=snapshot["n"],selected_cap=audit["selected_cap"],
                    correlated_predicted_variance=predicted,actual_variance=actual,
                    predicted_over_actual=ratio,diagonal_predicted_over_actual=audit["cheap_variance"]/actual,
                    within_factor_four=ratio is not None and .25<=ratio<=4,
                    projected_total_seconds=timing["projected_total_seconds"],
                    within_timing_limit=timing["projected_total_seconds"]<=.5,
                    timing=timing,matched_cap_comparison=comparison)
                store.begin(name,dict(kind="correlated_proxy_audit",source_unit=unit,source_snapshot=index))
                store.write_json(name,"result.json",result)
                store.complete(name)
                results.append(result)
                print(json.dumps({k:v for k,v in result.items() if k not in ("timing","matched_cap_comparison")}),flush=True)
            decision=dict(passed=all(x["within_factor_four"] and x["within_timing_limit"] for x in results),
                results=results,criterion="Three saved states within factor four and forecast <= .5 seconds",
                selection_basis="Numerical fidelity and resources only; no predictive-outcome selection")
            if not store.is_complete("decision"):
                store.begin("decision",dict(kind="bounded_numerical_repair_decision"))
                store.write_json("decision","result.json",decision)
                store.complete("decision")
            print(json.dumps(dict(event="probe_complete",passed=decision["passed"],charged_hours=budget.used/3600)),flush=True)
        finally:
            budget.close()
    return 0


if __name__=="__main__":
    raise SystemExit(main())
