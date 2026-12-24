"""Verified same-learner assets and checkpoints across a calibration-only repair."""

import csv
from pathlib import Path

from mnist_experiment.fisher_memory import artifacts
from mnist_experiment.fisher_memory_regression.runtime import read_json
from mnist_experiment.combined_memory.reproduction.audit import load_checkpoint
from .runtime import sources


def import_unchanged(store,source,cfg,check=lambda:None):
    source=Path(source).resolve()
    if source==store.root.resolve():
        raise ValueError("reuse source must differ from destination")
    identity=artifacts._identity(source)
    if read_json(source/"resolved_config.json")!=cfg.mapping():
        raise ValueError("reuse changes resolved task or seeds")
    if identity["identity"]["data_hash"]!=store.identity["data_hash"]:
        raise ValueError("reuse changes dataset identity")
    previous=read_json(source/"source_snapshot.json")
    current=sources()
    package="mnist_experiment/variance_governor_stm/"
    for name,digest in previous["sources"].items():
        if name in (package+"run.py",package+"reuse.py"):
            continue
        if name==package+"config.py":
            from .config import ROOT, REPO
            expected="\n".join(f'ROOT = FAMILY / "{ROOT.name}"' if line.startswith("ROOT = FAMILY / ") else line
                for line in previous["text"][name].splitlines())+"\n"
            if expected!=(REPO/name).read_text():
                raise ValueError("reuse changes more than default output root in config")
        elif name==package+"numerics.py":
            from .config import REPO
            if not (REPO/name).read_text().startswith(previous["text"][name]):
                raise ValueError("reuse changes existing Monte Carlo or joint-response mathematics")
        elif name==package+"learner.py":
            from .config import REPO
            expected=previous["text"][name].replace("from .numerics import forecast\n",
                "from .numerics import forecast, forecast_exact\n").replace(
                "        measurement = forecast(model, layout, theta, new_x, new_y, replay_x,\n",
                "        response_forecast = forecast_exact if governed else forecast\n"
                "        measurement = response_forecast(model, layout, theta, new_x, new_y, replay_x,\n")
            if expected!=(REPO/name).read_text():
                raise ValueError("reuse changes the parent learner beyond governed-only forecast dispatch")
        elif name==package+"audit.py":
            from .config import REPO
            expected=previous["text"][name].replace("from .numerics import forecast\n",
                "from .numerics import forecast_exact as forecast\n")
            if expected!=(REPO/name).read_text():
                raise ValueError("reuse changes complete-fit audit behavior beyond the variance calculation")
        elif name==package+"acceptance.py":
            from .config import REPO
            expected=previous["text"][name].replace(
                '              and read_json(path)["partition"]=="development")',
                '              and read_json(path)["partition"]=="development"\n'
                '              and path.parent.name.startswith("F-cs1--"))')
            if expected!=(REPO/name).read_text():
                raise ValueError("reuse changes standalone acceptance beyond parent-snapshot selection")
        elif current.get(name)!=digest:
            raise ValueError(f"reused learner dependency changed: {name}")
    if (source/"timing_lease.json").exists() and read_json(source/"timing_lease.json").get("running"):
        raise ValueError("reuse requires a cleanly stopped source writer")
    entries=list(artifacts.iter_units(source,completed_only=False,full=True,check=check))
    order={"grid_registration_assets":0,"stm_capacity_assets":1,"grid_registration_trajectory":2}
    result=[]
    for entry in sorted(entries,key=lambda e:(order.get(e["metadata"].get("kind"),3),e["unit_id"])):
        check()
        metadata=entry["metadata"]
        if metadata.get("kind") not in order:
            continue
        if metadata.get("partition")!="development":
            continue
        if metadata.get("kind")=="grid_registration_trajectory" and metadata.get("governor_policy") not in ("F","F-ridge","R"):
            continue
        unit=entry["unit_id"]
        state=load_checkpoint(source,unit)
        if state is None:
            continue
        completed=(source/"units"/unit/"COMPLETED").exists()
        lineage=dict(source=str(source),identity_hash=identity["identity_hash"],unit=unit,
            source_manifest_hash=artifacts._hash_json(read_json(source/"units"/unit/"manifest.json")),
            completed=completed,reason="unchanged ungoverned learner; occupancy/exact-covariance calibration repair")
        if (store.unit_path(unit)/"manifest.json").exists():
            existing=read_json(store.unit_path(unit)/"manifest.json")["metadata"]
            if (completed and existing.get("imported_from")!=lineage
                    or not completed and existing!=metadata):
                raise ValueError("reuse lineage collision")
            result.append(lineage)
            continue
        # Incomplete units must retain their exact resume metadata. Their
        # import lineage lives in the root manifest, rather than changing the
        # scientific request that the runner must reproduce on begin().
        meta=dict(metadata,**({"imported_from":lineage} if completed else {}))
        parent=meta.get("parent")
        if parent and store.is_complete(parent):
            meta["parent_seal"]=read_json(store.unit_path(parent)/"COMPLETED")["seal_hash"]
        store.begin(unit,meta)
        parent=state.get("parent_asset") or state.get("parent")
        if parent and store.is_complete(parent):
            state["parent_seal"]=read_json(store.unit_path(parent)/"COMPLETED")["seal_hash"]
        older=load_checkpoint(source,unit,previous=True)
        if older is not None and not completed:
            store.save_checkpoint(unit,older)
        store.save_checkpoint(unit,state)
        if completed:
            for name in entry["completion"]["files"]:
                if name in ("manifest.json","latest.json") or name.endswith(".pt"):
                    continue
                if name.endswith(".json"):
                    store.write_json(unit,name,read_json(source/"units"/unit/name))
                elif name.endswith(".csv"):
                    with (source/"units"/unit/name).open(newline="") as handle:
                        store.write_csv(unit,name,list(csv.DictReader(handle)))
                else:
                    raise ValueError(f"unsupported imported artifact {name}")
            store.complete(unit)
        result.append(lineage)
    store.write_json(None,"reuse_lineage.json",dict(units=result,source_identity=identity["identity_hash"]))
    return result
