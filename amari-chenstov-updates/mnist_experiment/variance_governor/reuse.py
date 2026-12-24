"""Verified immutable reuse of unchanged initialization and the A parent."""

import csv
from pathlib import Path

from mnist_experiment.fisher_memory import artifacts
from mnist_experiment.fisher_memory_regression.runtime import read_json
from mnist_experiment.fisher_memory_stm_capacity.run import sources as inherited_sources
from mnist_experiment.combined_memory.reproduction.audit import load_checkpoint


def import_unchanged(store,source,cfg,check=lambda:None):
    source=Path(source).resolve()
    if source==store.root.resolve():
        raise ValueError("reuse source must differ from destination")
    original=artifacts._identity(source)
    if read_json(source/"resolved_config.json")!=cfg.mapping():
        raise ValueError("reuse changes resolved task or random configuration")
    if original["identity"]["data_hash"]!=store.identity["data_hash"]:
        raise ValueError("reuse dataset identity differs")
    provenance=read_json(source/"provenance.json")
    for name,digest in inherited_sources().items():
        if provenance["sources"].get(name)!=digest:
            raise ValueError(f"reused historical learning dependency changed: {name}")
    reused=[]
    items=list(artifacts.iter_units(source,completed_only=True,full=True,check=check))
    order={"grid_registration_assets":0,"stm_capacity_assets":1,"grid_registration_trajectory":2}
    for item in sorted(items,key=lambda v:(order.get(v["metadata"].get("kind"),3),v["unit_id"])):
        check()
        meta=item["metadata"]
        asset=(meta.get("kind") in ("grid_registration_assets","stm_capacity_assets")
               and meta.get("partition")=="development" and meta.get("replica")==0)
        parent=(meta.get("kind")=="grid_registration_trajectory" and meta.get("governor_policy")=="A"
                and meta.get("partition")=="development" and meta.get("replica")==0)
        if not (asset or parent):
            continue
        unit=item["unit_id"]
        lineage=dict(source=str(source),identity_hash=original["identity_hash"],unit=unit,
                     seal_hash=item["completion"]["seal_hash"],reason="unchanged initialization or ungoverned A parent")
        if store.is_complete(unit):
            saved=read_json(store.unit_path(unit)/"manifest.json")["metadata"]
            if saved.get("imported_from")!=lineage:
                raise ValueError("reuse lineage collision")
            reused.append(lineage)
            continue
        metadata=dict(meta,imported_from=lineage)
        parent=metadata.get("parent")
        if parent and store.is_complete(parent):
            metadata["parent_seal"]=read_json(store.unit_path(parent)/"COMPLETED")["seal_hash"]
        store.begin(unit,metadata)
        state=load_checkpoint(source,unit)
        parent=state.get("parent_asset") or state.get("parent")
        if parent and store.is_complete(parent):
            state["parent_seal"]=read_json(store.unit_path(parent)/"COMPLETED")["seal_hash"]
        store.save_checkpoint(unit,state)
        for name in item["completion"]["files"]:
            if name in ("manifest.json","latest.json") or name.endswith(".pt"):
                continue
            path=item["path"]/name
            if name.endswith(".json"):
                store.write_json(unit,name,read_json(path))
            elif name.endswith(".csv"):
                with path.open(newline="") as handle:
                    store.write_csv(unit,name,list(csv.DictReader(handle)))
            else:
                raise ValueError(f"unsupported reuse artifact: {name}")
        store.complete(unit)
        reused.append(lineage)
    if not reused:
        raise ValueError("no compatible completed artifacts available for reuse")
    store.write_json(None,"reuse_lineage.json",dict(source_identity=original["identity_hash"],units=reused))
    return reused
