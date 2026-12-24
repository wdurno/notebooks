"""Artifact lineage when only the response forecast changes."""

from dataclasses import replace
import json

import pytest
import torch

from mnist_experiment.fisher_memory.artifacts import Store
from mnist_experiment.combined_memory.reproduction.audit import load_checkpoint
from mnist_experiment.variance_governor.config import configuration
from mnist_experiment.variance_governor import reuse


def source(tmp_path,cfg):
    path=tmp_path/"source"
    with Store(path,{"data_hash":"data","source_hash":"old"}) as store:
        store.write_json(None,"resolved_config.json",cfg.mapping())
        store.write_json(None,"provenance.json",{"sources":{}})
        store.begin("assets-test",dict(kind="grid_registration_assets",partition="development",replica=0))
        store.write_json("assets-test","plan.json",{"seed":123})
        store.save_checkpoint("assets-test",{"theta":torch.tensor([1.,2.]),"epoch":45})
        store.complete("assets-test")
    return path


def test_verified_reuse_changes_envelope_and_preserves_source(tmp_path,monkeypatch):
    cfg=configuration(smoke=True,device="cpu")
    parent=source(tmp_path,cfg)
    marker=(parent/"units/assets-test/COMPLETED").read_bytes()
    monkeypatch.setattr(reuse,"inherited_sources",lambda:{})
    with Store(tmp_path/"destination",{"data_hash":"data","source_hash":"new"}) as store:
        imported=reuse.import_unchanged(store,parent,cfg)
        assert len(imported)==1 and store.is_complete("assets-test")
        state=load_checkpoint(store.root,"assets-test")
        torch.testing.assert_close(state["theta"],torch.tensor([1.,2.]))
        assert state["epoch"]==45
        assert json.loads((store.unit_path("assets-test")/"manifest.json").read_text())["metadata"]["imported_from"]==imported[0]
        assert reuse.import_unchanged(store,parent,cfg)==imported
    assert (parent/"units/assets-test/COMPLETED").read_bytes()==marker


def test_reuse_rejects_changed_task_or_dataset(tmp_path,monkeypatch):
    cfg=configuration(smoke=True,device="cpu")
    parent=source(tmp_path,cfg)
    monkeypatch.setattr(reuse,"inherited_sources",lambda:{})
    with Store(tmp_path/"different-task",{"data_hash":"data"}) as store:
        with pytest.raises(ValueError,match="resolved task"):
            reuse.import_unchanged(store,parent,replace(cfg,seed=cfg.seed+1))
    with Store(tmp_path/"different-data",{"data_hash":"other"}) as store:
        with pytest.raises(ValueError,match="dataset identity"):
            reuse.import_unchanged(store,parent,cfg)


def test_reused_head_points_to_the_new_canonical_seal(tmp_path,monkeypatch):
    cfg=configuration(smoke=True,device="cpu")
    parent=source(tmp_path,cfg)
    original_seal=json.loads((parent/"units/assets-test/COMPLETED").read_text())["seal_hash"]
    with Store(parent,{"data_hash":"data","source_hash":"old"},resume=True) as store:
        store.begin("head_r1-assets-test",dict(kind="stm_capacity_assets",partition="development",
            replica=0,parent="assets-test",parent_seal=original_seal))
        store.save_checkpoint("head_r1-assets-test",dict(theta=torch.tensor([1.,2.]),
            parent_asset="assets-test",parent_seal=original_seal))
        store.complete("head_r1-assets-test")
    monkeypatch.setattr(reuse,"inherited_sources",lambda:{})
    with Store(tmp_path/"destination",{"data_hash":"data","source_hash":"new"}) as store:
        reuse.import_unchanged(store,parent,cfg)
        new_seal=json.loads((store.unit_path("assets-test")/"COMPLETED").read_text())["seal_hash"]
        assert new_seal!=original_seal
        state=load_checkpoint(store.root,"head_r1-assets-test")
        meta=json.loads((store.unit_path("head_r1-assets-test")/"manifest.json").read_text())["metadata"]
        assert state["parent_seal"]==meta["parent_seal"]==new_seal
