"""Calibration-only version changes preserve same-learner accepted checkpoints."""

import json

import pytest
import torch

from mnist_experiment.fisher_memory.artifacts import Store
from mnist_experiment.combined_memory.reproduction.audit import load_checkpoint
from mnist_experiment.variance_governor_stm.config import configuration
from mnist_experiment.variance_governor_stm import reuse


def source(root,cfg):
    with Store(root,{"data_hash":"data","source_hash":"old"}) as store:
        store.write_json(None,"resolved_config.json",cfg.mapping())
        store.write_json(None,"source_snapshot.json",dict(sources={},text={}))
        store.begin("assets-test",dict(kind="grid_registration_assets",partition="development",replica=0))
        store.save_checkpoint("assets-test",dict(theta=torch.tensor([1.,2.])))
        store.complete("assets-test")
        seal=json.loads((store.unit_path("assets-test")/"COMPLETED").read_text())["seal_hash"]
        store.begin("head-assets-test",dict(kind="stm_capacity_assets",partition="development",replica=0,
            parent="assets-test",parent_seal=seal))
        store.save_checkpoint("head-assets-test",dict(theta=torch.tensor([1.,2.]),parent_asset="assets-test",parent_seal=seal))
        store.complete("head-assets-test")
        store.begin("F-trajectory-test",dict(kind="grid_registration_trajectory",partition="development",replica=0,governor_policy="F"))
        store.save_checkpoint("F-trajectory-test",dict(theta=torch.tensor([3.,4.]),next_segment=4))
        store.save_checkpoint("F-trajectory-test",dict(theta=torch.tensor([5.,6.]),next_segment=5))
    return root


def test_import_preserves_accepted_and_previous_checkpoints_and_rebinds_asset(tmp_path,monkeypatch):
    cfg=configuration(smoke=True,device="cpu")
    original=source(tmp_path/"source",cfg)
    marker=(original/"units/assets-test/COMPLETED").read_bytes()
    with Store(tmp_path/"target",{"data_hash":"data","source_hash":"new"},resume=True) as store:
        imported=reuse.import_unchanged(store,original,cfg)
        assert len(imported)==3
        current=load_checkpoint(store.root,"F-trajectory-test")
        previous=load_checkpoint(store.root,"F-trajectory-test",previous=True)
        assert current["next_segment"]==5 and previous["next_segment"]==4
        store.begin("F-trajectory-test",dict(kind="grid_registration_trajectory",partition="development",replica=0,governor_policy="F"))
        torch.testing.assert_close(current["theta"],torch.tensor([5.,6.]))
        assert not store.is_complete("F-trajectory-test")
        head=load_checkpoint(store.root,"head-assets-test")
        seal=json.loads((store.unit_path("assets-test")/"COMPLETED").read_text())["seal_hash"]
        assert head["parent_seal"]==seal
        assert reuse.import_unchanged(store,original,cfg)==imported
    assert (original/"units/assets-test/COMPLETED").read_bytes()==marker


def test_reuse_rejects_changed_dataset_and_learning_sources(tmp_path,monkeypatch):
    cfg=configuration(smoke=True,device="cpu")
    original=source(tmp_path/"source",cfg)
    with Store(tmp_path/"bad-data",{"data_hash":"other"}) as store:
        with pytest.raises(ValueError,match="dataset"):
            reuse.import_unchanged(store,original,cfg)
    (original/"source_snapshot.json").write_text(json.dumps(dict(sources={"learning.py":"old"},text={})))
    monkeypatch.setattr(reuse,"sources",lambda:{"learning.py":"changed"})
    with Store(tmp_path/"bad-source",{"data_hash":"data"}) as store:
        with pytest.raises(ValueError,match="learner dependency"):
            reuse.import_unchanged(store,original,cfg)
