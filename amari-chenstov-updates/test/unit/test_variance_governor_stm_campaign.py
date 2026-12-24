"""Scientific pairing, accounting and sample-equivalence checks for Fix 1."""

import copy
import json

import pytest

from mnist_experiment.variance_governor_stm.analysis import analyze
from mnist_experiment.variance_governor_stm.config import configuration,recipe,POLICIES
from mnist_experiment.variance_governor_stm.run import weighted_reference, occupancy_summary
from mnist_experiment.variance_governor_stm import runtime


def row(policy,replica=0,risk=(4.,3.,2.,1.)):
    return dict(policy=policy,replica=replica,partition="confirmation",N=3,
        plan_hash=f"plan-{replica}",novel_auc=sum(risk[1:])/3,valid=True,
        metrics=[dict(n=i,observations=i*4,learning_seconds=i*2.,
                      novel_mse=r,base_mse=1.) for i,r in enumerate(risk)])


def test_policy_changes_preserve_ltm_ridge_and_fresh_stream_seed_is_new():
    cfg=configuration(smoke=True,device="cpu")
    assert cfg.seed!=2026121720
    for p in POLICIES:
        requested=recipe(cfg,p)
        assert requested.ridge==(pytest.approx(10**.5) if p=="R" else 1.)
        assert requested.capacity==cfg.reference_capacity
        assert requested.replay_count==cfg.reference_replay


def test_empty_partial_report_and_complete_block_requirement():
    assert analyze([],draws=10)["comparisons"]["F->G"]["n_pairs"]==0
    with pytest.raises(ValueError,match="incomplete"):
        analyze([row("F")],draws=10,partial=False)


def test_identical_curves_show_zero_incremental_samples_and_replica_unit():
    rows=[row(p,r) for p in POLICIES for r in range(3)]
    result=analyze(rows,draws=100,partial=False)
    contrast=result["comparisons"]["F->G"]
    assert contrast["n_pairs"]==3
    assert contrast["auc_gain"]["mean"]==0.
    assert contrast["efficiency"]["point"]["incremental_grids_saved"]==0.
    assert contrast["efficiency"]["point"]["f"]==0.
    assert contrast["efficiency"]["bootstrap"]["invalid"]==0
    json.dumps(result,allow_nan=False)


def test_pairing_rejects_different_initial_model_or_data_clock():
    for field in ("plan_hash","initial","clock"):
        first,second=row("F"),row("G")
        if field=="plan_hash":
            second["plan_hash"]="different"
        elif field=="initial":
            second["metrics"][0]["novel_mse"]+=.1
        else:
            second["metrics"][2]["observations"]+=1
        with pytest.raises(ValueError,match="do not share"):
            analyze([first,second],draws=10)


def test_unreached_target_is_visible_and_has_no_inverse_interval():
    rows=[row("F",r) for r in range(3)]+[row("G",r,(4.,3.,2.,1.5)) for r in range(3)]
    efficiency=analyze(rows,draws=20)["comparisons"]["F->G"]["efficiency"]
    assert efficiency["point"]["status"]=="target_not_reached_at_observed_endpoint"
    assert efficiency["bootstrap"]["invalid"]==20
    assert efficiency["bootstrap"]["ci"] is None


def test_variance_reference_weights_strata_not_number_of_measurements():
    def parent(replica,c_s,values):
        return dict(partition="development",policy="F" if c_s==1 else "F-ridge",
            replica=replica,c_s=c_s,N=100,fits=[dict(n=n,new_count=b,
            governor_all_open_variance=v) for n,b,v in values])
    records=[parent(0,1.,[(1,1,1.)]*100+[(50,4,9.)]),parent(1,.1,[(100,2,5.)])]
    reference,strata=weighted_reference(records,.1,2.)
    assert reference==10. and len(strata)==3


def test_median_dimension_does_not_misidentify_alternating_open_frozen_as_partial():
    forecasts=[dict(governor_caps=[0,32,108],governor_cap_variances=[.1,2.,3.]),
               dict(governor_caps=[0,32,108],governor_cap_variances=[.1,.2,.3])]
    occupancy=occupancy_summary(forecasts,1.,1.)
    assert occupancy["median_dimension"]==54.
    assert occupancy["moderate_fraction"]==occupancy["partial_fraction"]==0.
    assert occupancy["all_open_fraction"]==occupancy["frozen_fraction"]==.5


def test_fix_family_excludes_original_ledgers_and_includes_crash_reservation(tmp_path,monkeypatch):
    monkeypatch.setattr(runtime,"FAMILY",tmp_path)
    for name,family,running in (("original","plan20",False),("fix-smoke","plan20-fix1",True)):
        path=tmp_path/name
        path.mkdir()
        (path/"identity.json").write_text(json.dumps(dict(identity=dict(allocation_family=family))))
        (path/"runtime.json").write_text(json.dumps(dict(cumulative_active_seconds=100.)))
        (path/"timing_lease.json").write_text(json.dumps(dict(running=running,charged_until=160.)))
    runtime.charge(3.,"test")
    assert runtime.peer_seconds(tmp_path/"production")==163.
