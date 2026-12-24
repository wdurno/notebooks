"""Autonomous ten-hour Plan 20 Fix 1 campaign, with immutable resumable units."""

import argparse
from collections import defaultdict
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import statistics
import time

import torch

from mnist_experiment.fisher_memory import artifacts
from mnist_experiment.fisher_memory.control import StopRequested, ResourceLimit, utc_now
from mnist_experiment.fisher_memory.learner import StopRequested as LearnerStop
from mnist_experiment.fisher_memory_grid_registration.data import MNISTSource
from mnist_experiment.fisher_memory_grid_registration.runner import settings as fit_settings
from mnist_experiment.fisher_memory_regression.config import content_hash
from mnist_experiment.fisher_memory_regression.runtime import (
    read_json, dataset_manifest, setup_torch, provenance,
)
from mnist_experiment.variance_governor.run import retention
from . import PROTOCOL, ALLOCATION_FAMILY
from .config import ROOT, FAMILY, REPO, DATA, NOTEBOOK, CAPS, POLICIES, SEED, configuration, recipe, component_seed, settings_rows
from .runtime import RuntimeBudget, sources, peer_seconds, file_bytes, atomic_json
from .runner import Runner, record
from .analysis import analyze


def retention_violation(actual, baseline):
    a, b = retention(actual), retention(baseline)
    return max(0., *(abs(x-y)-.1 for x,y in zip(a,b)), *(x-.5 for x in a))


def select_candidate(candidates):
    """Within development standard-error resolution, prefer lower online cost."""
    violation=min(c["violation"] for c in candidates)
    eligible=[c for c in candidates if c["violation"]==violation]
    best=min(eligible,key=lambda c:c["risk"])
    competitive=[]
    for candidate in eligible:
        differences=[a-b for a,b in zip(candidate["replica_risks"],best["replica_risks"])]
        se=statistics.stdev(differences)/math.sqrt(len(differences)) if len(differences)>1 else 0.
        if candidate["risk"]-best["risk"]<=se:
            competitive.append(candidate)
    return min(competitive,key=lambda c:(c["seconds"],c["risk"]))


def weighted_reference(records, alternative, safety):
    strata = defaultdict(list)
    for r in records:
        if r["partition"] != "development" or r["policy"] not in ("F", "F-ridge") or r["N"] != 100:
            continue
        if r["c_s"] not in (1., alternative):
            continue
        for f in r["fits"]:
            if f["n"] < 1 or f.get("governor_all_open_variance",0.) <= 0:
                continue
            key = (r["replica"],r["c_s"],min(2,(f["n"]-1)//33),f["new_count"])
            strata[key].append(safety*f["governor_all_open_variance"])
    if not strata:
        raise ValueError("no positive finite all-open reference forecasts")
    # The median of cell medians gives each populated stratum equal weight.
    return statistics.median(statistics.median(v) for v in strata.values()), [
        dict(replica=k[0],c_s=k[1],progression=k[2],batch_size=k[3],count=len(v),median=statistics.median(v))
        for k,v in sorted(strata.items())]


def occupancy_summary(forecasts,ceiling,safety):
    from .basis import select_dimension
    decisions=[select_dimension(f["governor_caps"],f["governor_cap_variances"],ceiling,safety)
               for f in forecasts]
    dimensions=[d["dimension"] for d in decisions]
    return dict(ceiling=ceiling,median_dimension=statistics.median(dimensions),
        partial_fraction=statistics.mean(0<k<108 for k in dimensions),
        moderate_fraction=statistics.mean(8<=k<=64 for k in dimensions),
        frozen_fraction=statistics.mean(k==0 for k in dimensions),
        all_open_fraction=statistics.mean(k==108 for k in dimensions),
        infeasible_fraction=statistics.mean(not d["feasible"] for d in decisions))


class Study:
    def __init__(self,args,cfg,store,budget):
        self.args,self.cfg,self.store,self.budget=args,cfg,store,budget
        self.source=MNISTSource(args.data_root)
        self.records=[record(store,e["unit_id"]) for e in store.iter_units(completed_only=True)
                      if e["metadata"].get("kind")=="grid_registration_trajectory"]
        self.runners={}
        self.stage,self.state,self.current="Fix 1A: acceptance and timing","running",None
        self.last_report,self.new_paths=0.,0
        self.warnings,self.reason=[],None
        self.current_n=None

    def decision(self,name):
        unit="decision-"+name
        return read_json(self.store.unit_path(unit)/"result.json") if self.store.is_complete(unit) else None

    def seal(self,name,value):
        old=self.decision(name)
        if old is not None:
            if old!=value:
                raise artifacts.ImmutableError(f"decision changed: {name}")
            return old
        unit="decision-"+name
        self.store.begin(unit,dict(kind="fix1_decision",name=name))
        self.store.write_json(unit,"result.json",value)
        self.store.complete(unit)
        return value

    def progress(self,force=False,finalizing=False,**updates):
        if not finalizing:
            self.budget.check()
        self.current_n=updates.get("novel_count",self.current_n)
        selection_state=self.decision("selection") or {}
        ridge_state=self.decision("ridge-selection") or {}
        audit_state=self.decision("audits") or {}
        warning_rules=((selection_state.get("retention_matched") is False,
            "Development retention did not match; fresh gains require qualification."),
            (ridge_state.get("alternative_improved") is False,
            "The nondefault ridge was not better than the incumbent on mean development risk."),
            (audit_state.get("calibrated") is False,
            "Complete-fit audits exceed available safety multipliers; governance is uncalibrated."))
        for applies,message in warning_rules:
            if applies and message not in self.warnings:
                self.warnings.append(message)
        fresh=[r for r in self.records if r["partition"]=="confirmation"]
        allocation=self.decision("fresh-allocation") or dict(replicas=self.args.replicas,policies=list(POLICIES))
        costs=[r["active_seconds"] for r in self.records if r["N"]==self.cfg.novel_count]
        forecast=(max(0,allocation["replicas"]*5-len(fresh))*statistics.median(costs)/3600
                  if costs else None)
        blocks=sum(all(any(r["policy"]==p and r["replica"]==i for r in fresh)
                       for p in allocation["policies"]) for i in range(allocation["replicas"]))
        status=dict(status=self.state,stage=self.stage,current=self.current,novel_count=self.current_n,
            charged_hours=self.budget.used/3600,remaining_hours=self.budget.remaining/3600,
            complete_fresh_blocks=blocks,planned_fresh_blocks=allocation["replicas"],
            completed_paths=len(self.records),complete_paths=len(fresh),
            planned_paths=allocation["replicas"]*5,completed_fresh_paths=len(fresh),
            heartbeat=utc_now(),pid=os.getpid(),warnings=self.warnings,reason=self.reason,
            forecast_hours=forecast,forecast_scope="remaining fresh paths; development may still be pending")
        self.store.write_json(None,"status.json",status,finalizing=True)
        if not force and time.monotonic()-self.last_report<900:
            return
        from .report import publish
        selection=self.decision("selection") or self.decision("ridge-selection") or {}
        compact=[{**r,"fits":[{k:v for k,v in f.items() if k!="governor_spectrum"}
                              for f in r["fits"]]} for r in self.records]
        snapshot=dict(protocol=PROTOCOL,progress=status,settings=settings_rows(selection.get("alternative")),
            records=compact,analysis=self.decision("analysis") or analyze(self.records,draws=100,partial=True),
            selection=selection,development_selection=selection,readiness=self.decision("readiness") or {},
            changes=self.decision("changes") or [])
        self.store.write_json(None,"report_snapshot.json",snapshot,finalizing=True)
        publish(snapshot,self.args.notebook,self.store)
        self.last_report=time.monotonic()

    def job(self,policy,replica,partition,*,c_s=None,ceiling=None,safety=2.,target=None):
        c_s=(math.sqrt(10) if policy=="R" else 1.) if c_s is None else c_s
        target=self.cfg.novel_count if target is None else target
        key=f"{policy}-cs{c_s:.12g}"+(f"-v{ceiling:.12g}-s{safety:g}" if ceiling is not None else "")
        old=next((r for r in self.records if r["governor_key"]==key and r["replica"]==replica
                  and r["partition"]==partition and r["N"]==target),None)
        if old:
            return old
        if self.budget.remaining<(0 if self.args.smoke else 1800):
            raise ResourceLimit("preserving closing reserve")
        self.current=f"{partition}/{replica}/{key}/n{target}"
        self.progress()
        if key not in self.runners:
            self.runners[key]=Runner(self.cfg,self.store,self.source,self.budget,policy=policy,key=key,
                c_s=c_s,ceiling=ceiling,safety=safety,draws=8 if self.args.smoke else 32,
                on_progress=self.progress,stop_at=self.args.smoke_stop_at)
        prefix=next((r for r in self.records if r["governor_key"]==key and r["replica"]==replica
            and r["partition"]==partition and r["N"]<target),None)
        result=self.runners[key].run_policy(partition+"--grid",replica,partition,recipe(self.cfg,policy),
            target=target,parent_target=prefix["N"] if prefix else None,
            capture=partition=="development" and policy in ("F","F-ridge"))
        self.records.append(result)
        self.new_paths+=1
        print(json.dumps(dict(event="trajectory_completed",policy=policy,c_s=c_s,replica=replica,
            partition=partition,target=target,ceiling=ceiling,novel_auc=result["novel_auc"],
            seconds=result["active_seconds"],hours=self.budget.used/3600)),flush=True)
        self.progress(force=True)
        if self.args.max_paths and self.new_paths>=self.args.max_paths:
            raise StopRequested("bounded invocation path limit")
        return result

    def initialize(self):
        old=self.decision("readiness")
        if old:
            return old
        self.stage="Fix 1A: timed parent and response checks"
        baseline=self.job("F",0,"development")
        return self.seal("readiness",dict(parent_seconds=baseline["active_seconds"],
            caps=list(CAPS),draws=32,source_protocol=PROTOCOL,
            warning="Full audits and ridge coverage finish during development."))

    def ridge(self):
        old=self.decision("ridge-selection")
        if old:
            return old
        self.stage="Fix 1B: STM ridge calibration"
        choices=[]
        for replica in range(1 if self.args.smoke else 2):
            baseline=self.job("F",replica,"development")
            for c_s in (.1,10.):
                row=self.job("F-ridge",replica,"development",c_s=c_s)
                choices.append(dict(c_s=c_s,replica=replica,risk=row["novel_auc"],
                    violation=retention_violation(row,baseline),seconds=row["learning_seconds"]))
        pooled=[dict(c_s=c,violation=max(v["violation"] for v in choices if v["c_s"]==c),
            risk=statistics.mean(v["risk"] for v in choices if v["c_s"]==c),
            replica_risks=[v["risk"] for v in choices if v["c_s"]==c],
            seconds=statistics.mean(v["seconds"] for v in choices if v["c_s"]==c)) for c in (.1,10.)]
        selected=select_candidate(pooled)
        incumbent=statistics.mean(r["novel_auc"] for r in self.records if r["partition"]=="development"
            and r["policy"]=="F" and r["N"]==self.cfg.novel_count)
        return self.seal("ridge-selection",dict(alternative=selected["c_s"],candidates=pooled,
            per_replica=choices,incumbent_risk=incumbent,alternative_improved=selected["risk"]<incumbent,
            retention_matched=selected["violation"]==0.))

    def audits(self,alternative):
        old=self.decision("audits")
        if old:
            return old
        from .audit import run_snapshot
        self.stage="Fix 1A/B: independent complete-fit response audits"
        parents=[r for r in self.records if r["partition"]=="development" and r["replica"]==0
                 and r["N"]==self.cfg.novel_count and r["policy"] in ("F","F-ridge")
                 and r["c_s"] in (1.,alternative)]
        results=[]
        for i,(policy,index,k) in enumerate((("F",0,8),("F",2,32),("F-ridge",-1,16))):
            row=next(r for r in parents if r["policy"]==policy)
            name=f"response-audit-{i}"
            result=self.decision(name)
            if result is None:
                snapshots=self.store.load_checkpoint(row["unit_id"])["snapshots"]
                snapshot=snapshots[min(index,len(snapshots)-1)]
                result=run_snapshot(snapshot,self.cfg,c_s=row["c_s"],k=k,
                    draws=3 if self.args.smoke else 16,
                    forecast_draws=16 if self.args.smoke else 128,check=self.budget.check)
                self.seal(name,result)
            results.append(result)
            self.progress(force=True)
        ratio=max(r["variance_ratio"] for r in results)
        safety=next((s for s in (1.,2.,4.) if s>=ratio),4.)
        return self.seal("audits",dict(results=results,safety=safety,calibrated=ratio<=4,
                                      maximum_variance_ratio=ratio))

    def exact_reference_records(self,alternative):
        from .exact_calibration import measure_snapshots
        result=[]
        parents=[r for r in self.records if r["partition"]=="development"
            and r["policy"] in ("F","F-ridge") and r["c_s"] in (1.,alternative)
            and r["N"]==self.cfg.novel_count]
        for row in parents:
            name=f"exact-calibration-{row['policy']}-cs{row['c_s']:g}-r{row['replica']}"
            measured=self.decision(name)
            if measured is None:
                state=self.store.load_checkpoint(row["unit_id"])
                measured=measure_snapshots(state,self.cfg,row["c_s"],self.budget.check)
                measured.update(parent_unit=row["unit_id"],
                    parent_seal=read_json(self.store.unit_path(row["unit_id"])/"COMPLETED")["seal_hash"])
                self.seal(name,measured)
            result.append({**row,"fits":measured["fits"]})
        return result

    def calibrate(self):
        old=self.decision("selection")
        if old:
            return old
        ridge=self.ridge()
        alternative=ridge["alternative"]
        self.stage="Fix 1B: exact covariance at saved parent states"
        calibration_records=self.exact_reference_records(alternative)
        audit=self.audits(alternative)
        safety=audit["safety"]
        self.stage="Fix 1B: common absolute variance ceiling"
        if self.args.smoke:
            values=[f["governor_all_open_variance"] for r in calibration_records for f in r["fits"]
                    if f.get("governor_all_open_variance",0)>0]
            reference=statistics.median(values)*safety
            strata=[]
        else:
            reference,strata=weighted_reference(calibration_records,alternative,safety)
        scale=self.decision("variance-scale") or self.seal("variance-scale",
            dict(reference=reference,strata=strata,safety=safety,alternative=alternative))
        reference=scale["reference"]
        ceilings=[reference*r for r in ((.3,) if self.args.smoke else (.1,.3,1.,3.))]
        # An optional fifth point is determined from frozen-state occupancy,
        # before any governed outcomes are examined.
        occupancy=self.decision("occupancy")
        if occupancy is None:
            forecasts=[f for r in calibration_records if r["partition"]=="development"
                and r["policy"] in ("F","F-ridge") and r["c_s"] in (1.,alternative)
                for f in r["fits"] if f.get("governor_cap_variances")]
            from .basis import select_dimension
            predicted=[]
            for v in ceilings:
                predicted.append(occupancy_summary(forecasts,v,safety))
            if not self.args.smoke and not any(p["moderate_fraction"]>=.25 for p in predicted):
                # Search only the predeclared saved-state candidate boundaries,
                # choosing the single point that actually admits partial fits.
                proposals=sorted(set(safety*f["governor_cap_variances"][i]
                    for f in forecasts for i,k in enumerate(f["governor_caps"]) if 8<=k<=64))
                def occupancy_score(v):
                    dimensions=[select_dimension(f["governor_caps"],f["governor_cap_variances"],v,safety)["dimension"]
                                for f in forecasts]
                    return (sum(8<=k<=64 for k in dimensions),sum(0<k<108 for k in dimensions),
                            -abs(statistics.median(dimensions)-32),-v)
                extra=max(proposals,key=occupancy_score)
                if extra>0 and all(not math.isclose(extra,v) for v in ceilings):
                    ceilings.append(extra)
                    predicted.append(occupancy_summary(forecasts,extra,safety))
            occupancy=self.seal("occupancy",dict(ceilings=ceilings,predicted=predicted))
        ceilings=occupancy["ceilings"]
        screen=min(self.cfg.screen_novel_count if self.args.smoke else 30,self.cfg.novel_count)
        screens=[]
        for v in ceilings:
            for policy,c_s in (("G",1.),("G-ridge",alternative)):
                screens.append(self.job(policy,0,"development",c_s=c_s,ceiling=v,safety=safety,target=screen))
        ordering=[]
        for v in ceilings:
            rows=[r for r in screens if r["ceiling"]==v]
            violations=[]
            for r in rows:
                parent=next(p for p in self.records if p["replica"]==0 and p["partition"]=="development"
                    and p["policy"]==("F" if r["policy"]=="G" else "F-ridge")
                    and p["c_s"]==r["c_s"] and p["N"]==self.cfg.novel_count)
                truncated={**parent,"metrics":parent["metrics"][:screen+1]}
                violations.append(retention_violation(r,truncated))
            ordering.append((max(violations),statistics.mean(r["novel_auc"] for r in rows),v))
        final_manifest=self.decision("ceiling-finalists")
        if final_manifest is None:
            # A second complete finalist costs four additional full paths;
            # choose refinement depth by measured remaining time, not outcomes.
            parent_max=max(r["active_seconds"] for r in self.records if r["N"]==self.cfg.novel_count)
            nfinal=1 if self.args.smoke or self.budget.remaining<parent_max*40+3600 else 2
            final_manifest=self.seal("ceiling-finalists",dict(ceilings=[v[2] for v in sorted(ordering)[:nfinal]],
                reason="Measured timing reserves fresh five-condition blocks and closing time."))
        finalists=[]
        for v in final_manifest["ceilings"]:
            rows=[]
            for replica in range(1 if self.args.smoke else 2):
                for policy,c_s in (("G",1.),("G-ridge",alternative)):
                    rows.append(self.job(policy,replica,"development",c_s=c_s,ceiling=v,safety=safety))
            violations=[]
            for r in rows:
                parent=next(p for p in self.records if p["replica"]==r["replica"] and p["partition"]=="development"
                    and p["policy"]==("F" if r["policy"]=="G" else "F-ridge") and p["c_s"]==r["c_s"]
                    and p["N"]==self.cfg.novel_count)
                violations.append(retention_violation(r,parent))
            finalists.append(dict(ceiling=v,violation=max(violations),
                risk=statistics.mean(r["novel_auc"] for r in rows),
                replica_risks=[statistics.mean(r["novel_auc"] for r in rows if r["replica"]==i)
                               for i in sorted({r["replica"] for r in rows})],
                seconds=statistics.mean(r["learning_seconds"] for r in rows)))
        winner=select_candidate(finalists)
        return self.seal("selection",dict(alternative=alternative,ceiling=winner["ceiling"],
            safety=safety,cadence=1,reference=reference,finalists=finalists,
            covariance_method="exact_gaussian",calibration_strata=strata,
            retention_matched=winner["violation"]==0.,calibrated=audit["calibrated"],
            warning="Exploratory development selection; fresh retention and forecast fidelity remain empirical."))

    def allocate(self):
        old=self.decision("fresh-allocation")
        if old:
            return old
        selection=self.decision("selection")
        costs={}
        for policy in POLICIES:
            c_s=selection["alternative"] if policy.endswith("ridge") else math.sqrt(10) if policy=="R" else 1.
            full=[r for r in self.records if r["N"]==self.cfg.novel_count and r["policy"]==policy
                and r["c_s"]==c_s and (not policy.startswith("G") or r["ceiling"]==selection["ceiling"])]
            if not full and policy=="R":
                full=[r for r in self.records if r["N"]==self.cfg.novel_count and r["policy"]=="F"]
            if not full:
                raise ValueError(f"no selected-policy timing for {policy}")
            costs[policy]=max(r["active_seconds"] for r in full)
        perblock=sum(costs.values())*1.25+300
        count=min(self.args.replicas,max(0,int((self.budget.remaining-1800)/perblock)))
        if count<1:
            raise ResourceLimit("no complete fresh block forecast inside allowance")
        return self.seal("fresh-allocation",dict(replicas=count,policies=list(POLICIES),
            upper_path_seconds=max(costs.values()),policy_seconds=costs,
            estimated_remaining_seconds=count*perblock,
            reason="Timing allocation frozen before opening fresh outcomes."))

    def execute(self):
        self.progress(force=True)
        self.initialize()
        if self.args.stage=="pilot":
            self.state="pilot_complete"
            return
        selection=self.calibrate()
        self.progress(force=True)
        if self.args.stage=="calibrate":
            self.state="calibration_complete"
            return
        allocation=self.allocate()
        self.stage="Fix 1C: fresh paired assessment"
        for replica in range(allocation["replicas"]):
            policies=list(POLICIES)
            order=policies[replica%5:]+policies[:replica%5]
            for policy in order:
                self.job(policy,replica,"confirmation",
                    c_s=selection["alternative"] if policy.endswith("ridge") else None,
                    ceiling=selection["ceiling"] if policy.startswith("G") else None,
                    safety=selection["safety"])
        self.stage="Fix 1D: inference and final integrity"
        if self.decision("analysis") is None:
            self.seal("analysis",analyze(self.records,draws=100 if self.args.smoke else 2000,partial=False))
        if self.decision("integrity") is None:
            units=list(artifacts.iter_units(self.store.root,completed_only=True,full=True,check=self.budget.check))
            self.seal("integrity",dict(status="passed",units=len(units)))
        self.state,self.current="completed",None
        self.progress(force=True)
        self.store.write_json(None,"study_completed.json",dict(time=utc_now(),allocation=allocation,
            protocol=PROTOCOL,charged_hours=self.budget.used/3600))


def arguments(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=ROOT)
    p.add_argument("--data-root",type=Path,default=DATA)
    p.add_argument("--notebook",type=Path,default=NOTEBOOK)
    p.add_argument("--stage",choices=("all","pilot","calibrate","status","stop","report"),default="all")
    p.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    p.add_argument("--resume",action="store_true")
    p.add_argument("--clear-stop",action="store_true")
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--replicas",type=int,default=4)
    p.add_argument("--max-paths",type=int)
    p.add_argument("--reuse-root",type=Path)
    p.add_argument("--smoke-stop-at",choices=("pretrain","accepted","mid_solve","eviction"))
    return p.parse_args(argv)


def main(argv=None):
    args=arguments(argv)
    if args.stage in ("stop","status","report"):
        if args.stage=="stop":
            (args.root/"STOP").touch()
        elif args.stage=="status":
            print(json.dumps(read_json(args.root/"status.json"),indent=2))
        else:
            from .report import publish
            publish(read_json(args.root/"report_snapshot.json"),args.notebook)
        return 0
    if args.replicas<1 or args.smoke_stop_at and not args.smoke:
        raise ValueError("invalid allocation or smoke interruption")
    if args.device!="cuda" and not args.smoke:
        raise ValueError("production requires CUDA")
    args.root=args.root.absolute()
    cfg=configuration(smoke=args.smoke,device=args.device)
    setup_torch(cfg)
    from torchvision.datasets import MNIST
    for train in (True,False):
        MNIST(args.data_root,train=train,download=True)
    data=dataset_manifest(args.data_root)
    code=sources()
    identity=dict(protocol=PROTOCOL,allocation_family=ALLOCATION_FAMILY,
        role="smoke" if args.smoke else "production",config_hash=content_hash(cfg.mapping()),
        source_hash=content_hash(code),data_hash=content_hash(data))
    FAMILY.mkdir(parents=True,exist_ok=True)
    other=peer_seconds(args.root)
    with artifacts.Store(args.root,identity,resume=args.resume,clear_stop=args.clear_stop,
            max_active_seconds=max(0.,36000-other),max_bytes=100_000_000_000,
            free_reserve_bytes=10_000_000_000,finalization_reserve_bytes=64_000_000,
            external_bytes=file_bytes(FAMILY,exclude=args.root)) as store:
        budget=RuntimeBudget(store,other_seconds=other,allocation_seconds=36000.)
        study=None
        try:
            if not (args.root/"provenance.json").exists():
                details=provenance(cfg,data)
                details.update(protocol=PROTOCOL,sources=code,source_hash=content_hash(code),
                    metric_schema=1,artifact_schema=1)
                store.write_json(None,"provenance.json",details)
                store.write_json(None,"resolved_config.json",cfg.mapping())
                store.write_json(None,"source_snapshot.json",dict(sources=code,
                    text={name:(REPO/name).read_text() for name in code}))
            with store.control.signal_handlers():
                if args.reuse_root:
                    from .reuse import import_unchanged
                    import_unchanged(store,args.reuse_root,cfg,budget.check)
                study=Study(args,cfg,store,budget)
                if args.reuse_root and study.decision("changes") is None:
                    study.seal("changes",[dict(title="Actual STM occupancy calibration",
                        description="Saved-state forecasts were dominated by LTM response. "
                        "A median STM dimension can hide alternating all-open/frozen fits. "
                        "Calibration now records actual occupancy fractions and uses its one "
                        "allowed extra ceiling to maximize genuinely moderate restrictions. "
                        "The learner, forecast and task are unchanged; verified parent assets "
                        "and accepted checkpoints are imported with lineage."),
                        dict(title="Exact Gaussian forecast covariance",
                        description="A read-only probe found 3-4 percent Monte Carlo variability "
                        "while changing STM dimension altered total variance by roughly 0.008-0.7 percent. "
                        "The authorized exact-Gaussian contraction now controls governed fits "
                        "for the local quadratic surrogate; complete nonlinear fits remain audited. "
                        "Calibration is regenerated at saved parent states; parent learning remains unchanged. "
                        "Only populated saved-state strata are used, and missing coverage is disclosed.")])
                study.execute()
        except (StopRequested,LearnerStop,ResourceLimit) as error:
            if study:
                study.state,study.reason="paused",str(error)
            print(json.dumps(dict(status="paused",reason=str(error))),flush=True)
            return 2
        except BaseException as error:
            if study:
                study.state,study.reason="failed",f"{type(error).__name__}: {error}"
            raise
        finally:
            try:
                if study:
                    try:
                        study.progress(force=True,finalizing=True)
                    except (StopRequested,LearnerStop,ResourceLimit):
                        atomic_json(args.root/"status.json",dict(status=study.state,stage=study.stage,
                            reason=study.reason,charged_hours=budget.used/3600,heartbeat=utc_now()))
            finally:
                budget.close()
    return 0


if __name__=="__main__":
    raise SystemExit(main())
