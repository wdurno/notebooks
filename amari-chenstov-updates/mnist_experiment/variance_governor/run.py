"""Resumable Plan 20 calibration and paired predictive comparisons."""

import argparse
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
from mnist_experiment.fisher_memory_stm_capacity.runner import trajectory_id
from mnist_experiment.fisher_memory_regression.config import content_hash
from mnist_experiment.fisher_memory_regression.runtime import (
    read_json, dataset_manifest, setup_torch, provenance,
)
from . import PROTOCOL
from .config import ROOT, FAMILY, REPO, NOTEBOOK, DATA, CAPS, RATIOS, SEED, configuration, recipe, settings_rows, component_seed
from .runtime import RuntimeBudget, sources, peer_seconds, atomic_json, file_bytes
from .runner import Runner, record


class Study:
    def __init__(self, args, cfg, store, budget):
        self.args, self.cfg, self.store, self.budget = args, cfg, store, budget
        self.source = MNISTSource(args.data_root)
        self.records = [record(store, e["unit_id"]) for e in store.iter_units(completed_only=True)
                        if e["metadata"].get("kind") == "grid_registration_trajectory"]
        self.runners = {}
        self.stage, self.state, self.current = "Phase 1: readiness and timing", "running", None
        self.last_report, self.new_paths = 0., 0
        self.warnings, self.reason = [], None
        self.current_n = None
        self.operation = None

    def decision(self, name):
        unit = "decision-" + name
        return read_json(self.store.unit_path(unit)/"result.json") if self.store.is_complete(unit) else None

    def seal(self, name, value):
        old = self.decision(name)
        if old is not None:
            if old != value:
                raise artifacts.ImmutableError(f"decision changed: {name}")
            return old
        unit = "decision-" + name
        self.store.begin(unit, dict(kind="governor_decision", name=name))
        self.store.write_json(unit, "result.json", value)
        self.store.complete(unit)
        return value

    def progress(self, force=False, finalizing=False, **updates):
        if not finalizing:
            self.budget.check()
        self.current_n = updates.get("novel_count", self.current_n)
        self.operation = updates.get("stage", self.operation)
        fresh = [r for r in self.records if r["partition"] == "confirmation"]
        allocation = self.decision("fresh-allocation") or dict(replicas=self.args.replicas, policies=["A","B","C","D"])
        policies, nrep = allocation["policies"], allocation["replicas"]
        blocks = sum(all(any(r["policy"] == p and r["replica"] == i for r in fresh)
                         for p in policies) for i in range(nrep))
        costs = [r["active_seconds"] for r in self.records]
        forecast = max(0, nrep*len(policies)-len(fresh))*statistics.median(costs)/3600 if costs else None
        status = dict(status=self.state, stage=self.stage, current=self.current, novel_count=self.current_n,
            charged_hours=self.budget.used/3600, remaining_hours=self.budget.remaining/3600,
            complete_fresh_blocks=blocks, planned_fresh_blocks=nrep,
            completed_paths=len(self.records), completed_fresh_paths=len(fresh),
            planned_fresh_paths=nrep*len(policies), heartbeat=utc_now(), pid=os.getpid(),
            forecast_hours=forecast, warnings=self.warnings, reason=self.reason,
            active_operation=self.operation,forecast_backend=self.args.forecast_backend)
        self.store.write_json(None, "status.json", status, finalizing=True)
        if not force and time.monotonic()-self.last_report < 900:
            return
        from .analysis import analyze
        from .report import publish
        # Large index lists stay in per-path fits.json, not the live notebook input.
        records = [{**r,"fits":[{k:v for k,v in f.items() if k != "governor_selected_indices"}
                               for f in r["fits"]]} for r in self.records]
        analysis = self.decision("analysis") or analyze(
            fresh, draws=100 if self.state != "completed" else 2000,
            seed=component_seed(SEED,"analysis"), partial=self.state != "completed")
        readiness = self.decision("readiness") or {}
        if not readiness.get("initialization"):
            readiness = dict(readiness,initialization=self.initialization())
        snapshot = dict(protocol=PROTOCOL, progress=status, settings=settings_rows(), records=records,
            analysis=analysis, readiness=readiness,
            development_selection=self.decision("selection") or {}, changes=self.decision("changes") or [])
        self.store.write_json(None, "report_snapshot.json", snapshot, finalizing=True)
        publish(snapshot, self.args.notebook, self.store)
        self.last_report = time.monotonic()

    def job(self, policy, replica, partition, *, ceiling=None, ratio=None, capture=False, safety=1.):
        key = policy if ratio is None else f"{policy}-v{format(ratio,'.8g').replace('.','p')}"
        family = ("development" if partition == "development" else "confirmation") + "--grid"
        requested = recipe(self.cfg,policy)
        logical = trajectory_id("head_r1", family,replica,requested,self.cfg.novel_count)
        physical = key + "--" + logical
        old = next((r for r in self.records if r["unit_id"] == physical),None)
        if old:
            return old
        if self.budget.remaining < (0 if self.args.smoke else 1800):
            raise ResourceLimit("preserving the half-hour reporting reserve")
        self.current = physical
        self.progress()
        if key not in self.runners:
            self.runners[key] = Runner(self.cfg,self.store,self.source,self.budget,policy=policy,key=key,
                ceiling=ceiling,safety=safety,draws=8 if self.args.smoke else 32,
                on_progress=self.progress,stop_at=self.args.smoke_stop_at,
                forecast_backend=self.args.forecast_backend)
        result = self.runners[key].run_policy(family,replica,partition,requested,capture=capture)
        self.records.append(result)
        self.new_paths += 1
        print(json.dumps(dict(event="trajectory_completed",policy=policy,replica=replica,
            partition=partition,ceiling=ceiling,novel_auc=result["novel_auc"],
            seconds=result["active_seconds"],hours=self.budget.used/3600)),flush=True)
        self.progress(force=True)
        if self.args.max_paths and self.new_paths >= self.args.max_paths:
            raise StopRequested("bounded invocation path limit reached")
        return result

    def readiness(self):
        if self.decision("readiness"):
            return self.decision("readiness")
        self.stage = "Phase 1: parent paths and response audits"
        a = self.job("A",0,"development")
        b = self.job("B",0,"development",capture=True)
        forecasts = [f["governor_all_open_variance"] for f in b["fits"]
                     if f.get("governor_all_open_variance",0)>0]
        if not forecasts:
            raise ValueError("parent B supplied no positive finite variance scale")
        reference = statistics.median(forecasts)
        audits = []
        if not self.args.skip_audit:
            from .audit import run_snapshot
            state = self.store.load_checkpoint(b["unit_id"])
            snapshots = state["snapshots"]
            chosen = [snapshots[i] for i in sorted(set((0,len(snapshots)//2,len(snapshots)-1)))]
            for i, snapshot in enumerate(chosen):
                name = f"audit-{i}"
                result = self.decision(name)
                if result is None:
                    snapshot = dict(snapshot,settings=asdict(fit_settings(self.cfg,recipe(self.cfg,"B"))),
                                    forecast_backend=self.args.forecast_backend)
                    snapshot = {k:v.to(self.cfg.device) if k in
                        ("theta","new_x","new_y","replay_x","replay_y","ages") else v
                        for k,v in snapshot.items()}
                    result = run_snapshot(snapshot,draws=3 if self.args.smoke else 16,
                        forecast_draws=16 if self.args.smoke else 128,
                        ceiling=.3*reference,check=self.budget.check)
                    self.seal(name,result)
                audits.append(result)
                self.progress(force=True)
            dense_result=self.decision("audit-dense")
            if dense_result is None:
                snapshot=dict(chosen[-1],policy="Dense",
                    settings=asdict(fit_settings(self.cfg,recipe(self.cfg,"B"))),
                    forecast_backend=self.args.forecast_backend)
                snapshot={k:v.to(self.cfg.device) if k in
                    ("theta","new_x","new_y","replay_x","replay_y","ages") else v
                    for k,v in snapshot.items()}
                dense_result=run_snapshot(snapshot,draws=3 if self.args.smoke else 8,
                    forecast_draws=16 if self.args.smoke else 128,ceiling=.3*reference,
                    check=self.budget.check)
                self.seal("audit-dense",dense_result)
            audits.append(dense_result)
        ratios = [x.get("variance_ratio",x.get("ratio",1.)) for x in audits]
        finite_ratios=[r for r in ratios if isinstance(r,(int,float)) and math.isfinite(r)]
        ratio = max(finite_ratios,default=1.)
        safety = next((s for s in (1.,2.,4.) if s>=ratio),4.)
        if ratio > 4:
            self.warnings.append("Complete-fit variance exceeds the available safety factors; governor remains a heuristic.")
        if finite_ratios and min(finite_ratios)<.25:
            self.warnings.append("The local proxy overestimates complete-fit variance at some audited states; ceiling calibration remains empirical.")
        value = dict(status="passed" if ratio<=4 else "warning",variance_reference=reference,
            audit_variance_max_ratio=ratio,safety=safety,audits=audits,
            parent_seconds={"A":a["active_seconds"],"B":b["active_seconds"]},
            caps=list(CAPS),draws=32,forecast_backend=self.args.forecast_backend,
            initialization=self.initialization(),examples=self.examples())
        return self.seal("readiness",value)

    def examples(self):
        data=self.runners["B"]._cache
        flags=data["plan"]["stream_novel"]
        nominal=next(i for i,v in enumerate(flags) if not v)
        novel=[i for i,v in enumerate(flags) if v]
        indices=list(dict.fromkeys((nominal,novel[0],novel[-1])))
        return [dict(stream_index=i,novel=bool(flags[i]),
            reference=data["stream_x"][i,0].tolist(),query=data["stream_x"][i,1].tolist())
            for i in indices]

    def initialization(self):
        result = []
        for e in self.store.iter_units(completed_only=True):
            if e["metadata"].get("kind") == "grid_registration_assets":
                state = self.store.load_checkpoint(e["unit_id"])
                result.append(dict(unit=e["unit_id"],history=state.get("initialization_history",[]),
                    fisher_health=state.get("fisher_health"),validation=state.get("initialization_validation")))
        return result

    def calibrate(self,ready):
        old = self.decision("selection")
        if old:
            return old
        self.stage = "Phase 2: development variance-budget survey"
        reference,safety = ready["variance_reference"],ready["safety"]
        ratios = (.3,) if self.args.smoke else RATIOS
        candidates = []
        for ratio in ratios:
            for policy in ("D","C"):
                value = self.job(policy,0,"development",ceiling=reference*ratio,ratio=ratio,safety=safety)
                candidates.append(value)
        selected = {}
        finalists = {}
        for policy,parent in (("C","A"),("D","B")):
            baseline = next(r for r in self.records if r["policy"] == parent and
                            r["replica"]==0 and r["partition"]=="development")
            base_avg,base_end = retention(baseline)
            choices = []
            for value in candidates:
                if value["policy"] != policy:
                    continue
                avg,end = retention(value)
                violation = max(0.,abs(avg-base_avg)-.1,abs(end-base_end)-.1,avg-.5,end-.5)
                choices.append((violation,value["novel_auc"],value["learning_seconds"],value))
            winner = min(choices,key=lambda x:x[:3])[-1]
            finalists[policy] = [v[-1] for v in sorted(choices,key=lambda x:x[:3])[:2]]
            selected[policy] = dict(ceiling=winner["ceiling"],key=winner["governor_key"],safety=safety,
                development_risk=winner["novel_auc"],retention=retention(winner),
                retention_matched=min(choices,key=lambda x:x[:3])[0]==0.)
        # A second independent development stream checks selected bounds before
        # any fresh efficacy results are opened.
        for policy in ("A","B"):
            self.job(policy,1,"development")
        for policy in ("C","D"):
            pooled=[]
            parent="A" if policy=="C" else "B"
            for first in finalists[policy]:
                second=self.job(policy,1,"development",ceiling=first["ceiling"],
                    ratio=first["ceiling"]/reference,safety=safety)
                differences=[]
                absolute=[]
                for value in (first,second):
                    baseline=next(r for r in self.records if r["policy"]==parent and
                        r["replica"]==value["replica"] and r["partition"]=="development")
                    actual,base=retention(value),retention(baseline)
                    differences.append(tuple(a-b for a,b in zip(actual,base)))
                    absolute.append(actual)
                gaps=[statistics.mean(d[i] for d in differences) for i in range(2)]
                old=[statistics.mean(d[i] for d in absolute) for i in range(2)]
                violation=max(0.,*(abs(d)-.1 for d in gaps),*(d-.5 for d in old))
                pooled.append((violation,statistics.mean(v["novel_auc"] for v in (first,second)),
                    statistics.mean(v["learning_seconds"] for v in (first,second)),first,gaps))
            chosen=min(pooled,key=lambda x:x[:3])
            first=chosen[3]
            selected[policy]=dict(ceiling=first["ceiling"],key=first["governor_key"],safety=safety,
                development_risk=chosen[1],retention_gap=chosen[4],retention_matched=chosen[0]==0.,
                development_replicas=2)
            if chosen[0]>0:
                self.warnings.append(f"{policy} development retention is unmatched; fresh prediction comparisons need qualification.")
        return self.seal("selection",dict(selected=selected,variance_reference=reference,
            safety=safety,ratios=list(ratios),cadence=1,
            warning="Exploratory development selection; fresh retention must be assessed separately."))

    def allocation(self,selection):
        old=self.decision("fresh-allocation")
        if old:
            return old
        maximum=max(r["active_seconds"] for r in self.records)
        perblock=maximum*4*1.3+300
        affordable=max(1,int(max(0,self.budget.remaining-1800)/perblock))
        n=min(self.args.replicas,affordable)
        dense= self.args.smoke or self.budget.remaining > n*maximum*5*1.3+1800
        return self.seal("fresh-allocation",dict(replicas=n,policies=["A","B","C","D"]+(["Dense"] if dense else []),
            timing_seconds_upper=maximum,estimated_seconds_per_block=perblock,
            reason="Timing-driven allocation frozen before fresh paths; no efficacy stopping."))

    def execute(self):
        self.progress(force=True)
        ready=self.readiness()
        self.progress(force=True)
        if self.args.stage=="pilot":
            self.state="pilot_complete"
            return
        selection=self.calibrate(ready)
        self.progress(force=True)
        if self.args.stage=="calibrate":
            self.state="calibration_complete"
            return
        allocation=self.allocation(selection)
        self.stage="Phase 3: fresh paired assessment"
        for replica in range(allocation["replicas"]):
            policies=allocation["policies"]
            order=policies[replica%len(policies):]+policies[:replica%len(policies)]
            for policy in order:
                value=selection["selected"].get("D" if policy=="Dense" else policy,{})
                self.job(policy,replica,"confirmation",ceiling=value.get("ceiling"),safety=value.get("safety",1.))
        self.stage="Phase 4: final inference and integrity"
        from .analysis import analyze
        fresh=[r for r in self.records if r["partition"]=="confirmation"]
        if self.decision("analysis") is None:
            self.seal("analysis",analyze(fresh,draws=100 if self.args.smoke else 2000,
                seed=component_seed(SEED,"final_analysis"),partial=False))
        checks=list(artifacts.iter_units(self.store.root,completed_only=True,full=True,
                                        check=self.budget.check))
        self.seal("integrity",dict(status="passed",completed_units=len(checks),fresh_paths=len(fresh)))
        self.state,self.current="completed",None
        self.progress(force=True)
        self.store.write_json(None,"study_completed.json",dict(time=utc_now(),protocol=PROTOCOL,
            charged_hours=self.budget.used/3600,allocation=allocation))


def retention(record):
    rows=record["metrics"]
    initial=math.sqrt(rows[0]["base_mse"])
    return (sum(math.sqrt(r["base_mse"])-initial for r in rows[1:])/(len(rows)-1),
            math.sqrt(rows[-1]["base_mse"])-initial)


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
    p.add_argument("--skip-audit",action="store_true")
    p.add_argument("--max-paths",type=int)
    p.add_argument("--replicas",type=int,default=4)
    p.add_argument("--forecast-backend",choices=("diagonal","correlated"),default="correlated")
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
    if args.device!="cuda" and not args.smoke:
        raise ValueError("production requires CUDA")
    if args.smoke_stop_at and not args.smoke or args.replicas<1:
        raise ValueError("invalid smoke stop or replica allocation")
    args.root=args.root.absolute()
    cfg=configuration(smoke=args.smoke,device=args.device)
    setup_torch(cfg)
    # A fresh checkout can populate the declared dataset cache; no sibling
    # project or private historical artifact is required.
    from torchvision.datasets import MNIST
    for train in (True,False):
        MNIST(args.data_root,train=train,download=True)
    data=dataset_manifest(args.data_root)
    code=sources()
    identity=dict(protocol=PROTOCOL,allocation_family="plan20",role="smoke" if args.smoke else "production",
        config_hash=content_hash(cfg.mapping()),source_hash=content_hash(code),data_hash=content_hash(data),
        forecast_backend=args.forecast_backend)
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
                source_text={name:(REPO/name).read_text() for name in code}
                store.write_json(None,"source_snapshot.json",dict(sources=code,text=source_text))
            with store.control.signal_handlers():
                if args.reuse_root:
                    from .reuse import import_unchanged
                    import_unchanged(store,args.reuse_root,cfg,budget.check)
                study=Study(args,cfg,store,budget)
                if args.forecast_backend=="correlated" and study.decision("changes") is None:
                    study.seal("changes",[dict(title="Correlated local-response repair",
                        description="The diagonal pilot overpredicted conditional variance by 15--40x. "
                        "Correlated H0 forecasts passed the predeclared fidelity/timing test and replace "
                        "only the forecasting response. Selector ranking and actual training objective are unchanged. "
                        "The diagonal pilot and its incomplete governed path remain archived separately.")])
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
                            reason=study.reason,charged_hours=budget.used/3600,heartbeat=utc_now(),pid=os.getpid()))
            finally:
                budget.close()
    return 0


if __name__=="__main__":
    raise SystemExit(main())
