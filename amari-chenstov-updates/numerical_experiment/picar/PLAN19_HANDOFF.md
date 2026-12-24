# Plan 19 Handoff: Phase 3 Development

## Current: Fix12 Complete And Verified; Do Not Relaunch (2026-12-10)

The user requested resumption, but the detached campaign had already
finished successfully. **Do not launch another worker or repeat any units.**
Root remains `cache/numerical_experiment/picar/phase3/current-context-fix12-v1`.
Parent status is `completed`, stage `final_audit`; the orchestration
`COMPLETED` marker and sealed summary are present. All **12 trajectories**
are sealed: six development trajectories and both fresh paired R/O/F
replicas (six fresh trajectories). Final R replica 1 finished at 1,041
acquisitions. The selected STM shape is H1; scientific settings are unchanged.

The final audit (`final_audit-28cacbcf5770`) passed all twelve trajectory
completion and retirement/admission checks, confirmed refitted initialization
and readiness, and recorded `theory_unchanged=true`. Completion seals and
latest recovery-state payload checksums were independently verified read-only
for **14 units**: parent, final audit and all twelve trajectories. All
**186 frozen scientific source hashes** still match. This is a bounded
latest-payload verification, not a second replay of historical journals.

The sealed parent records **112,297.8265 seconds = 31.1938 cumulative active
hours**, within the authorized **35-hour** total ceiling. Root progress is
slightly earlier (31.1923 hours); use the sealed summary for final cost.
No experiment worker, tmux session or GPU compute process remains, and no
report error is present. The corrected reporting quota remains finite at
512 MiB, with schemas/checksums/per-file bounds intact.

The artifact-only notebook reader independently returned **complete=true**,
**pending=[]**, and twelve completed trajectories. The notebook was refreshed
again successfully at verification. Review
`numerical_experiment/picar/plan19_results.ipynb`, current-context Fix12
section. Completion of computation is not itself an efficacy claim;
fresh R/O/F paired effects and the small number of trained replicas still
govern scientific interpretation. All historical launch instructions below
are superseded by this completion notice.

## Current: Final Fresh R Replica Resuming; Reporting Repaired (2026-12-10)

The user requested continuation after another node interruption. No worker
or tmux session remained. **Eleven of twelve trajectories are sealed**:
all development runs and five fresh assessment trajectories. Only **R,
assessment replica 1**, unit `trajectory-8576b02f8364`, remains incomplete.
It is saved in reward labeling at **641 acquisitions, 2,304 accepted fits
and 47 completed episodes**, seed 105635322666152260. Parent cumulative
charge before restart was **30.07 hours of the 35-hour cap**. Preserve the
34-hour learning stop, one-hour closing reserve and both paired replicas.

Latest parent/child manifests and recovery-state bytes passed checksum
verification read-only. Parent commit was
`ff5cd0b36b3340e7a57997947df21fc8`; child commit was
`44e511cf868c4733bb35155a2bc5be3e`. CUDA passed a tiny operation in the
user's venv. There was no saved numerical exception. Continue with the
unchanged `picar_current_context_budget35` launcher below, not older commands.

**Reporting repair:** the scalar summaries reached **198 MiB** before the
last trajectory completed, exceeding the current-context reader's 128 MiB
aggregate quota. That explains the stale notebook and saved report error.
The reader now uses the existing shared **512 MiB finite quota**, with all
per-file size, complexity, checksum and schema checks unchanged. It remains
artifact-only. No numerical/scientific source or completed artifact changed.
**48 focused reporting/budget tests passed**, including finite aggregate
enforcement, and all **186 frozen source hashes** still match. Plan19.md
section 24 documents the repair.

The worker is alive in host tmux `plan19-current-context:worker`, PID **5313**
at verification, and the corrected 15-minute heartbeat is in `:report`, PID
**5325**. Both append to the existing logs. The notebook has refreshed
successfully with eleven completed trajectories, and the worker's successful
report rebuild cleared the old `report-error.json`. Completed initialization
and trajectories are being reused. Verify advancement beyond the saved
labeling stage before treating process liveness as resumed learning. After
the final R trajectory, the campaign must still run its final audit and seal
the parent; eleven completed trajectories are not completion of the fix.

**Actual continuation verified:** the saved reward-labeling step completed,
the episode count advanced from 47 to **48**, and accepted fits advanced
from 2,304 to **2,308**, at 641 acquisitions, stage `fit`. Parent status is
`running` with no error at about **30.16 cumulative active hours**. The
reporting error remains cleared. This is renewed numerical work, not merely
a live process; the final audit and parent completion seal are still pending.
Follow-up: accepted fits reached **2,327**, and the manual artifact-only
notebook refresh completed successfully under the corrected quota.

## Current: Fresh O Replica 0 Resumed And Advancing (2026-12-09)

The user requested continuation after another interruption. No experiment
worker or tmux session remained; the parent retained its last `running`
heartbeat without an error. Latest parent/child manifests and recovery-state
checksums passed read-only verification. Parent commit was
`b5847269b7d741988ddde0a6288e25aa`; child commit was
`331ed06fd8fb43f6ad7c1151c3c34e36`. CUDA passed a tiny operation in the
user's venv, and 430 GiB of project-disk space was free. Seven of the twelve
trajectories are sealed: all six development runs and fresh **R replica 0**
(`trajectory-7276fcac135a`). Preserve and reuse them.

The **35-hour** launcher below is running in host tmux
`plan19-current-context:worker`, PID **5593** at verification. The active
trajectory is **O, assessment replica 0**, unit `trajectory-559403ce704c`:
selected H1 all-head rank-one STM, FD disabled, seed 7997191097212767736.
It resumed in reward labeling at **488 acquisitions, 1,744 accepted fits
and 35 completed training episodes**. Labeling completed and optimization
advanced to **1,748 accepted fits and 36 completed episodes**, stage `fit`,
with no error. This verifies actual work, not just process liveness.
Parent charged time is about **20.09 cumulative active hours**, cap 35.
No scientific settings or completed artifacts were changed; downtime was
not charged.

Follow-up: accepted fits reached **1,802** without an error. The manual
artifact-only notebook refresh completed successfully.

The artifact-only 15-minute heartbeat is alive in `:report`, PID **5605**.
The original remaining-time forecast in parent progress predates fresh
assessment; do not mistake it for a newly measured estimate at this point.
Keep the 34-hour learning stop, one-hour closing reserve, two required fresh
paired R/O/F replicas and existing 15% allocation margin. Do not downgrade
scope or reset the budget. Before any restart, check existing workers and
use only `picar_current_context_budget35`, not historical V4/30-hour commands.

## Current: 35-Hour Extension; Two Fresh Replicas Admitted (2026-12-09)

The user authorized increasing the total cumulative cap to **35 hours** and
continuing. This supersedes all historical 30-hour limits/commands below.
The last invocation did not crash: all six development trajectories sealed,
then the two-replica allocation guard stopped at **16.5906 active hours**
because the measured fresh forecast could not fit the old remaining budget.
The completed FD trajectory has 1,029 acquisitions. All development evidence
remains immutable and is reused, not recomputed.

Use the separately versioned operational launcher:

```bash
~/.venv/bin/python -u -m numerical_experiment.picar_current_context_budget35 \
  --resume --clear-stop --offline
```

It is running in host tmux `plan19-current-context:worker`, PID **5294** at
launch. Root and append-only logs remain `current-context-fix12-v1` and its
worker/report logs in `phase3/`. Check live workers before starting another.
The wrapper retains V4 token/coaching recovery and numerical behavior; only
the closing clock (34 hours), displayed ceiling (35) and fresh-allocation
clock change. Preserve the one-hour closing reserve, 15% measured-cost
margin and **two required fresh paired R/O/F replicas**, with no fallback.
Do not reset cumulative time or charge downtime.

The new producer/runner/authorization is published write-once under
`reporting/budget35-two-replicas-v1`; old 30-hour/token receipts remain intact.
Plan19.md section 23 records motivation and scope. **76 focused tests passed**,
including whole-runner AST equivalence after reversing the three budget
changes, the hard stop, accounting, immutable provenance, mandatory paired
allocation and notebook display. All **186 frozen scientific source hashes**
and the original V4 runner receipt match. Reporting-only source changes are
excluded from that frozen inventory.

**Continuation verified:** `selection_online-61733fac9989` is now sealed,
admitting both fresh replicas with a **7.81315-hour forecast per paired seed**
including the unchanged safety margin. Fresh seeds are 7997191097212767736
and 105635322666152260. The first assessment baseline, unit
`baseline-add14a3180ab`, is actually evaluating and had recorded 17 intervals
in its first episode at verification. This is a shared pre-learning test
panel, not new training acquisition (n remains zero). Parent status is
`running`, cap 35, no error, at about **16.64 cumulative active hours**.
Learning trajectories follow the baseline automatically. The artifact-only
15-minute reporter is alive in `:report`, PID **5445**. A manual notebook
refresh completed, showing the new cap and fresh-assessment progress.

## Current: FD-Enabled Development Resumed And Verified (2026-12-08)

The user requested resumption. No experiment worker or tmux session remained;
the parent retained its last `running` heartbeat without a saved error.
Read-only verification passed for the latest parent/child transaction
manifests and recovery-state bytes. Parent commit:
`b0f9d8821f5744b79e3b953ad59eb168`; child commit:
`6c7d01564f344687ad54e370068b55aa`. All five FD-off development
trajectories R/A1-off/A2-off/H1-off/H2-off are sealed and reused. CUDA
passed a tiny operation in the user's venv; project-disk free space was
433 GiB. No scientific settings or completed artifacts were changed.

The unchanged V4 launcher is running in host tmux
`plan19-current-context:worker`, PID **4677** at verification. The active
sixth development trajectory is **F**, the selected H1/all-head rank-one
STM shape (455 parameters), with FD coefficient **12.142951965332031**,
unit `trajectory-324be2db4b48`. It resumed mid-episode at **684 acquisitions,
2,504 accepted fits and 53 completed episodes**. The saved session had no
failure. Verified continuation completed that episode, reaching **685
acquisitions, 2,508 accepted fits and 54 completed episodes**, stage `fit`.
Parent status is `running` without an error at about **15.71 cumulative
active hours**. This verifies collection and fitting, not just liveness.

Follow-up: F reached **707 acquisitions and 2,524 accepted fits**, entering
reward labeling for the next episode without an error. The manual
artifact-only notebook refresh completed successfully.

The artifact-only 15-minute heartbeat is running in `:report`, PID **4691**.
Use the same append-only worker/report logs and V4 resume command below;
check live workers before starting a duplicate. Retain the **30-hour
cumulative ceiling**, one-hour closing reserve and **two required fresh
paired R/O/F replicas**. Fresh confirmation has not started. The existing
forecast is tight against the remaining cap; honor the fresh-allocation
guard rather than silently extending time or reducing replica count.

## Current: H2-off Resumed After Interruption (2026-12-08)

The user requested continuation after another node interruption. No tmux
session or experiment worker remained; the parent still recorded its last
`running` heartbeat, not completion or an exception. Latest parent/child
transaction manifests and recovery-state bytes passed read-only checksum
checks. Parent commit was `2f881a7709c848f2bdcb455151bfb394`; child commit
was `2b36e8102f1d49e7b9ad9f60e8bc19b9`. The four sealed development
trajectories R/A1-off/A2-off/H1-off remain intact. CUDA passed a tiny
operation in the user's venv, and 434 GiB of project-disk space was free.

The unchanged V4 launcher is running in host tmux
`plan19-current-context:worker`, PID **4623** at verification. The active
fifth development trajectory is **H2-off**, all-head rank-two STM with FD
disabled, unit `trajectory-f5cfc70fecbd`. It resumed at **704 acquisitions,
2,516 accepted fits and 55 completed episodes**, stage `fit`. Accepted
fits subsequently reached **2,522**, verifying real optimizer advancement.
The parent reports `running` without an error at about **13.52 cumulative
active hours**. Initialization and completed trajectories were reused, not
recomputed. No scientific settings or completed artifacts were changed.

Follow-up verification: collection also resumed. H2-off reached **710
acquisitions and 2,596 accepted fits**, entering reward labeling without an
error. A manual artifact-only notebook refresh completed successfully.

The artifact-only 15-minute heartbeat is running in `:report`, PID **4636**.
Keep using the same append-only worker/report logs and V4 resume command
below; check live workers before any further restart. Retain the **30-hour
cumulative cap**, one-hour closing reserve and **two required fresh paired
R/O/F replicas**, with no one-replica fallback. The existing remaining-time
forecast is 16.3–21.7 hours, so the cap may constrain fresh allocation; honor
the explicit allocation guard rather than silently extending time or
reducing scope. This is still development, not fresh confirmation.

## Current: V4 Resumed; H1-off Optimizer Advancement Verified (2026-12-08)

The user returned the node and authorized resumption. The latest paused
parent/child manifests and recovery-state checksums passed read-only checks;
the three sealed R/A1-off/A2-off trajectories remain intact. A tiny CUDA
operation passed in the user's venv on the RTX 4070. No worker or tmux
session existed before launch; available project-disk space was 436 GiB.

The V4 launcher is running in host tmux `plan19-current-context:worker`,
PID **5182** at this check. It reused sealed initialization, readiness,
baseline and completed trajectories, then resumed **H1-off** unit
`trajectory-d854c7630abd` at 854 acquisitions. Accepted fits advanced from
**3,096 to 3,100**, verifying actual optimizer continuation rather than
worker liveness alone. Parent status is `running`, no campaign/report error
is present, and cumulative charged active time is about **11.674 hours**.
No scientific settings or completed artifacts were changed.

Follow-up verification: pending fits finished and collection resumed. H1-off
reached **861 acquisitions and 3,148 accepted fits**, entering reward labeling
without an error. The notebook was refreshed artifact-only after this resume.

The artifact-only 900-second heartbeat is alive in `:report`, PID **5294**.
An initial heartbeat exited because it read the historical `paused` status
before worker startup completed; it was relaunched only after the parent
became `running`. This is a reporting startup-order issue, not a training
failure. Future resumes should start the heartbeat after that transition.
Worker/report output appends to `current-context-fix12-v1-worker.log` and
`current-context-fix12-v1-report.log` beside the run root in `phase3/`.

Keep the 30-hour cumulative ceiling, one-hour closing reserve and **two
required fresh paired R/O/F replicas**. Do not start another worker while
this one is alive. The resume command remains the V4 command below; use
the campaign `stop` command for a future requested pause. Paused downtime
was not charged. Development is still in progress, not fresh confirmation.

## Current: Gracefully Paused For Node Reuse (2026-12-08)

The user requested the node. The campaign's `stop` command wrote `STOP`;
the worker checkpointed, reported `paused`, exited normally and released
CUDA. The reporting heartbeat was then stopped and a final artifact-only
notebook refresh completed successfully. The worker, simulator and reporter
PIDs are gone, and NVIDIA lists no remaining compute process. Do not resume
until the user returns the node. Keep `STOP` in place meanwhile.

Root: `cache/numerical_experiment/picar/phase3/current-context-fix12-v1`.
Cumulative active charge is **11.6366 hours of the authorized 30 hours**,
including prior work; paused downtime must not be charged. Three of the
12 planned comparison trajectories are sealed: R (1,035 acquisitions),
A1-off (1,025) and A2-off (1,024). These are development results, not fresh
confirmation. The active fourth trajectory is **H1-off**, all-head rank-one
STM with FD disabled, unit `trajectory-d854c7630abd`. It is saved at
**854 acquisitions, 3,096 accepted fits and 66 completed training episodes**,
stage `fit`, with no current episode. Resume the pending work; do not repeat
initialization, sealed trajectories or completed evaluation panels.

The latest parent and child transaction manifests and recovery-state bytes
were checksum-verified read-only after exit. Parent commit:
`9e704e5f2ed04fe28c3bfb3f6d404d00`; child commit:
`dc967312b8524523a92db01154604dc2`. This was a bounded latest-checkpoint
check, not a replay of the full historical journal. No campaign/report error
was recorded. `plan19_results.ipynb` now reflects the paused checkpoint.

On authorization to resume, first check for existing workers, then use only
the V4 launcher (not historical commands below):

```bash
~/.venv/bin/python -u -m numerical_experiment.picar_current_context_tokens_v4 \
  --resume --clear-stop --offline
```

Use host tmux session `plan19-current-context` if detached execution is
appropriate; the previous session may have disappeared when its final pane
exited. Restore the artifact-only heartbeat in a separate window with
`~/.venv/bin/python -u -m numerical_experiment.picar_current_context.live_report`.
Retain the 30-hour cumulative ceiling, one-hour closing reserve, mandatory
two fresh paired R/O/F replicas, V4 token/recovery receipts and frozen
scientific settings. Do not silently downgrade the fresh assessment.

## Current: Token Repair V4, Coupled Recovery Verified (2026-12-08)

Use `~/.venv/bin/python -u -m numerical_experiment.picar_current_context_tokens_v4 --resume --clear-stop --offline`.
This supersedes all earlier token-repair launchers. Root/session remain
`current-context-fix12-v1` / `plan19-current-context`; check workers first.
Keep the 30-hour cumulative cap, one-hour closing reserve and two required
fresh paired R/O/F replicas. Reuse all sealed initialization and trajectories.

The final recovery correction compares the **current** advice clock while
the special token-recovery session is active. Recovery submits once for the
retried inference and again when opening its command; the second submission
must not redraw advice at an unchanged physical clock. Normal later clocks
retain the original coach. V3 used only the original saved clock and still
hit this guard; its producer/trace are preserved and no new training row was
committed. Disposable startup simulator actions are not scientific evidence;
continuation restores the committed physics snapshot and sequence ledger.

**86 focused unit tests passed**, including a coupled threaded control/coach
test of the two submissions. The actual saved PyBullet boundary and original
coach were also replayed with a lightweight test policy in the explicit CPU
integration `test/integration/test_picar_saved_token_recovery.py`: **passed
in 3.59 s**. The probe neither trains nor modifies the source experiment.

V4 retains V2's exact numerical runner/scoped encoding and its sealed GPU
acceptance (p95=.575542 s, p99=.575841 s); no third benchmark is needed for
this coaching-only recovery correction. Its own producer/runner/protocol is
write-once under `reporting/tokens4096-v4`, and it pins the V3 preflight
launcher plus unchanged V1/V2 helpers. Original failure bytes remain preserved
in the sealed diagnostic checkpoint. Verify/record actual A2-off advancement
past 306 acquisitions after launch, not just worker liveness.

**Online continuation VERIFIED:** host tmux `:worker` (PID 11514 at this
check) advanced A2-off to **307 acquisitions**, completed the interrupted
22-interval episode and entered reward labeling without an error. The saved
session failure is now null; next sequence=22. Its recovery receipt records
one advice-submission reuse, zero discarded observations and zero repeated
committed actions. The receipt's primitive version is V1 because V4 reuses
that pinned recovery implementation; the operational producer is V4.
The recovered episode has **zero timing fallbacks**, service p95=.57533 s,
p99=.72527 s and max=.76275 s, including the recovered action. These are
engineering checks, not an applied learning claim. The notebook was refreshed
artifact-only and the 15-minute report window is alive. The original failure
payload preserved in the V2 diagnostic was checksum-verified again.
Subsequent check: reward labeling finished, completed episode count reached
20, and fitting advanced from 1,064 to 1,068 steps. The worker was using CUDA
with no campaign error, at about 8.26 cumulative active hours. This verifies
both inference recovery and renewed optimizer work.

## Current: Saved-Guidance Recovery V3 (2026-12-08)

Use `~/.venv/bin/python -u -m numerical_experiment.picar_current_context_tokens_v3 --resume --clear-stop --offline`.
This supersedes both older token launchers below. Root/session remain
`current-context-fix12-v1` / `plan19-current-context`; check existing workers
before starting a duplicate. Keep the 30-hour total active cap and two required
fresh paired R/O/F replicas. Do not downgrade or rerun sealed initialization.

V2's role-scoped acceptance PASSED: max 2,056 tokens, cold p95=.575542 s and
p99=.575841 s. The frozen evaluator then initialized correctly. Recovery
subsequently hit the coach's duplicate-clock guard: the saved advice gate
had already been drawn, so calling `advance` again would be wrong. No online
observations/fits advanced during that attempt. V3 reuses the existing public
coach context at the recognized overflow recovery clock, preserving all gates,
advice, statuses and RNG state. After time advances, normal coaching resumes.
The numerical runner/encoding is identical to V2; its sealed acceptance is
reused, not recomputed or reinterpreted as another live episode panel.

V3 pins the immutable V1/V2 helper hashes and publishes producer/runner/protocol
under `reporting/tokens4096-v3`. **84 focused tests passed**, including actual
threaded control failure/recovery and real ActionGuidance duplicate-clock/RNG
preservation. The exact original failure snapshot remains in the sealed
diagnostic checkpoint. Record verified online advancement here after launch.

## Current: Role-Scoped Token Repair V2 (2026-12-08)

Use `~/.venv/bin/python -u -m numerical_experiment.picar_current_context_tokens_v2 --resume --clear-stop --offline`.
This supersedes the V1 launch instruction below. Check host tmux first;
session/root remain `plan19-current-context` / `current-context-fix12-v1`.
The user's token-repair authorization, 30-hour cumulative cap and two required
fresh paired R/O/F replicas remain unchanged.

V1's targeted audit passed: max input 2,056 tokens, cold p95=.580006 s and
p99=.581309 s; accepted old inputs were exactly unchanged. However, startup
then rejected a globally changed token limit because the frozen reward
evaluator requires **2,048**. No online learning advanced. V1's producer,
runner and successful diagnostic remain immutable. Its diagnostic checkpoint
also preserves the exact original failed trajectory snapshot bytes.

V2 keeps the base/frozen evaluator at 2,048 and scopes **4,096 only to learner
encoding**, under the existing shared-model lock with exception-safe restore.
It pins V1 helper SHA256
`7c888b31252118cb014b6e1ff4cb1557f027fa8dc8e219afd74086b952a026fd`.
Recovery logic is unchanged and only admits the reconciled known overflow
boundary. A separately versioned targeted audit must pass again before
learning. Tests confirm concurrent evaluator calls cannot see the learner's
temporary allowance; **82 focused tests passed**. Scientific fingerprints
still match the original configuration. Publish V2 provenance/acceptance
under `reporting/tokens4096-v2` and `diagnostics/tokens4096-v2`.

Cumulative charge after V1 startup was **8.0586 hours**. A2-off remains at
306 acquisitions; R/A1-off and initialization are sealed and must be reused.
Future resumes retain the cumulative support charge instead of adding old
preparation allowances again. Record V2 acceptance/advancement here once
verified; do not relabel an inference audit as a full new live readiness panel.

## Current: 4096-Token Repair Authorized; Acceptance Being Prepared (2026-12-08)

The user authorized increasing the input allowance and proceeding with the
repair. This supersedes the no-relaunch instruction in the diagnostic entry
below. **Do not use the old budget-only launcher**, which still loads the
2,048-token guard. Use:
`~/.venv/bin/python -u -m numerical_experiment.picar_current_context_tokens --resume --clear-stop --offline`.
The root and tmux session remain `current-context-fix12-v1` and
`plan19-current-context`; inspect live processes before launching a duplicate.

The new version raises only the input-token allowance to **4,096**. CPU
reconstruction of the checksummed saved physical history reproduces the
failure at **2,056 tokens**. The original failure snapshot is pinned at child
transaction `3731fc8d2dc6418a895a73c6d27e2798` for the targeted acceptance
audit. Previously accepted processed inputs must be bitwise identical; no
truncation, prompt/architecture change, new initialization or Fisher rebuild.
Plan19.md section 22 documents the authorization and recovery invariants.

The session needs a specific control-boundary recovery as well: it saved the
overflow failure after all 21 intervals had been harvested, with no open
command, pending queue, pending prediction or ambiguous RPC. Highwater=20 and
next sequence=21. Clear only this recognized failure in a copy of the session
state, re-infer at the current paused physical boundary and then issue a new
command ID. No accepted action or acquisition is repeated/discarded. Normal
resumes and unrelated failures retain their original behavior. A threaded CPU
protocol test now covers the entire error/snapshot/restore/resume path.

The launcher retains the 30-hour cumulative cap, one-hour closing reserve and
mandatory two fresh paired R/O/F replicas from the previous immutable budget
receipt. It records its own producer/runner/protocol under
`reporting/tokens4096-v1`. A separate checksummed scalar audit under
`diagnostics/tokens4096-v1` must pass cold saved-history p95<=.95s and p99<1s
before resumed learning; original live guards remain unchanged. Record actual
acceptance and launch progress here after GPU verification.

## Current: Context-Token Overflow; Repair Needed Before Resume (2026-12-08)

This supersedes the running-status entry below. The user noticed computation
had stopped and subsequently restarted the node. The saved worker traceback
and campaign status establish **an inference exception before the reboot**,
not completion or exhaustion of the approved budget. Do not blindly restart
the same failing configuration.

Root: `cache/numerical_experiment/picar/phase3/current-context-fix12-v1`.
Saved status: `failed`; cumulative charged active time **7.7806 hours** of the
authorized **30-hour total**, with **two fresh paired R/O/F replicas still
required**. There are **2/12 sealed complete comparison trajectories**:
R (`trajectory-a21728014f03`, 1,035 acquisitions, 2.1876 active hours) and
A1-off (`trajectory-c7fd8ae8be1c`, 1,025 acquisitions, 2.1391 hours).
Counts can exceed 1,024 because acquisition finishes an episode. Both remain
development evidence, not fresh confirmation or an established winner.

The failed third trajectory is **A2-off**, unit `trajectory-cd2d3b8ecf9b`,
saved at **306 acquisitions**, 1,064 fits, 19 completed episodes and 21 captured
intervals in the incomplete current episode. Its inherited progress label `G`
is not the scientific condition; frozen settings identify A2-off. Current
episode is `train:7471015040039614985:43`, seed 7471015040039614985.

Exact failure:
`ControlSessionError: inference failed: ValueError: role context exceeds max_tokens; no silent truncation`.
The learner's current-context input uses `dense_roles.prepare_conversation`,
which rejects a processed multimodal request above **2,048 input tokens**.
`models.render_context` bounds rendered history by characters, not the full
tokenized system prompt, image placeholders and user request. The checkpoint
contains 15 context entries (including the permanent task) and 13 superseded-
guidance status entries. Coaching/history accumulation can thus exceed the
separate input-token bound even though only four visual frames are retained.
This is an engineering/context-budget failure, not evidence against A2 or FD.

Read-only checks after reboot verified both sealed trajectory receipts and
the latest parent/child transaction manifests and recovery-state checksums.
No completion marker exists for the campaign; no report error was recorded.
No tmux session remains. No source, prompt, cap or checkpoint was changed and
no experiment was relaunched during diagnosis. A repair should preserve
already accepted inputs and active instructions, inspect the saved overflowing
case, and recheck live action latency before continuation. Changing the
conditional representation or truncating instruction history is not silently
authorized by this diagnostic entry. Preserve all existing seals, the
30-hour authorization receipt and the mandatory two-replica scope.

## Current: Two-Replica 30-Hour Resume Authorized (2026-12-07)

The user has returned the node, requested **two fresh paired replicas**, and
raised the **total cumulative active ceiling to 30 hours**. This supersedes
the one-replica fallback and the historical pause/cap instructions below.
Do not silently downgrade to one replica. All scientific settings, paired
seeds, initialization and completed artifacts remain unchanged.

Use the separately versioned operational launcher, not the original 24-hour
entry point:
`~/.venv/bin/python -u -m numerical_experiment.picar_current_context_budget --resume --clear-stop --offline`.
Root remains `cache/numerical_experiment/picar/phase3/current-context-fix12-v1`.
Session remains `plan19-current-context`; check host tmux/progress before
launching another worker. The new wrapper changes only the closing guard
to 29 active hours, the displayed cap to 30, and the budget available to
fresh allocation. Its allocation adapter requires two complete R/O/F seeds
under the existing measured-cost safety margin; insufficient budget pauses
resumably rather than selecting one. One hour remains reserved for closing.
The original resolved configuration still records its historical 24-hour
cap, preserving all unit identities and source fingerprints. The actual
authorized controls, wrapper source and generated runner are published
write-once under `reporting/budget30-two-replicas-v1`. Reporting displays
the new cap and mandatory replica count from that separate receipt.

Preflight: CUDA works on the RTX4070; frozen source fingerprints match;
50 focused wrapper/campaign/report tests passed. Resume from the saved R
development trajectory at 548/1,024, including its pending labeling stage.
Do not repeat sealed initialization, readiness or baseline work. Prior
cumulative charge was 3.8425 hours; the forecast for two fresh replicas
remains provisionally 23--27 additional active hours, to be refined after
the first complete trajectory. No larger data or architectural scope was
authorized. Graceful stop remains the original `picar_current_context stop`
command; the 15-minute `picar_current_context.live_report` heartbeat remains
artifact-only. This entry will be updated after launch verification.

**Launch verified:** the wrapper is running in `plan19-current-context:worker`
and reattached to the original `trajectory-a21728014f03`, without creating a
replacement unit. Progress reports `running`, a 30-hour ceiling and 12 planned
trajectories. The 15-minute `:report` window has refreshed the notebook; no
report error was recorded. Original config bytes and scientific hashes match
the saved identity; published wrapper/runner hashes also verify. The launch
added a conservative **600-second preparation allowance once** to the prior
630.464-second support ledger (`--support-seconds 1230.4639122486115`);
future resumes must preserve that cumulative value, not add it again. Startup
and subsequent active runtime are charged automatically. Check current progress
for the latest acquisition count, and never start a duplicate worker.
The pending 22-interval labeling completed after restoration: the child
advanced from 34 to 35 episodes and from 1,968 to 1,972 fits, with CUDA fitting
active and no campaign/report error. This confirms resumed scientific work,
not merely a live process waiting on recovery.

## Current: Cleanly Paused At User Request (2026-12-07)

This entry supersedes the running-status entry below. **Do not restart until
the user returns the node.** The current-context worker acknowledged STOP,
checkpointed and exited normally. The reporting heartbeat was then stopped.
No experiment tmux session or CUDA compute application remains.

Canonical campaign: `cache/numerical_experiment/picar/phase3/current-context-fix12-v1`.
Parent status is `paused`, cumulative charged active time **3.8425 hours**.
Initialization, feature contract, full 24-episode readiness and the shared
development baseline are complete and sealed. The first development trajectory
is **R (Replay/EWC; no STM or FD)**, saved at **548/1,024 acquisitions**,
1,968 fits and 34 finished episodes, with 22 captured intervals awaiting the
current labeling stage. The inherited child progress calls the condition `G`;
the unit's frozen settings correctly identify scientific condition `R`.
No full comparison trajectory is complete yet; do not interpret partial
development outcomes as a selected or confirmed winner.

Active child: `units/trajectory-a21728014f03`. Both parent and child latest
transaction manifests and recovery-state checksums were verified read-only
after shutdown. The notebook's paused report was written without report error.
STOP remains present. No scientific code or settings changed for this pause.

**Remaining-time forecast:** the partial R trajectory consumed 3,697.65 seconds
(1.027 hours), implying about 1.92 hours per full trajectory under a simple
548-to-1,024 extrapolation. Allowing for the remaining evaluation panels,
STM/FD cost and closing work, provisionally expect **17--20 additional active
hours with one fresh paired R/O/F replica**, or **23--27 hours with the original
two replicas**. These are planning ranges, not measured complete-trajectory
costs. The one-replica fallback is already authorized; the existing selector
chooses allocation from completed development timings before fresh assessment.
Do not raise the cap or silently reduce trajectory lengths. There are
**20.16 active hours left to the 24-hour ceiling**, including the one-hour
closing reserve (19.16 hours before that reserve starts). The second fresh
replica may therefore not fit. The machine progress forecast still contains
the earlier provisional 14--20-hour range until a complete trajectory updates
it; this measured partial-run estimate is newer. Reforecast after R completes.

On a later user-authorized resume, verify no worker is alive, then use:
`~/.venv/bin/python -u -m numerical_experiment.picar_current_context run --resume --clear-stop --offline --stage all`.
The saved config restores the explicit optional model override. Resume the
pending labeling/fit work; do not repeat data acquisition or refit sealed
initialization. Restart the 15-minute reporting heartbeat if using tmux.

## Current: Shared-Current-Context Repair Authorized And Started (2026-12-07)

**Update: runtime repair VERIFIED; comparison still running.** All 24 live
readiness episodes passed: 0/264 non-startup fallbacks, p95=.44729s,
p99=.52521s, longest streak=0. The worker has moved to shared baseline
evaluation and then the approved development/fresh comparison. Do not launch
a duplicate. No online learning result is established by readiness.

Sealed new initialization units: `distillation-187d2a245c5f` (60 epochs,
selected epoch13; validation KL .283247), `selection-b8f477c46576`,
`features-4345f3f8e3d8`, `initial_fit-77547213145e`, and
`initial_archive-240db6a1c1d5` (3361 uniform contributions; diagonal relative
error1.2543e-6; no initial pi decay). Contract `feature_contract-21aeb7b16154`
matched 19 cold/warm histories exactly; readiness `readiness-7093cb79f2be`
is sealed. These initialization assets must be used together, not mixed with
the old feature representation/archive. The new campaign reconstructs its
source dictionary from these units automatically on resume. Cumulative
active charge at readiness completion was about2.67h of24h, including V4 once.

The user requested implementation/execution of the smaller runtime repair.
Plan19.md section 18 records the authorized changed representation; persistent
cross-decision LSTM memory remains deferred (section 17). This entry supersedes
the historical no-authorization statements below, but does not admit V4.

New package: `numerical_experiment.picar_current_context`.
New root: `cache/numerical_experiment/picar/phase3/current-context-fix12-v1`.
Worker log: `cache/numerical_experiment/picar/phase3/current-context-fix12-v1-worker.log`.
Host tmux session: `plan19-current-context`, launched with `--resume --stage all`.
Do not start a duplicate worker. Inspect progress/log and host tmux first.
The acceptance suite passed **360 tests**, including exact minibatch resume,
uniform initial Fisher and cold/warm fake live/offline feature equivalence.
Host CUDA is available on the RTX4070. Both coding agents have finished/closed.

All 4,112 source histories passed read-only integrity/split checks: 3,361 train,
751 validation, episode-disjoint, matching the accepted old training IDs.
Source visual rows are retained; each history's last context row is broadcast
across its visual frames. Refit the accepted fourfold student, regenerate head
features, fit critics and build a new uniform rank64+diagonal initial Fisher.
The old archive/online endpoints are not compatible initialization substitutes.
The new live encoder uses one full current Qwen prefill, unchanged precision,
all four visual frames and the same reset-per-window LSTM execution. No new
teacher collection or persistent hidden-state implementation was started.

The complete 24-episode readiness panel must pass the approved p95<=.95s,
p99<1s, fallback<=1% and streak guards before renewed development/fresh
learning. The incompatible old-weight reevaluation block is omitted. Existing
Fix12 R/O/F development/fresh selection rules and the 24h cumulative cap/1h
reserve remain. Prior V4's 1.693h is carried once, plus 630.464s implementation
support at launch; subsequent active time is checkpointed by the new campaign.

Resume, only after checking no worker is alive:
`~/.venv/bin/python -u -m numerical_experiment.picar_current_context run --resume --clear-stop --offline --stage all`.
The saved orchestration config recovers the explicit optional local model
override; a fresh clone still uses the declared default model download.
Graceful halt: `~/.venv/bin/python -m numerical_experiment.picar_current_context stop`.
Artifact-only report: `~/.venv/bin/python -m numerical_experiment.picar_current_context report`.
The report heartbeat module uses a 15-minute interval; notebook updates after
sealed units also remain active. Notebook content is a new tagged section,
preserving the old failed-gate plots and earlier science unchanged.

## Current: Fix 12 Held At Failed Runtime Gate (2026-12-07)

**Do not resume learning.** V4 is cleanly stopped and records
`engineering_review_required`; STOP remains. No comparative learning or new
initialization has run. The 24-hour cap was not exhausted; the primary runtime
cannot satisfy its declared gate. All agents and GPU probe jobs have exited.

**Deferred recurrent-memory debt:** the user requested documentation, not an
architecture change. The LSTM is recurrent within its four-frame token stream
but resets hidden/cell state between decisions. Plan19.md section 17 records
persistent-state execution and replay implications. With the currently frozen
recurrent model/projections, head-only replay could still sample individual
transitions using versioned current/next recurrent features. Sequence warmup
and state-staleness handling become necessary considerations if recurrent
weights also change. No implementation or new experiment is authorized here.

Canonical root:
`cache/numerical_experiment/picar/phase3/action-delivery-fix12-v4`.
Worker log: `cache/numerical_experiment/picar/phase3/fix12-v4-worker.log`.
The source implementation passed 276 tests and exact numerical comparison
(19 histories x 7 weight states; every measured error zero). The live timing
attempt was stopped after 8 completed episodes plus a saved partial episode:
23/119 non-startup fallbacks, p95 1.073s, p99 1.142s, longest streak 11.
`readiness_failure-*` is a separately sealed artifact-only early-failure
reduction. The original `readiness-*` attempt remains incomplete; do not mark
it complete or discard its recovery state. The notebook exposes this clearly.

Final closeout tests cover 278 cases, including reporting of the derived
failure/recordings. Runtime architecture/calibration/selection code is written,
but its learning stages were never admitted. Original Fix10 initialization,
all six Fix11 endpoints and completed V1/V3 diagnostics are preserved.

Final ledger: **1.693 active hours** (about 1.7h), including implementation,
failed probes and diagnostic closeout once. Verified no tmux sessions, Fix12
worker/profiler processes or CUDA compute applications remain. The notebook
validates, its concise readiness figure was visually inspected, and its
gallery contains eight saved video links. `git diff --check` is clean.

See plan19.md section 15 for the measured next alternative: keep four visual
frames but evaluate current language/action context once per action. On eight
available high-latency accepted-policy histories, its isolated cold timing was
.36--.57s. It changes the conditional representation and requires user-approved
planning plus renewed student/head fitting and uniform initial Fisher before
learning. Existing 4x `features_raw` token streams can potentially supply the
new inputs without new Qwen teacher collection. Do not silently reuse the old
archive or claim a pure old-endpoint runtime comparison after that change.

The user has now approved p95 <= 0.95s, conditional on a complete 24-episode
panel passing all other checks. This does not unblock V4: p99/fallback and
consecutive-fallback requirements also failed. No representation change or
refit was authorized; see plan19.md section 16. The latest batching probe failed
the predeclared BF16-aware numerical criteria too. Both probe artifacts include
their producer and are linked in the plan. No rejected candidate is accepted.

The active ledger began **2026-12-07 15:44:22 UTC**, with no borrowing interval
in this turn. Final diagnostic closeout updates its cumulative charge once.
Do not sum V1/V3 charged totals on top of elapsed support; those were already
carried into V4. Current source now includes the artifact-only failure sealer,
so do not force-resume V4 with a mismatched frozen source fingerprint. Any
scientific continuation needs a new explicit version and the agreed repair.

## Current: Fix 12 V4 Acceptance Being Prepared (2026-12-07)

V4 has now launched in tmux `plan19-fix12` with `--stage all`. Its own
compatibility and sustained-readiness gates prevent premature learning. The
acceptance suite passed **276 tests**. Log:
`cache/numerical_experiment/picar/phase3/fix12-v4-worker.log`.
The new calibration module/tests are integrated and all subagents are closed.
Read progress/log before resuming and do not duplicate the worker. The
report-only heartbeat can use the new default V4 root after running status
is published; an old report process may still point to V3, so inspect it.

V3 stopped normally at `engineering_review_required`: populated causal KV
reuse failed the fixed numerical tests. Its four completed units are sealed;
no live episode or learning ran. Do not resume it or loosen its limits. The
largest actor discrepancy was .854, local Fisher diagonal relative error .143.
An isolated longer-suffix guard did not repair that candidate.

V4 uses **full serial language prefills, no KV reuse**, exact frozen weight
memoization and the checkpoint successor-race fix. A new fixed-grid vision
CUDA graph retains the original numerical operations and matched three saved
images bitwise, with about .018s vision time. Late encoder probes were .75--.80s
before full capture/coaching overhead, so sustained readiness is still required.
The absolute 1e-5 feature gate is restored. Planned root is
`cache/numerical_experiment/picar/phase3/action-delivery-fix12-v4`.

Additional pre-learning campaign repairs are listed in plan19.md section 14.
The bounded calibration implementation is complete; parent owns integration.
All agents are closed. Temporary GPU profiling sessions have exited.
Keep charging support from **15:44:22 UTC** once; new V4 support includes all
V1/V3/engineering costs, not their sum plus elapsed wall time. No node borrowing
has occurred. Retain the 24h total cap / 1h closing reserve.

## Current: Fix 12 V3 Engineering Readiness Pending (2026-12-07)

V3 is now launched in tmux `plan19-fix12` with `--stage all`; its internal
parity/readiness gates prevent learning unless both pass. Log:
`cache/numerical_experiment/picar/phase3/fix12-v3-worker.log`. The first launch
charged **3337 support seconds** for all earlier work once. The acceptance
suite passed **240 tests**. A running worker must not be duplicated. Report
updates occur after sealed units; the reporting heartbeat can be run separately
with `python -m numerical_experiment.picar_action_delivery.live_report`.

V1 is cleanly paused, STOP retained, at about .405 charged hours. Its four
completed units and failed live-readiness evidence are preserved. No learning
has run. V2 was an engineering candidate only, not a launched campaign.

Current code targets `cache/numerical_experiment/picar/phase3/action-delivery-fix12-v3`.
It repairs the snapshot successor race and tests mathematically equivalent
causal KV reuse plus exact frozen dequantization caching. Refer to plan19.md
section 13 for the fixed BF16/likelihood/Fisher compatibility tolerances. The
new parity test explicitly exercises populated caches and late V1 histories.
Do not use the rejected batching/concurrency/graph/pruned-MLP paths in learning.

The active work ledger began **2026-12-07 15:44:22 UTC**. No borrowing interval
has occurred during this turn. At first V3 launch, pass elapsed support seconds
from that timestamp, including implementation, V1 and all probes once. Do not
add V1's .405h a second time. The 24h total ceiling / 1h reserve are unchanged.
The full runner performs parity and the full 24-episode check first, and
advances only if both pass. Inspect the latest log/status
before starting and never duplicate a live worker. Preserve all source assets.

## Current: Fix 12 V1 Audit And Readiness Launched (2026-12-07)

The authorized worker is in tmux `plan19-fix12`, launched with `--stage readiness`.
Canonical root: `cache/numerical_experiment/picar/phase3/action-delivery-fix12-v1`.
Append-only log: `cache/numerical_experiment/picar/phase3/fix12-v1-worker.log`.
Do not duplicate it. The worker stops after audit/coaching/parity/readiness;
the remaining stages need `--resume --stage all` after readiness passes.

Implementation and preliminary GPU probes are charged through the launch's
support ledger, measured from the start of this active turn. The 24h total
cap / 1h closing reserve apply. All non-report scientific code is frozen;
reporting-only work may continue without changing the scientific fingerprint.
The initial integration suite passed 156 tests. The exact serial shared-vision
candidate preserves source features on tested histories; batched language
inference was rejected for parity/margin. Sustained readiness is pending.

Continuation uses the same explicit optional model-path override recorded in
the orchestration config, `--offline --resume --clear-stop --stage all`, via
`~/.venv/bin/python -u -m numerical_experiment.picar_action_delivery`.
Read status/last log before doing so. CLI `stop` requests a graceful checkpoint;
`report` refreshes the artifact-only notebook. Source model defaults still
download the pinned model into project cache when no override is supplied.
Preserve every completed Fix 10/11/12 unit and `mathematical_overview.ipynb`.

## Current: Fix 12 Authorized, Implementation In Progress (2026-12-07)

The user authorized full Fix 12 execution with parallel agents and the proposed
24-active-hour cap. New code lives in `numerical_experiment/picar_action_delivery`;
planned root is `cache/numerical_experiment/picar/phase3/action-delivery-fix12-v1`.
The parent owns encoder/campaign/GPU work; two bounded agents own artifact
audit/reporting and geometric-coach/video components. No Fix 12 learning has
started. First establish full-window numerical parity and sustained action
delivery. Initialization defaults to the sealed Fix 10 pre-online snapshot.

## Current: Fix 11 Complete; Fix 12 Drafted For Review (2026-12-07)

The sealed Fix 11 orchestration reports `completed`, with all eleven learning
trajectories and the final audit finished at about **15.808 active hours**.
The running/paused entries below are historical; do not resume that campaign.
Its canonical root remains
`cache/numerical_experiment/picar/phase3/stm-shape-fix11-v2`.

User inspection exposed systematic stops in the recordings. Artifact/code
review found that "Startup / fallback action" is a misleading video label,
not delivered coaching: the controller forces neutral drive for pending or
expired inference. In 60 selected evaluation videos, 71--75% of non-startup
intervals used fallback. Later-episode inference commonly exceeded the
one-second deadline. These are selected-video diagnostics, not a full-campaign
estimate, and they do not establish that the student learned to stop.

The user requested a new sub-phase draft. **Phase 3 Fix 12: Reliable Action
Delivery And Renewed Learning Comparison** is appended to `plan19.md` for
review only. No Fix 12 implementation or experiment has started. Its proposed
24-hour ceiling is not execution authorization. Follow its artifact audit,
semantics-preserving runtime repair, sustained readiness, frozen-checkpoint
evaluation and renewed development/fresh comparison in order after approval.
The FD-free STM base will be selected independently rather than inheriting
H2 automatically. Preserve all prior scientific artifacts and source behavior.

This drafting turn changed only the plan and this handoff. The results notebook
was not regenerated; its Fix 10/11 summaries and collapsed recording galleries
from the prior reporting task remain in place. Leave the theory notebook alone.

## Current: Fix 11 Second-Seed Assessment Running Again (2026-12-06)

The user explicitly requested resumption, superseding the pause below. No
worker survived and the GPU was available. Reverified the saved orchestration
and partial-trajectory transaction identities listed below, including manifest,
configuration, recovery-state and compact-history hashes. All 16 sealed units
validated; frozen scientific source fingerprints match. No completed path or
selection was changed.

Restarted `plan19-fix11` with the unchanged V2
`--resume --clear-stop --offline` command and append-only worker log. Restarted
`plan19-report-fix11` after the campaign published running status, so the report
helper would not exit on the old paused status. Both workers are live; GPU
startup and notebook refresh succeeded, with no reported error.

The second-seed F-off trajectory resumed at 614 acquisitions / 448 fitting
events and advanced to **626 acquisitions, 28 episodes and 468 fitting events**,
with finite data NLL. Eight of 11 trajectories remain sealed; the rest of this
path, second-seed H2 and second-seed R will run automatically before the final
audit and closeout. Charged time was about **12.437 active hours** at verification;
the borrowing interval was not charged. The updated **3--4 remaining active
hours** estimate below remains the appropriate rough forecast, not the stale
root forecast. The 24h ceiling / 23h closing reserve are unchanged. Do not
duplicate a live worker or re-charge earlier support work.

## Current: Fix 11 Gracefully Paused For Node Borrowing (2026-12-06)

The user requested a clean halt. The stop request was honored normally; the
campaign reports **paused**, the experiment worker exited and GPU compute
memory was released. The report helper published the paused notebook and then
exited. Keep `STOP` until a later explicit resume request. Do not restart now.

All five development paths and all three first-seed assessment paths are sealed:
**8 of 11 planned trajectories**, with 16 completed units. The second-seed
assessment runs in reverse order. Its **F-off / H2-shape** trajectory is saved
at **614 acquisitions, 27 episodes and 448 fitting events**; the H2 and R paths
for that seed have not started. Selection remains H2; no recipe or scientific
source changed during the stop.

Verified the canonical orchestration recovery transaction
`2fc0b15cce0d4100914810a7f64992f6` and active trajectory recovery transaction
`8e1a2ae57fd549d58d42863b8669c99d` in
`units/trajectory-c09cb1b30247`: configuration, manifest, recovery-payload hashes
and all compact-history references passed. Scientific source hashes still match
the frozen V2 configuration. The artifact-only reader validated all 16 sealed
units and the one pending path. The committed charged ledger is
**12.3946565 active hours**, including **.6615466 hours** on the partial path.
Do not charge the borrowing interval.

Updated remaining estimate: **3--4 active compute hours**, including startup,
the remainder of F-off, two full assessment paths and final audit/reporting.
The first-seed assessment paths took 1.249h (R), 1.275h (H2) and 1.361h (F-off),
giving a central remaining path estimate of about 3.22h before closeout overhead.
The root's old 7.44--10.51h forecast was saved after development and is stale;
do not present it as the current remaining estimate. The original 24h ceiling
and 23h closing-reserve guard are unchanged.

After the user authorizes resumption, use the existing V2 command below with
`--resume --clear-stop --offline`; verify no live worker first. Recreate
`plan19-fix11` and `plan19-report-fix11` with the same append-only logs. Preserve
all completed units and reuse the interrupted path's saved state.

## Current: Fix 11 Fresh Assessment Resumed (2026-12-06)

The user requested resumption after a node interruption. No experiment or report
worker survived. Scientific source hashes match the frozen V2 configuration;
the artifact-only reader verified 12 sealed units and one incomplete trajectory.
All five development paths are complete. The sealed selection chose **H2**
(rank-two STM on the actor and both critics, scalar outputs capped at rank one)
for the fresh **R / H2 / F-off** comparison on two online seeds. Do not reselect
using fresh outcomes or restart completed development paths.

Before launch, the orchestration recovery transaction
`6acb8924a65e41cc8bc1b872787cfe1e` and interrupted assessment transaction
`ab2c96804a314f7eaa1d49d910ad6f36` passed configuration, manifest and payload
checksum checks. Compact history references also verified. The assessment
checkpoint preserved 510 acquisitions, 22 episodes and 356 fitting events.

Both detached sessions are live again: `plan19-fix11` and
`plan19-report-fix11`, using the unchanged V2 resume command and append-only
logs documented below. GPU startup succeeded; the first fresh R path advanced
to 514 acquisitions, 23 episodes and 372 fitting events, with finite data NLL
and no reported error. The notebook refreshes every 30 seconds and retains the
reporting-only condition key / descriptive legend improvements. No scientific
code, recipe or completed artifact changed for this restart.

At that verification, charged work was about **8.074 active hours**. Five of
11 planned trajectories were sealed; the first of six fresh paths was underway.
The saved remaining forecast is **7.44--10.51 active hours**, based on observed
complete-path cost, not a newly measured endpoint forecast. The unchanged
24-hour ceiling / 23-hour closing-reserve guard still apply. Do not charge the
node's idle/borrowed time or duplicate either live worker.

## Current: Fix 11 V2 Learning Verified (2026-12-05)

Both detached workers are live. The full V2 software unit passed **137 tests**.
Software, reuse, calibration, resource and shared development-baseline units
are sealed. The baseline contains eight unassisted episodes each for Initial A
and Final A. The first development path is **R (Replay/EWC, no STM)**; at the
latest check it had 91 acquired physical intervals, three training episodes
and 48 fitting events, around .585 cumulative active hours. Losses were finite
and the EWC proposal effect/post-step penalty were nonzero. The initial archive
is being used. No trajectory has completed and no learning-effect conclusion
is justified yet.

The canonical V2 root/commands and worker names are immediately below. Its
scientific source hashes match the frozen configuration. The artifact-only
reader validated five sealed units and one incomplete trajectory. The notebook
refreshes every 30 seconds; the reporting-only condition/baseline-count label
improvement passed all 53 report tests. Do not duplicate the active worker.
The worker will perform the remaining development conditions, bounded
correction/selection and fresh R/F/F-off comparisons automatically.

## Current: Fix 11 V2 Survey Launched (2026-12-05)

The authorized Fix11 campaign is in detached `plan19-fix11`; its artifact-only
refresher is `plan19-report-fix11`. Canonical root is now
`cache/numerical_experiment/picar/phase3/stm-shape-fix11-v2`. Worker/report logs
are `phase3/fix11-v2-worker.log` and `phase3/fix11-v2-report.log`.
V1 remains a preserved resource-only pilot; no online trajectories ran there.
V2 corrects one operational resume edge case: a previously admitted optional
retention correction must remain included even if resumption occurs after its
original admission-time budget threshold. It does not alter learning equations,
data, condition grid or the 24-hour total allowance.

All actual V1 work and prior implementation are included once in V2's initial
cumulative support charge. Read V2's ledger; do not add V1 time again.
Focused integration passed 131 tests before this small correction; its new
regression and the selection/evaluation tests passed, and the full software
acceptance runs again inside V2 before GPU work. H1 update/RNG parity and
all source LTM/Fisher checks passed. All three bounded Sol agents finished.

V1 measured warm inference about .26s (1.10s first call), Qwen scoring about
1.41s, head fits .010--.045s, retirement .010--.012s, peak allocated GPU memory
6.95 GB. Its training-only cached strength selection was R=0, A1=3.035738,
A2/H1=12.142952, H2=48.571808; V2 repeats this small check deterministically.
The first full trajectory refines the end-to-end forecast.

Continuation from the checkout:

```bash
~/.venv/bin/python -u -m numerical_experiment.picar_stm_shape \
  --resume --clear-stop --offline
```

Do not duplicate a live worker. Graceful pause is
`~/.venv/bin/python -m numerical_experiment.picar_stm_shape stop`.
The shared post-initialization snapshot stays read-only; the original Fix10
completion below is historical, not an instruction to stop Fix11.

## Current: Fix 11 Authorized, Implementation In Progress (2026-12-05)

The user authorized full execution of **Phase 3 Fix 11**, including parallel
Sol agents and its 24-active-hour ceiling. Fix 10 remains completed and sealed;
reuse its pre-online initialization, never its trained endpoint. New code:
`numerical_experiment/picar_stm_shape`; intended run root:
`cache/numerical_experiment/picar/phase3/stm-shape-fix11-v1`.
Five development shapes R/H1/A1/A2/H2 retain the same 4,193 dense LTM head
coordinates and rank-64 archive; STM has 0/455/135/270/884 parameters.
Fresh comparisons are R, the selected FD shape, and its matched FD-off ablation
on two online seeds, subject to the explicit budget fallback in the plan.

Implementation and CPU acceptance are in progress. No Fix11 campaign has
started yet. Actual source restoration already verified the five parameter
counts and bitwise-equal initial Fisher diagonals on all 3,361 source training
histories. GPU works outside the tool sandbox; use `~/.venv/bin/python`.
Bounded agents own model/learner/calibration, compact storage/reuse, and
reporting respectively. The main agent owns scheduler/trajectory integration.
Do not duplicate workers or mutate old artifacts. Later entries will record
the launch, exact continuation command and verified progress.

## Current: Fix 10 Complete And Audited (2026-12-04)

**No further compute is required for the authorized Fix10 scope.** The root
orchestration and all 16 units have `COMPLETED` seals; no incomplete unit or
experiment/GPU worker remains. The final audit passed, one online G trajectory
completed, and the theory notebook is unchanged. Total charged time is
**27.832064 active hours**, below the approved 33h ceiling. The live progress
snapshot precedes the final summary by about two seconds; use the sealed final
summary for the final ledger. Root `error`/`message` fields carry old history;
status, completion seals and the passed audit establish successful completion.
Do not restart or mutate this completed campaign.

Results: `numerical_experiment/picar/plan19_results.ipynb`, final Fix10 section.
The saved notebook and artifact-only reader both report completion. The 4x fit
finished by its existing patience rule at epoch 105, selecting epoch 65 (minimum
validation KL .3002193). The 1x/2x/4x comparisons share 751 validation histories;
the 4x fit uses 3,361 training histories. This initialization/capability study
does not identify an FD-versus-replay sample-saving statistic or replicated
agent-level significance.

### Reusable Pre-Online Snapshot

Canonical root: `cache/numerical_experiment/picar/phase3/alignment-coverage-fix10-v2`.
The following paths are relative to that root; preserve their configs, manifests,
completion receipts and referenced checkpoint payloads together:

| Artifact | Unit | Final recovery transaction |
| --- | --- | --- |
| Accepted maps/LSTM/actor, selected epoch 65 | `units/selection-048588f4c49b` | `8c810ef098c64e0cb19d28ec4e916205` |
| Actor-preserving initialized critics | `units/initial_fit-024b721f3274` | `287591f184f54d02a11e7273611690ec` |
| Full pre-online learner and rank64 Fisher | `units/initial_archive-3c4c79b7bd2f` | `1e5e8a4615b74fb49683cc7f3fcffde6` |
| Full 4x fit and best-KL/best-steering states | `units/distillation-6052d36268d0` | `074f28139c5e455d9ca8d0f388be0b64` |
| Final online state, separate from initialization | `units/trajectory-346329941404` | `40c63f1de1a54acab244c6098a43a46f` |

A payload is at `<unit>/transactions/<transaction>/state.pt`. Restore the
selected representation plus initial learner/archive for a new online run,
not the already-tuned trajectory. Respect the pinned frozen backbone and the
recorded feature/prompt/preprocessing contract and source/configuration closure.
The Fisher averages all 3,361 training histories equally; no initial pi is used.
Its diagonal accounting relative error is 1.2585e-6 (a bookkeeping check, not
oracle-Fisher accuracy). Later online recovery did not overwrite initialization.

Final audit unit: `units/final_audit-a26ccbffce3e`, transaction
`ff0651573bea433e9c308bdb1628a351`. Root orchestration transaction:
`4f5fcce608984488a57838449253e05e`. At closeout review, completion-manifest,
final-file and recovery-payload hashes verified for root orchestration, the
selection, critics, initial archive, 4x fit, trajectory and final audit. All
earlier operational/reporting receipts remain preserved. Main and report tmux
workers have exited; GPU compute is free. Subsequent work needs a new request.

## Current: Fix 10 Approved For 33 Total Active Hours (2026-12-04)

**Latest instruction: proceed with the recommended 33-hour total and finish.**
The prior run stopped normally at the 25.75h preparation guard, not from a new
numerical/reporting failure. The saved ledger is 25.752945h, cumulative support
1,570.946330 seconds. The 4x checkpoint
`9505da5ac0ad461687772f2220ae721e` verified: epoch 68 / cursor zero, 228,548
exposures; best KL .3002193 at epoch 65. Eight earlier units remain sealed.
Frozen scientific and prior budget source hashes match. Initialization and the
one online G stream are not complete yet.

The user approved **33h TOTAL**, not 33 more hours. New guards: preparation
28.75h, scientific stop 32.25h, closing reserve .75h, protected online 3.5h.
The 30h wrapper and receipt stay unchanged. A separately versioned launcher
publishes its producer/runner/protocol under `reporting/budget-extension-v2`.
Use this command from now on:

```bash
~/.venv/bin/python -u -m numerical_experiment.picar_alignment_budget33 \
  --resume --clear-stop --offline
```

Reporting-only V6 reads the later budget receipt preferentially, validates both,
and shows the current stop message rather than an inherited error for an
allocation-limited pause. Its provenance goes under the V2 budget reporting
directory; the old V5 receipt remains historical. All 60 focused tests passed.
No scientific code/settings, data, original identity or fitting rules changed.
The maximum-240/patience-40 fit continues; do not force acceptance of epoch 68.
Resume the same checkpoint, not collection or a new model. The separately sealed
4x selection and initial learner/Fisher are required before online tuning.

The measured remaining forecast was 3.5--6.5 active hours before this bounded
operational update. Timed support adds 206.978876 seconds once, for cumulative
support 1,777.925206 seconds before normal wrapper bootstrap. The supporting
charge and V6 reader producer/protocol are saved in the new budget directory.
Never re-add previous support or charge node borrowing. Main/report sessions
and append-only logs retain their names. The new main worker has published
`running` / 33h at about 25.823 charged hours, and the report helper is live.
The notebook reader confirms 33h / preparation28.75h while the historical
receipt remains30h. Recovery completed and the fit advanced to saved epoch 69 /
cursor 3,361, with 235,270 exposures at about25.865 charged hours. New transaction
`663023a733764ad3b700831964f34146` passed manifest/payload verification;
scientific and V2 budget-producer hashes still match. Both detached workers are
live, the GPU is in use, and actual notebook output shows the new limits.
Do not duplicate workers. Initialization/online results remain incomplete.

## Current: Fix 10 Resuming The Saved 4x Fit (2026-12-04)

The user requested resumption. No tmux worker survived, and the GPU was free.
Verified the paused transaction `4c3b2a809f7d411eb63f1f580b955b64`, including
its manifest, state payload, model/optimizer state, epoch 35 / cursor 320 and
117,955 exposures. Frozen scientific sources, the budget wrapper/recorded runner
and V5 reporting producer all match their saved hashes. The new main tmux
`plan19-fix10` uses the same budget-wrapper resume command and append-only log.
Recovery completed: sealed collection/features and 1x/2x fits were reused, and
the 4x fit advanced to saved epoch 36 / cursor 3,361, with 124,357 exposures.
New transaction `3204216a2bd74c72a37e5a6f027ddac4` passed manifest/payload
verification and frozen source hashes still match. Both main and notebook
refresher sessions are live, with GPU activity and current notebook output.
At that check the ledger was about 25.487 active hours. Do not duplicate workers.

The restart ledger is 25.420950 active hours, with 19.743 minutes before the
unchanged 25.75h preparation guard and 4.579h below the 30h total cap. The user
was explicitly warned that reaching the guard will checkpoint the campaign;
this resume does not authorize extending the guard, shortening fitting or
consuming protected online/closing allocations. No extra support charge or
scientific change was introduced. Completed collection/features and the 1x/2x
fits remain sealed; only 4x may continue to selection and online initialization.
The next entry records the exact saved fit and completed unit paths.

## Current: Fix 10 Gracefully Paused During 4x Fitting (2026-12-04)

**Latest user instruction: halt for node borrowing. Do not resume until asked.**
The ordinary Fix10 stop command was issued. Main exited normally with status
`paused`; the lightweight reporter rendered the paused notebook and exited.
No forced termination or scientific change was needed. The root `STOP` marker
remains and must be explicitly cleared only after a new resume instruction.

Canonical root: `cache/numerical_experiment/picar/phase3/alignment-coverage-fix10-v2`.
Eight units are sealed: software, numerical, reuse, resource, collection, frozen
features, and the 1x/2x distillation fits. The full corpus is **4,112 usable
histories: 3,361 training / 751 common validation**. No new collection is needed.

| Saved fit | Unit | Training histories | Selected epoch | Selected validation KL |
| --- | --- | ---: | ---: | ---: |
| 1x, sealed | `distillation-52d5919c86f1` | 807 | 63 | .8740925 |
| 2x, sealed | `distillation-2d60f7e97590` | 1,615 | 98 | .3707036 |
| 4x, incomplete | `distillation-6052d36268d0` | 3,361 | pending | pending |

The active 4x recovery checkpoint is transaction
`4c3b2a809f7d411eb63f1f580b955b64`, saved epoch 35 / cursor 320, with
117,955 optimization exposures. Its manifest and state payload hashes verified.
Parameters, optimizer, scheduler, curves and best candidates are present in
the trusted recovery payload. Resume this same fit; do not restart it or treat
its current metrics as a sealed data-size result. The frozen scientific hashes,
budget wrapper and transformed-runner hashes also verified.

The ledger is **25.420950 active hours**, with cumulative support
1,570.874339 seconds already included. Borrowing is excluded. The approved total
ceiling remains 30h: about 4.579h total remains, but only **.329h (19.7 minutes)**
until the 25.75h preparation guard that protects the online/closing allocations.
At the next resume, inspect remaining preparation against that guard; do not
silently extend it, lower fitting requirements or consume the protected online
allocation. Neither the selected 4x initialization, initial learner/Fisher nor
online stream has been completed yet. Preserve the existing sealed fits and
eventual separate post-initialization artifacts.

After renewed user authorization, the normal resume command is:

```bash
~/.venv/bin/python -u -m numerical_experiment.picar_alignment_budget \
  --resume --clear-stop --offline
```

Do not re-add earlier support charges. Use the existing main log/session and
start `plan19-report-fix10` only after root progress becomes `running`, otherwise
the helper immediately exits on the saved paused status. Reader V5 is repaired
and tested (49 checks); its recorded producer/protocol remain under
`reporting/summary-reader-v1`. The inherited root error text about summary size
is historical, not a new failure. The paused message confirms the clean stop.

## Current: Reporting Repaired; Fix 10 Preparing Features (2026-12-04)

The collection completed and sealed: **3,084 new usable histories / 4,112 total**,
753 new episodes and 15,538 new raw physical intervals. Student fitting had not
begun. An automatic report refresh then stopped the campaign because its valid
33,016,575-byte collection summary exceeded the reader's 8 MiB limit. The
1,192,013 JSON values also exceeded the inherited 500,000-value limit. The
notebook itself was only about 6.22 MiB. Saved status became `failed` at
21.622953 charged hours; both workers exited. No data was lost.

The user authorized repair and resumption. Reporting-only V5 now has separate
completed-collection limits of 64 MiB / 2,000,000 JSON values. Ordinary summary,
progress, aggregate, depth/array, finite-value, schema and path guards remain.
49 focused reporting/budget/numerical tests passed. The actual notebook rebuilt
in 1.7s, with historical cells and all 15 sealed summary/manifest/marker files
unchanged. Verified the collection's completion seal and all frozen scientific
and budget-producer hashes. No scientific source/settings or completed artifact
changed; no collection-performance repair was introduced.

Evidence: `reporting/summary-reader-v1/{protocol.json,producer.py,support-charge.json}`
under the canonical V2 root. Timed repair adds **168.589210 seconds once**;
cumulative support passed to the wrapper is 1,570.822266 seconds, before its
normal bootstrap accounting. Do not re-add this charge on future resumes.
The 30h total / 25.75h preparation / 29.25h scientific guards remain unchanged.

`plan19-fix10` and `plan19-report-fix10` restarted with their existing append-only
logs. Recovery completed and the sealed collection was reused, with no new
collection. The campaign advanced to `features_raw-277aa7d09c10`: 16 / 4,112
histories at about 21.715 charged hours. New feature transaction
`3c5df3e455974e07b378463441c999ed` passed manifest/payload verification; all
frozen scientific hashes still match. Both tmux workers are live, with GPU
activity and refreshed notebook output. The saved root `error` text is carried
from the previous failed invocation; while status is running it is historical,
not evidence of a renewed failure. No new traceback occurred after restart.
The ordinary budget-wrapper command below remains correct for future resumes
(without a new support charge). Preserve the sealed collection and eventual
pre-online initialization snapshots; inspect processes before creating any
worker.

The user's busy `code` process was Pylance's Python language server (PID 12446,
about 119% CPU in the inspection), not the experiment. No VS Code process or
settings were changed. Pylance's own log additionally showed JavaScript heap
out-of-memory crashes/restarts and slow enumeration of 3,571 workspace source
files. Excluding generated cache data from analysis is a plausible mitigation;
the log does not isolate which files caused the heap exhaustion.

## Current: Fix 10 Resumed And Advancing (2026-12-04)

The user requested resumption after another node interruption. No experiment
or tmux worker survived. The latest collection transaction
`5222337ec26d4204a61f7898b94a9b8d` passed manifest and payload verification;
all frozen scientific hashes, the budget wrapper and its recorded runner also
matched. The saved ledger is **19.514906 active hours**, against the approved
**30-hour total**. Node borrowing is excluded; do not reset or re-add support.

The saved corpus contains **4,059 usable / 3,314 training histories**, including
the reused collection. Minimum targets remain 4,112 / 3,228, so 53 more usable
histories are required; the training minimum is already met. The new collection
has 14,417 raw physical intervals, 699 completed episodes and 21 rows in the
unfinished episode. Raw intervals are not usable-history counts. No student
fit or online learning stream has begun.

The existing budget-wrapper resume command below restarted `plan19-fix10` and
the lightweight `plan19-report-fix10` notebook refresher, with their original
append-only logs. Recovery completed: new transaction
`c05401d81ff04514985654b015dc28c4` passed manifest/payload verification and
contains 4,060 usable / 3,315 training histories and 700 completed new episodes.
Collection advanced to 14,426 raw intervals at about 19.570 charged hours.
Both detached workers are live, the GPU is in use, and the notebook refreshes;
no error was reported. Inspect processes before restarting; do not duplicate
workers. No scientific setting, source, data target or numerical
method changed. The performance repair remains explicitly deferred debt.
Preparation stops at 25.75 charged hours to protect online and closing work.
Preserve the separate sealed post-initialization artifacts before online tuning.

## Current: Fix 10 Resuming With Approved 30-Hour Total (2026-12-03)

**Latest restart:** the user requested resumption after the node had stopped.
No tmux/GPU worker survived. The collection manifest/payload and all frozen
scientific hashes verified, as did the recorded budget wrapper and transformed
runner. Saved transaction `7ae9bb5444284fd6b41496e44d1a2f95` contains 11,091 raw
intervals, 544 completed new episodes and two rows in the unfinished episode.
The combined corpus is 3,892 usable / 3,175 training histories; targets remain
4,112 / 3,228. The ledger is 14.132647 active hours, before normal recovery
watermark/bootstrap accounting. No student fit or online stream has begun.
The ordinary budget-wrapper command below has restarted `plan19-fix10`, with
the same append-only log; `plan19-report-fix10` is also restored. No extra
implementation charge, new configuration or performance repair was introduced.
Initial journal replay is CPU/disk work and can precede a fresh GPU heartbeat.
Restart completed: collection advanced beyond n=11,104 at about14.183 charged
hours and produced verified transaction `50e06a02c8c44eb3a735977207c3f4b4`.
Both tmux workers are live; no error was reported. The notebook refresh is active.

**Latest user instruction: resume Fix 10.** The user explicitly approved **up to
30 total active hours**, including the 10.36 hours already spent. Performance
optimization remains deferred engineering debt. Verified the latest collection
checkpoint and every frozen scientific source hash before restart. Main tmux
`plan19-fix10` now uses the separately versioned operational budget wrapper;
inspect actual progress and processes before starting any worker.

The canonical V2 root, original resolved configuration hashes, units, scientific
sources and settings are unchanged. A narrowly checked AST transformation changes
only the two stop comparisons and the live budget display. Preparation guard
25.75h, scientific stop 29.25h, closing reserve .75h; 3.5h online allocation remains
protected. Original producer, transformed runner and authorization protocol are
published under `reporting/budget-extension-v1`. Seven focused wrapper tests
passed, including original-identity preservation and rejected scope/source
changes. Do not edit the frozen campaign to change the budget.

**Use this resume command from now on**, not the older 18-hour entry point:

```bash
~/.venv/bin/python -u -m numerical_experiment.picar_alignment_budget \
  --resume --clear-stop --offline
```

The first invocation includes cumulative support 1,402.053515 seconds plus its
own bounded bootstrap work; do not re-add that work on later resumes. Node
borrowing remains excluded. Use the ordinary
`python -m numerical_experiment.picar_alignment_coverage stop` for graceful
stopping. Keep the same append-only main log and reporting session/helper.
The V4 reporter reads the authorization receipt, displays the approved 30h cap
and identifies earlier 18h warnings as superseded historical forecast context.
No data targets, extra arms, performance repairs or new model choices were added.

Restart verification advanced collection beyond the interrupted episode to
n=8,620 at about 10.461 charged hours, without error. New transaction
`210b2e5dfa2b44259277e9266f5bb945` passed manifest/payload verification; frozen
scientific hashes still match. Cumulative support after wrapper bootstrap is
1,402.117150 seconds. Both detached sessions are live, the notebook shows the
30h authorization, and the combined budget/reporting/retention checks passed
36/36. These are running operational checks, not student-learning results.

### Earlier Review And Snapshot Requirements

**Latest decision:** document checkpoint performance as deferred engineering
debt; do not implement the proposed performance repair now. The user prioritizes
reusable initialized models. Plan 19 section 21 records the existing durable
pre-online snapshot: accepted `selection-*` representation plus the complete
`initial_archive-*` learner/EWC state, with source/configuration dependencies.
These are sealed before online tuning and are not touched by the online unit's
rolling recovery checkpoints. The final handoff must name their exact paths and
receipts. Also retain every nested fit's best-KL/best-steering states. Ordinary
intermediate model states are not all retained: each incomplete unit keeps two
rolling recovery payloads. The initialization does not exist yet because
collection has not finished. No new ceiling or compute restart was authorized.
The expanded CPU handoff/retention tests passed (2/2), including restoration
after a separate online unit rotated its recovery checkpoints.

**Latest user instruction: review the remaining forecast, not resume.** The node
was borrowed without a graceful stop. No experiment/tmux worker remains; root
progress still says `running` because it is the last saved heartbeat. Do not
misinterpret that status or charge the intervening downtime. The latest trusted
collection checkpoint's manifest/payload hashes verified: transaction
`a3219ff7d6054e878c09220ac9b736c4`, 8,606 raw intervals, 427 completed episodes,
13 rows in the unfinished episode, 2,710 new usable histories. Including reuse:
**3,738 usable / 3,046 training histories**, with 374 / 182 still required.
No new student fit, feature-preparation unit or online learning stream exists.
Four readiness units are sealed. The last ledger is 37,280.463443 seconds
(10.355684 hours); allow the existing conservative recovery watermark on resume.

Read-only review found an operational bottleneck, not merely a larger dataset.
Usable-history throughput fell from about 622/hour at charged hours1--2 to
64/hour at 9--10 and 57/hour over the last .35h. The collection has 18,481
checkpoint commits; current recovery state is 38.5MB and took 1.57s median to
serialize on two CPU threads, without disk I/O. Removing only `initial_records`
in a disposable serialization probe reduced that to .349s. Existing artifacts
were not changed. Journal manifests account for 479GB cumulative recovery
payloads, not 479GB retained storage (collection occupies about 5.2GB).
Chronological five-episode probes showed completed inference growing from
.658s to1.289s and frequent deadline expiration; bookkeeping contention is a
strong hypothesis, not an isolated causal result.

Continuing unchanged: **11--18 additional active hours, roughly21--29 total**,
conditional on throughput not worsening. The existing 13.75h preparation guard
would stop the campaign before completion. Do not silently extend either that
guard or the 18h ceiling. Recommended next discussion: a separately versioned
compact/checkpoint collection-performance repair, then a bounded real-time
resource check. Its conditional target is 8--13 more hours including repair,
roughly 18--24 total, assuming 200--400 usable histories/hour. That rate is NOT
yet demonstrated. A 24h total ceiling is proposed for discussion, not authorized.

Full evidence/ranges are in Plan 19 section 20 and the ignored sidecar
`reporting/forecast-review-v1.json`. The reporting-only V3 reader exposes the
review in the notebook instead of presenting the stale 8--14h pilot as current.
Its 26 focused tests pass. No scientific code/settings, canonical progress,
completed artifacts or compute limits changed. No GPU work was run for review.

### Previous Resumption And Pause Notes

The following entries are historical. The stopped/review-only status above
takes precedence over their earlier authorization to execute.

**Latest user instruction: resume.** The saved checkpoint and all frozen
scientific source hashes verified. Main tmux `plan19-fix10` restarted the same
V2 campaign with `--resume --clear-stop --offline --stage all`, reusing all four
sealed readiness units. Frozen Qwen loaded successfully. The reporting session
`plan19-report-fix10` is running and refreshing the notebook. No scientific
settings, data targets or code changed. Inspect live progress/processes before
starting any worker; do not duplicate the running campaign.

The 23,033.168245-second ledger at the preceding pause is carried forward;
node-borrowing time is excluded. The counts/checkpoint below are the verified
restart point, not a claim that collection is complete. The remaining command
covers collection, feature preparation, nested fitting, initialization and the
one approved online trajectory, subject to the unchanged 18-hour ceiling.

**Preceding user-requested pause (historical):** The campaign saved its collection
checkpoint and exited normally. The GPU worker has exited and the lightweight
reporter wrote the paused notebook view. No experiment GPU process remained at
that pause; the latest resume instruction above supersedes the stopped state.

Latest verified checkpoint: `units/collection-429ee72b517c`, transaction
`d5a59de864f64860a9fc412e39a37c95`. Its recovery manifest and checkpoint payload
hashes matched. Collection has 5,670 new raw physical intervals, 289 completed
new episodes, and 20 rows in the unfinished episode. There are 2,342 new usable
teacher histories: 1,930 training / 412 validation. With the reused collection,
the corpus has **3,370 usable histories / 2,737 training histories**, toward
minimum targets 4,112 / 3,228. No Fix 10 student fit or online learning stream
has started; four readiness units remain sealed. Raw intervals include fallback
commands and are not interchangeable with usable teacher histories.

The cumulative ledger is 23,033.168245 active seconds (6.398102 hours), including
V1 and support work. Preserve this ledger; do not count node borrowing or add
previous support charges again. Resume the same V2 root and unfinished episode:

```bash
~/.venv/bin/python -u -m numerical_experiment.picar_alignment_coverage \
  --resume --clear-stop --offline --stage all
```

The ignored resolved configuration retains the explicit model override. Before
launching, inspect progress and processes to avoid duplicate workers. Detached
main/report session names and append-only logs are documented below. Collection
is incomplete; 742 more usable histories are needed for the total-count target,
and the training-count minimum must also be met. Reassess the remaining forecast
after collection: the latest fallback-heavy collection was slower than the
opening estimate. Do not silently lower data targets or the protected online
allocation to compensate. The 18-hour total ceiling remains unchanged.

**Prior resumption (historical):** The main worker restarted in detached tmux
`plan19-fix10` after verifying the saved collection checkpoint and every frozen
scientific source hash. Its four sealed readiness units were reused, and it
continued the V2 root below. Earlier node-borrowing time is excluded from
the ledger. The previous pause audit below remains a historical restart point,
not the current paused status. Inspect root progress and host sessions before
starting any worker; never duplicate this job.

Restart verification advanced to 1,837 new raw intervals, 109 complete new
episodes, 1,233 new usable histories and 22 rows awaiting labeling in the
current episode. The combined corpus was 2,261 usable / 1,835 training histories
at that check. The checkpoint manifest and payload hashes matched again, and
the campaign heartbeat was about 2.05 cumulative active hours with no error.
These were a running snapshot, not final collection denominators. Both tmux
sessions were live then; the main command covers the remaining full pipeline.

The reporting-only reader is now V2. It restores provisional epoch curves from
the matching active child's scalar preview without mixing stale unit previews
or treating them as sealed results. All 25 focused reporting tests pass; frozen
scientific source hashes still match. The live refresher automatically reloads
the reader. No model, optimizer, sampling or numerical settings changed.

**Prior user-requested pause:** collection checkpoint saved and verified; both the
main experiment and reporting tmux sessions have exited. No experiment GPU
process remained at that pause. The new resume instruction above supersedes it.

The V2 ledger is 7,213.809572 active seconds (2.003836 hours), including the
preserved V1 attempt and support charges. Node borrowing must not be charged.
Collection saved 1,797 new raw physical intervals, 108 completed new episodes
and three rows in the unfinished episode. There are 1,226 new usable teacher
histories (1,021 training / 205 validation). Including the reused collection,
the corpus currently has 2,254 usable histories and 1,828 training histories;
the targets remain at least 4,112 and 3,228 respectively. Raw intervals are not
interchangeable with usable teacher targets. No Fix 10 student fit or online
learning stream has begun; four readiness units are already sealed.

The active unit is `units/collection-429ee72b517c`; its verified `CURRENT.json`
points to transaction `e93458b9154f4607bef3388f15b847fc`. Recovery-manifest and
checkpoint hashes matched. Resume the same root, episode and random streams,
not a new collection. After authorization, from the repository root:

```bash
~/.venv/bin/python -u -m numerical_experiment.picar_alignment_coverage \
  --resume --clear-stop --offline --stage all
```

The current default is the V2 root below; its ignored resolved configuration
retains the model override. Keep the existing cumulative support charge rather
than adding earlier work again. For detached execution, launch this command in
tmux and append to the existing main log. The reporting helper can be restarted
separately as documented below. Always inspect progress/processes first to avoid
duplicate workers. The notebook has been refreshed to show the paused state.

The user authorized all of Phase 3 Fix 10, with its proposed 18-hour incremental
active-time ceiling. Package: `numerical_experiment.picar_alignment_coverage`.
Root: `cache/numerical_experiment/picar/phase3/alignment-coverage-fix10-v2`.
The latest scientific specification is the final Fix 10 section of `plan19.md`.
Do not resume Fix 9: it failed during G2 rank-64 SVD compression at n=526;
only G1 sealed, and the parent never completed. Its 1,028 stationary teacher
histories remain reusable; its parameters/Fisher are not reused.

Fix 10 uses S128 only, direct ordered vision tokens, the teacher's canonical
navigation prompt for contextual prefill features, 1x/2x/4x nested data fits,
at least 4,112 usable initial histories and 3,228 training histories, then one
new 1,024-interval online G stream. Keep the game, reward, per-action guidance
taper, rank64 EWC and head-only FD+TD recipe fixed. The numerical archive repair
is scoped to the new learner; older scientific sources stay intact.

Commands: `~/.venv/bin/python -m numerical_experiment.picar_alignment_coverage`
with `run` (default), `status`, `report` or `stop`. Resume with
`--resume --clear-stop --offline --stage all`; resolved model path comes from
the existing ignored config. First profile uses `--stage resource` before
large collection. Check actual process/progress before starting another worker.
The `history.ipynb` snapshot preserves earlier notebook sections, and the new
artifact-only reporter appends Fix 10 chronologically.

V1 stopped in its resource pilot before collection when a strict float64 check
mistook float32 input storage roundoff for material negative residual mass.
V2 audits/corrects that precision boundary while preserving the diagonal;
all V1 time is carried with `--prior-attempt`. Original Fix9 failed retirement
was separately reproduced: its float32 SVD fails under two CPU threads and
succeeds with one; float64 QR/core-SVD works on the same finite inputs. A new
numerical unit checks the final repair against that saved retirement.

V2 resource/software/reuse/numerical units are sealed (.351 charged hours at
profile exit). New/inherited focused checks: 86 passed. Device profile: 88
visual tokens, .252s single-image features, .0795s batch64/four-frame cached
fitting, .0342s populated FD+TD update, 7.31GB device use. Offline fitted
parameters399367; online LTM4193/STM455. Remaining forecast8--14h.
Main run resumes in detached tmux `plan19-fix10`, logging to
`cache/numerical_experiment/picar/phase3/alignment-coverage-fix10-v2-main.log`.
Check session/process and root progress before resuming; do not duplicate work.

Live collection stop/resume tested at n49 (2 completed episodes, 17 rows awaiting
labels), .428 charged hours; resumed and advanced beyond n63 with no reset.
Main log remains append-only. Focused acceptance now87passed, including a tiny
feature -> actor-preserving critic -> equal-weight Fisher handoff. Current
scientific source hashes are frozen; reporting-only edits remain permitted.

A reporting-only refresh helper runs in separate tmux session
`plan19-report-fix10`, logging to `alignment-coverage-fix10-v2-report.log`.
It reloads the lightweight reporter every 30 seconds and exits when the campaign
stops. The notebook now links bounded `.video.json` receipts from incomplete
units, explicitly provisional, without using them as sealed outcome statistics.
Restart it after a pause with
`~/.venv/bin/python -m numerical_experiment.picar_alignment_live_report`;
`--once` forces a fresh rendering. It takes an advisory lock to prevent duplicate
report workers. Main scientific sources/settings and archived units are unchanged.
Reporting regression tests now22passed; combined focused coverage88tests.

## Current: Fix 9 Authorized; Implementation In Progress (2026-12-01)

**Latest restart:** both matched fits and all four development panels sealed.
Selection chose S128, best-KL checkpoint epoch 77, mean development task return
-19.3262. None of the four candidates won a development episode; retain that
limitation and proceed with the best valid initialization as prescribed.
The reporter then rejected selection's integer `episodes=8` as if it were an
episode list. This was a reporting-only schema defect, not lost numerical work.
The reader now dispatches that field by operation and validates its positive
count. Focused reporting/alignment/closeout tests pass 24/24.
The same V3 root is resumed in tmux `plan19-fix9`, logging to
`spatial-student-fix9-v3-report-resume.log` in the phase3 cache. Cumulative
support is now 1,590 seconds (300 seconds for this correction/diagnostic work).
All 137 frozen numerical sources still match; do not start a duplicate worker.
The signed steering diagnostic is complete under
`reporting/alignment/8a12fe372d0f`: 24 direction/split/checkpoint summaries,
no new acquisitions or training. The latest report consumes these small JSON
summaries; its archived producer is checked during closeout.

**Latest milestone:** stationary collection sealed at 1,260 raw intervals,
1,028 usable teacher histories and 81 complete episodes (32 successes).
Teacher target counts: left 193, right 187, straight 543, reverse 39 and
look-forward 66. The 232 fallback intervals are retained in the physical-clock
count but do not create teacher targets. Median camera-to-command latency was
.917 seconds, p95 1.028 seconds. The V3 campaign has entered frozen spatial
feature caching at approximately 1.63 cumulative active hours. No matched
student fit or online stream has completed yet. Inspect live progress before
reusing the session ID below.

**VS Code reload recovery:** reloading the editor interrupted the harness and
terminated its unified-exec worker during semantic feature caching (last visible
progress: 520/1,028). No experiment process survived; the remaining Python
process was the notebook kernel. All 137 frozen numerical source hashes matched.
The ordinary resume command now runs detached in tmux session `plan19-fix9`,
logging to `spatial-student-fix9-v3-window-resume.log` in the phase3 cache.
The cumulative support argument remains 1,290 seconds; do not re-add earlier
runtime. Inspect tmux/progress/GPU state before launching a duplicate. This is
an operational persistence change, not a new scientific version or dataset.

**Matched fitting:** semantic features sealed with 807 training / 221 validation
histories, using the episode-level split. S64 sealed after 153 epochs (208.5 s),
best validation-KL epoch 113 (KL .8926) and best steering epoch 134 (balanced
RMSE .3186 rad). Its navigation development is underway; S128 is still pending.
The separately versioned `numerical_experiment.picar_spatial_alignment_audit`
entry point is ready to recover the planned signed steering error by direction
from cached features and both sealed fits, without any new observations or
training. Run it once both fits seal with `--root <canonical-root>`. Its output
goes under `reporting/alignment`, outside the worker's scientific unit namespace,
so the already imported report code can safely ignore the new supplement.
The latest reporting producer consumes that bounded JSON summary; final report
CLI refresh is required to show it. Focused reporting/audit tests passed 23/23.

The user authorized executing **Phase 3 Fix 9**, with the drafted 14-hour active
ceiling. Fix 8 is complete and must not be resumed. New package:
`numerical_experiment.picar_spatial_student`; proposed root:
`cache/numerical_experiment/picar/phase3/spatial-student-fix9-v1`.
**Current full execution: V3**, detached tmux session `plan19-fix9`, logging to
`spatial-student-fix9-v3-report-resume.log` under the phase3 cache. Canonical root is
now `cache/numerical_experiment/picar/phase3/spatial-student-fix9-v3`.
V1 exited before collecting data: its spatial wrapper failed the frozen
teacher's explicit Qwen-encoder type check. Teacher calls now use the original
encoder through an explicit delegate; learner calls retain spatial features.
V1's two completed units and error are preserved. V2 carries its 1,100.974-second
active ledger once, plus a 120-second support increment (1,140 cumulative).
V2's resource/teacher diagnostics completed at 1,433.641 total active seconds.
Its resource test exposed a cached processor cap: nominal 448x336 and 320x240
both produced 88 image tokens. V3 explicitly passes the selected pixel limit
at each learner processor call and records effective dimensions. It carries
the entire V2 ledger and another 120-second support increment (1,260 cumulative).
No initialization dataset or learning stream was collected in V1/V2. The
resource panel now also measures cached offline fitting at both hidden sizes.
The `--stage resource` invocation exited successfully at 1,703.488 cumulative
active seconds. Full `--resume --stage all --offline` launched around 07:00 PST.
It reuses completed units and continues fresh stationary collection.
Selected resolution is 320x240, effective 308x224 / 88 image tokens, versus
the prior 24 tokens; true 448x336 produces 192 tokens. Feature timing is .144 s
at selected resolution. Cached 64-history fitting costs .0093/.0115 s for
64/128 units; FD+TD updates cost .0321/.0339 s. Device use is about 7.1 GB.
Teacher live command latency median .908 s and p95 about .924 s. The two
diagnostic episodes did not win; one contained five right-steer decisions.
Diagnostics are not part of initialization or fresh evaluation evidence.

A deliberate live recovery check cleanly stopped collection at n=484,
427 usable histories, 31 completed episodes plus six rows in the current
episode. The worker exited normally and resumed the same episode, advancing
to n=494. This also loaded reporting-only improvements. The cumulative
support charge is now 1,290 seconds; prior runtime remains in the ledger.
Five readiness units were already sealed and were reused. Intermediate runtime
checkpoints contain trusted-local protocol dataclasses; read them through
RunStore's trusted loader, not the weights-only sealed-unit reader. Completed
collection/learning units clear the live session before sealing.

The separate `numerical_experiment.picar_spatial_closeout` entry point performs
the final source/archive/frame/media/history verification once the scientific
campaign is complete. It has not been run against an incomplete campaign.
After completion, explicitly refresh with the report CLI before auditing, so
the latest reporting-only producer is captured. Its tests currently pass.
Do not launch another GPU process concurrently. Inspect progress and live
processes rather than trusting this session identifier after a restart.
Initial implementation/support was 1,020 seconds; do not re-add it on resume.

Use `~/.venv/bin/python`. Host CUDA works; the restricted subprocess environment
cannot initialize CUDA. Primary disk has about 474 GB free at opening. An
explicit model-path override can reuse the previously downloaded Qwen; do not
make that path a source-code dependency. The new campaign keeps a frozen
quantized backbone, new spatial summaries and matched 64/128 student fits.
All demonstrations are newly collected under revised stationary initial A;
old narrow-layout histories and the old Fisher are excluded.

Parent owns model, resource profile, data, numerical fitting, trajectory and
campaign integration. The geometry sidecar completed its changes and tests;
reporting-only work can finish without changing frozen numerical source identities.
Initial implementation began around 06:31 PST;
charge that support interval once through the cumulative `--support-seconds`
argument. Do not charge node-borrowing pauses or re-add prior runtime as support.

Entry point supports `run|status|report|stop`, `--root`, `--resume`, `--clear-stop`,
`--model-path`, `--offline` and `--stage software|geometry|resource|initialization|all`.
Commands are acceptance-tested; inspect source and progress before reuse.
Preparation is limited to six hours; seven learning hours and one closeout hour
are protected. The early resource report must appear before full collection.

## Current: Fix 8 Complete; GPU Free (2026-11-30)

**Fix 8 is complete: 16/16 scientific units sealed, both full G streams and
every planned endpoint test finished.** Final-case host worker 70862 exited
successfully; no experiment worker remains. The canonical root remains
`cache/numerical_experiment/picar/phase3/coaching-fix8-v5`. Latest log:
`coaching-fix8-v5-final-case.log`. Normal completed readback is safe and does
not train, load Qwen or mutate the completion receipt. Do not start a new
experiment, calibration, U condition or category B without a new instruction.

The user explicitly clarified the earlier keep-reserve selection as a client
eccentricity and authorized completion. The separately archived final-case
wrapper moved only the operational guard to 7.9 hours, keeping the original
eight-hour ceiling and all 126 numerical source hashes unchanged. Previous
closing protocols and the earlier partial audit remain preserved. The final
campaign ledger is 28,316.212732 seconds (7.86561 hours), with about 102 seconds
of post-campaign closing work at verification; waiting/borrowing is excluded.

Final results:

| Stream | New intervals | Training episodes | Initial A | Moderate A |
| --- | ---: | ---: | ---: | ---: |
| G1 | 1,031 | 73 | 1/8 | 2/8 |
| G2 | 1,032 | 77 | 1/8 | 2/8 |

Each shares the same accepted initialization. On the repeated common four,
success stayed 1/4 in both environments and both streams. G2's initial-A
2/4 intermediate result did not persist. Moderate-A common-four mean-return
changes were +.48975 and -.08100: no consistent persistent unassisted navigation
gain was demonstrated. There is no matched fresh U comparison or S estimate.

The notebook is refreshed with a concise endpoint table, this qualification,
the separately recorded final-case allocation, all three cue-timing summaries,
and all selected recording groups (zero selected clips missing). One additional
saved-episode video was rendered without new inference or trials. Earlier
notebook history is unchanged.

**Final immutable verification:**
`reporting/closeout/51e953a874ac508f` under the V5 root. It contains the final
report producer, reporting/final-case tests, complete audit and runtime record.
Checks passed for 24 sealed payloads, 361 media/source artifacts, 126 frozen
numerical producers and their archived copies, all 72 historical notebook
cells and the unchanged theory notebook. Both operational allocation producers
were verified. The full targeted regression suite passed **209 tests** in
28.07 seconds. `git diff --check` passed. No commit was requested.

## Previous: Fix 8 Budget Pause; One Final Test Episode Remained

Both G streams finished acquisition and fitting: G1 n=1,031 / 73 training
episodes, G2 n=1,032 / 77 training episodes. G1 is sealed; G2 has 15/16 final
test episodes saved, missing only the last moderate-A endpoint episode. The
closing-reserve worker 59218 exited at 27,938.384639 charged seconds (7.76066 h;
the current simulator checkpoint transaction accounts for the small overshoot).
All experiment GPU workers have exited. There is no live job to monitor.

**Latest user decision (2026-11-30): finish the last case and close out.** The
user explained that the preceding keep-reserve selection was a VS Code client
eccentricity and explicitly renewed permission to complete. The separate
`numerical_experiment.picar_timely_final_case` entry point accepts only the
saved 15/16 final-test state on first activation, or its own interrupted resume.
It records its producer/protocol under `reporting/final_case_finish`, preserves
the original closing protocol and all 126 frozen numerical sources, and moves
only the scientific stop guard to 7.9 hours. The absolute ceiling remains eight
hours, leaving six minutes for the already prepared closing checks. Seven
focused tests passed. No new learning, initialization or calibration is needed.
Use `--root <V5-root> --resume --offline` with this new entry point; add
`--clear-stop` only when resuming an explicitly lifted user pause. Inspect live
processes first. The previous ordinary and finish commands retain their older
guards and are not the current continuation path.

Current root: `cache/numerical_experiment/picar/phase3/coaching-fix8-v5`.
Last log: `coaching-fix8-v5-finish.log`. The refreshed notebook explicitly says
the second endpoint is provisional, with 15/16 test episodes saved; it is not
pooled with sealed results. Reporting tests now pass 41/41; the earlier full
acceptance rerun passed 199/199 before the one new partial-status regression.
`git diff --check` was clean before that final reporting-only addition.

Immutable partial recovery proof and the current report producer are in
`reporting/closeout/3b5974e2c3348612`: 20 sealed payloads checked (14 scientific
units plus six supplementary media units), both pending checkpoint states
hashed, all 126 numerical producers and archived copies unchanged, theory and
historical notebook cells unchanged. This is a **partial recoverability audit**,
not a false campaign-completion certificate. Missing selected media currently
count zero for sealed units. Once G2 seals, recheck its selected media, generate
its cue-timing sidecar, regenerate the report, and run the complete verifier.

Latest descriptive results: G1 full endpoints initial A 1/8, moderate A 2/8;
common-four success counts stayed 1/4 in both environments. G2 full initial A
also 1/8; common-four initial A returned from an intermediate 2/4 to endpoint
1/4. G2 common-four moderate A stayed 1/4, with endpoint return 3.832566 versus
3.913566 at initialization. Its 7/8-case moderate endpoint is provisional
(2 successes so far); do not report it as a complete eight-case result. There
is no demonstrated persistent unassisted-navigation gain from this repair.

## Current: Fix 8 Implementation; Eight-Hour Incremental Cap (2026-11-29)

**2026-11-30 reboot recovery:** the user borrowed/rebooted the node without
notice. No Python worker survived; CUDA is available. The normal V5
`--resume --clear-stop --offline` command was relaunched in host session 75009,
logging to `coaching-fix8-v5-resume.log`. The saved second stream was at n=632,
14/16 units sealed, one complete stream, 6.438 active hours; all 126 numerical
source hashes match. The node-borrowing interval is excluded. The closing-reserve
wrapper was not activated at resume. Focused acceptance rerun: 199 passed in
27.59 seconds. Inspect current progress/processes before trusting this session ID.

**Closing-reserve path is now active:** the resumed worker exited cleanly at
7.500024 active hours during final evaluation, with G2 acquisition/fitting done
at n=1,032 / 77 training episodes. Its endpoint initial-A panel had two saved
cases; 14/16 units remained sealed. Host session 59218 now runs
`numerical_experiment.picar_timely_finish --root <V5-root> --resume --offline`,
logging to `coaching-fix8-v5-finish.log`. Scientific hard stop is 7.75 hours,
absolute cap still eight. After a further reboot/user pause, resume through
that wrapper (with `--clear-stop` when explicitly resuming a user pause), not
the ordinary 7.5-hour command. Its protocol and producer are archived under
`reporting/closing_reserve`. Do not launch a duplicate; inspect processes first.

The user authorized executing Phase 3 Fix 8. Implementation began at Unix UTC
1796006365 (2026-11-29); charge active support time from that point once, then
the campaign's monotonic ledger. Preparation is capped at 2.75 hours, 4.75 hours
are protected for two full G-only 1,024-interval streams, and .5 hours are
reserved for closeout. No new U campaign or category B. The GPU and venv CUDA
work with host execution; sandbox PyTorch CUDA initialization is restricted.

New entry point: `numerical_experiment.picar_timely_coaching`. Implementation
is complete; the repaired V5 campaign is underway. The current output is
`cache/numerical_experiment/picar/phase3/coaching-fix8-v5`, with staged
`--stage software|coach|initialization|all`, `--resume`, `--clear-stop`, and
`status`, `report`, `stop` commands. Do not start a duplicate worker: inspect
that root's progress and live processes first. Earlier Fix 7/6 entries below
remain historical.

Per-action Bernoulli gates retain Fix 6's acquisition taper: .5 through n=128,
smoothly zero by n=768; no new guidance in the final quarter. Initialization
is stationary initial A with .5 per action. Cues bind to actual delayed command
receipts and expire for subsequent decision context; media captions identify
the executed action's cue. Geometry remains external text coaching, task
reward and the calibrated rank-64 FD+TD learner remain fixed.

Two bounded Sol sidecars own `picar_timely_coaching/coach.py` + coach tests,
and `report.py` + report tests. Parent owns guidance, trajectory, development,
campaign, recovery/integration tests and GPU execution. Legacy coaching
trajectory has only a default-preserving `make_coach` hook; legacy video has
an opt-in per-action subtitle branch and extra saved row fields. Prior runs
and their archived producers remain immutable. Current targeted tests pass;
finish coach integration and campaign acceptance before scientific collection.

Fix 7's exact pre-online incumbent and original 580 histories are reused by
verified receipts; new initialization adds 512 captures. Do not start from
the withheld Fix 7 G fit. Rebuild the joint initial Fisher with equal unique
training-history weights, no initial pi decay, and no validation evidence.
The notebook needs a prominent Inspect Guidance gallery including actual
collection/student training clips and provisional progress during long units.

V1 sealed software/restoration/geometry, then stopped after ten diagnostic
captures on an identical-tick float32/double receipt mismatch. V2 fixes that
metadata comparison while retaining strict distinct-tick causality checks.
Its `--prior-attempt` points to V1 and carries the entire active charge once;
`--support-seconds` is cumulative support only. The V1 launch log and artifacts
stay preserved. GPU check logging uses the `-m` entry point because stdin
launches cannot spawn PyBullet workers. The two bounded agents are complete
and closed. Latest tests: 143 initial acceptance, 131 report regressions,
and seven focused guidance/completed-readback tests after the timing repair.

V2 was cleanly checkpointed before scientific collection to add a pending-job
gate guard. V3's TimelySession records actual receipts even during quiescence
but only creates advice for a genuinely new inference job. Its prior-attempt
points to V2 and inherits the V1+V2 charge once. A default-preserving session
factory joins the coach factory in the legacy trajectory. No current model
or data are to be resumed under a mismatched source hash.

V3's first real Qwen episode succeeded (22 captures, task return69.18), but
recording finalization found mismatched pre/post difficulty fields in the same
media identity. V4 sets them before early corrective-gallery rendering; a
regression exercises actual source publication twice and verifies equivalence.
Use V3 as V4's prior attempt and carry its entire cumulative charge once.
The preserved V3 recording lives in its unfinished teacher_diagnostic unit;
do not overwrite its source JSON. No scientific initialization dataset or
online learning has been run yet. V4 coaching checks are complete: five units
sealed, about .561 cumulative active hours. The two Qwen diagnostic episodes
both missed the twenty-second deadline, with meaningful executed turns; the
first returned about +2.61, the second -17.80. The earlier V3 success remains
qualified evidence of near-deadline variability, not a successful new cohort.
Geometry-only checks still show six of six successes at .5 and full advice.

V4 stopped during collection at 328 captures / 21 completed episodes because
Qwen invented `reverse-forward`. A replay of the saved history confirmed it;
a format reminder still produced `reverse-straight`. V5's SchemaTeacher keeps
valid generation unchanged, retries malformed output once with a schema
reminder, then uses Qwen's own scores over the eight named actions if necessary.
This never fabricates a stop or executes privileged coach controls. Raw failed
texts, constrained scores and recovery latency are recorded. A real GPU replay
and four focused tests validate this path. V4's unfinished data and a rendered
report snapshot remain preserved; V5 restarts collection with the same named
seed rather than silently mixing producer versions. V4 is the pinned prior
attempt, so all previous work still counts toward the eight-hour ceiling.

**Continue the already authorized full Fix 8.** Direct host-CUDA session 44570
was launched through the module entry point (inspect live session/log rather
than trusting a stale ID). Log: `coaching-fix8-v5-main.log` in the phase3
directory. The process is to collect 512 stationary G captures, warm-start
from I, initialize the equal-weight joint Fisher and run BOTH full streams.
No user review is required between these stages. Inspect actual logs/progress
before resuming; never start a duplicate. If paused, the normal module command
with `--resume --clear-stop --offline` restores model/prior-attempt identities.
Do not charge node-borrowing downtime. The wall-time-to-support formula used
in this uninterrupted implementation turn must not include a future user pause.

V5 has now sealed 13/16 units and admitted online learning at about 2.62
cumulative active hours, below the 2.75-hour preparation cap. Collection:
517 captures, 420 usable new histories, 36 episodes, 13 successes; teacher
actions include 87 left, 90 right and 208 forward. The 1,000-history union
has 843 training / 157 validation histories (515+328 training). Distillation
selected epoch 118, with new validation KL 3.926 -> .947, original KL .00198,
left/right agreement .12/.632. Development retained 1/4 successes in each
environment, versus historical I's 2/4 initial and 1/4 moderate: a recorded
trade-off, not a proven initialization improvement. Critic fitting preserved
the actor; equal-weight rank-64 Fisher used all 843 training histories, no
initial pi, with compressed-diagonal relative error 4.45e-7. Trajectory 0 is
running; trajectory 1 follows automatically. The live forecast for both full
paths is 4.45--4.75 hours. Do not stop at launch or restart the collection.

Reporting-only source changed after the software archive: bounded historical
context, live gallery/provisional fit curves, correct progress labels, explicit
JSON cue-timing reduction and a complete-run integrity verifier. The numerical
producer is unchanged. At closeout run `write_guidance_timing`, rebuild the
notebook with the current report module, then `verify_completed_artifacts`;
archive/pin the final report producer separately. The completed collection's
timing sidecar is already present (204 accepted coached decisions, mean delay
.934 s). Preserve the old snapshot and all failed-version data. Latest focused
report tests: 29 passing; original V5 software acceptance: 184 passing.

Complete missing selected training videos with the new **CPU-only**
`numerical_experiment.picar_timely_media --root <Fix-8-root> --resume
--max-seconds 1200` entry point once scientific trajectory units are sealed.
The legacy outcome quota is shared across training/evaluation; original source
JSON and camera frames are intact. This producer adds separate immutable media
units under `reporting/media_runs`, never edits completed scientific units, and
does not rerun trials or rewards. The notebook loads their small descriptors
and labels saved-episode rendering explicitly. Include this cost in the same
eight-hour ledger; use spare CPU cautiously or the reserved closeout time.
Media/report focused tests pass (32); original numerical sources stay frozen.

**Latest:** trajectory 0 is sealed at 1,031 observations / 73 training episodes;
it cost 2.539 active hours. Endpoint initial A: 1/8, return -5.875; moderate A:
2/8, return 5.059. On the repeated common four, successes remained 1/4 in both
environments; return changes were only +.251 / +.490. Do not compare eight-case
endpoint fractions directly against the four-case initialization fractions or
call these small shifts a clear navigation gain. Trajectory 1 started
automatically around 5.16 cumulative hours from the same accepted state.
Watch the eight-hour ceiling / closing reserve: its measured remaining time
may be near the upper 2.2--2.4-hour forecast. No scientific setting has changed.

Six missing final-training clips (three successes, three failures) from the
first stream now have sealed derived media. CPU-only sessions 46522 and 92411
finished successfully; total render time about 40 seconds overlapped the GPU
run, so do not double-charge it. Re-run the media entry point after stream 1
seals to cover its selected outcomes as needed. Fresh report regeneration
loads these links; the long-lived campaign still has an earlier cached report
module, so externally refresh about every five minutes and after final exit.
At closeout inspect actual effect sizes/common-layout successes before final
wording; the generic positive-return branch must not oversell tiny changes.

The tested, **not yet activated** recovery-only finish path can reclaim up to
15 minutes of closing reserve if the ordinary 7.5-hour guard stops the final
stream/audit. The absolute ceiling remains eight hours. Most closeout code and
media work is already done; a 15-minute minimum reserve is sufficient for the
remaining CPU checks/report. After the original process exits `budget_paused`,
the host-GPU command is `python -u -m numerical_experiment.picar_timely_finish
--root <Fix-8-root> --resume --offline`. It verifies the same scope/config and
126 frozen source hashes, records/archives the operational wrapper, and changes
only the stop guard to 7.75 hours. Never start it alongside the current worker.
If it has been activated and the node later reboots, use that wrapper again;
add `--clear-stop` only on an explicitly resumed user pause. Tests cover
unchanged resolved identities, completed readback, initial activation refusal
on user pause/running jobs, strict cap and restart recovery (seven passing).

One future performance lead was identified but **not changed**: inherited
`CoachingTrajectory.trim` unpacks every retained image/history before checking
whether its time window needs trimming, and recomputes affected features even
though the representation is frozen. This may explain some post-capacity
slowdown. A timestamp-only fast path merits a separately tested equivalence
optimization later; retaining historical covariates also needs theoretical
discussion rather than a silent scientific change during this run.

## Current: Fix 7 Complete; GPU Free (2026-11-28)

**Phase 3 Fix 7 is complete: 32/32 units sealed.** Direct host-GPU session
3379 exited successfully, and `nvidia-smi` shows no compute process. Do not
resume training, start Phase 4, or run the historical workers below. Canonical
root: `cache/numerical_experiment/picar/phase3/incumbent-fix7-v6`; log:
`incumbent-fix7-v6-closeout.log` in phase3. Source summaries and U's handoff
references are in the completed orchestration summary.

| Fresh panel | I | U | G |
| --- | ---: | ---: | ---: |
| Initial A | 1/8 | 1/8 | 2/8 |
| Moderate A | 3/8 | 3/8 | 2/8 |

U selected epoch zero and preserved I's exact fresh success/failure sets. G
rescued one initial-A layout but lost one moderate-A success; it was withheld
from a ready export by the review frozen **before** fresh assessment. Its
partial imitation improvement did not establish useful immediate left/right
cue following. Motion/recording review suggests a leftward bias, not reliable
spatial navigation. One-decision probes do not test sustained instructions.
There is one fitted initialization per condition, no sample-savings inference
and no online-learning campaign in this repair.

**U only** has a completed critic/Fisher handoff, explicitly a baseline control.
Its actor was preserved; exactly 830 unique training histories (515 original
+315 new) entered the initial Fisher once, with no pi decay. Validation has
206 histories, disjoint by ID/episode. Raw Fisher-diagonal recomputation
matched exactly; compressed-diagonal relative error is 7.07e-7. Do not claim
critic/Fisher statistical optimality from those numerical checks.

The sealed active ledger is **3.885 h**, including all failed versions/support
probes once and excluding user pauses; post-run CPU checks/reporting add a few
minutes. All six version directories total about **4.14 GB**. Independent
audit verified **53 receipts/checkpoint payloads**, **30 fresh videos**, all
**68 historical notebook cells**, unchanged theory and the archived executed
producer. Audit: `incumbent-fix7-v6-integrity-check.json` in phase3.

The final report is `numerical_experiment/picar/plan19_results.ipynb`, with
progress near the top and the chronological Fix 7 conclusion at the bottom.
Selected-fit plots and a small paired win/loss table are prominent; earlier
fits, full receipts, critic health and the outcome gallery are collapsed.
Regenerate with the ordinary `...picar_initialization_repair report` command.

A **post-run metadata-only safety correction** changed `campaign.py` after
the executed producer was archived: completed `--resume` now verifies/returns
the sealed result without model/source replay or metadata writes, and reuse
indices are write-once/configuration-checked. Numerical sources/settings and
all completed artifacts are unchanged. The archived V6 campaign is the
executed producer; current campaign differs only in this CLI/artifact safety
path. Completed readback was tested successfully without CUDA. The closing
suite passed 171 targeted tests (Fix 7 plus existing coaching reporting), with
additional presentation-only tests rerun after final plot cleanup. Earlier
active-session entries below are historical.

Final metadata readback proof is `incumbent-fix7-v6-readback-check.json`; the
final rendered-notebook check is `incumbent-fix7-v6-final-report-check.json`,
both in phase3. The latter records the final presentation hash and 68-cell
history preservation. Later report regeneration may change presentation;
sealed scientific receipts/checkpoints remain authoritative and immutable.

## Current: Fix 7 V6 Locked Fresh Assessment / U-Only Handoff (2026-11-28)

Direct host-GPU session **3379** runs the final approved scope in
`cache/numerical_experiment/picar/phase3/incumbent-fix7-v6` (new CLI default),
log `incumbent-fix7-v6-closeout.log` in the phase3 parent directory. Do not
resume the V5/V4 workers below: all predecessors are sealed. The new run
reuses all development data/fits/checks and the V5 probe by pinned receipt;
no new fitting or teacher collection. Only the untouched **48 fresh unassisted
episodes** (I/U/G each eight initial A + eight moderate A), then U-only
accepted features/critics/Fisher if its fresh capability remains useful, and
the final audit remain. All 81 targeted tests passed before launch.

**Fresh panels are now complete** (28 sealed/adopted units, about 3.82 active
h): I and U each 1/8 initial A and 3/8 moderate A, with identical success sets.
G had 2/8 in each panel: one new initial-A win, one lost moderate-A win.
Paired G-minus-I mean task returns are +12.4703 and -12.1648 respectively.
G remains withheld by the frozen review. Current work is U's accepted feature
preparation, last observed 843/1,036 histories, then critics/Fisher/final audit.
Do not rerun the fresh panels or promote G based on its extra initial-A win.

Read-only motion review: G's eight net heading changes exceeding 0.5 degrees
were all leftward; none were comparably rightward. I/U remained within .3
degrees. The rescued case had initial target-bearing error +7.38 degrees and
G yaw change +12.33; the lost case had bearing error -4.41 and G yaw change
+11.51. This suggests a leftward bias, not established spatial reasoning.
Both G recordings are in its outcome gallery. Example extracted frames were
visually inspected at `/tmp/fix7-G-rescued-mid.png` and
`/tmp/fix7-G-lost-mid.png`; these temporary previews are not source evidence.
Original video/media JSON hashes and recordings remain in sealed fresh units.

Reporting-only refinements now keep the selected fit prominent, earlier fits
and full readiness receipts collapsed, add a small fresh paired-win/loss
table, clarify one-decision cue timing and different initial/moderate seed
panels, and include optional critic MSE diagnostics in audit details. The live
worker caches an older report module; run the report command after it exits
to load the final presentation. No scientific numerical module changed.

The larger-batch V5 G fit completed 120 passes and selected its last epoch:
validation KL .6114, original validation KL .00192, new left/right agreement
5/16 and 2/6. I/U/G all preserved initial-A development 2/4, but G lost the
moderate-A success (0/4 versus I/U 1/4). Its fixed-image left/right steering
differed by at most .013 degrees on three original validation histories.
Encoder/recurrent features changed, so the text channel is not absent; useful
directional instruction response remains unestablished. These are development
findings, not population estimates. No more optimizer extension was selected.

Sol froze a receipt-pinned **development-only handoff review before any fresh
episode**: only U may export as ready, explicitly as a preserved-baseline
control, not learned steering. G remains in the fresh diagnostic comparison;
no fortunate fresh result can promote it. This corrects the incomplete
automatic initial-A retention screen without claiming that it proves coached
readiness. The review is embedded in V6's immutable configuration; candidate
identities must match it. Do not change that review after fresh outcomes.
Review source: ignored `incumbent-fix7-v6-handoff-review.json` in phase3.

V5 is sealed at **3.03220 active h**, including the 19.20-second fixed-image
probe exactly once. V6 carries that ledger forward into the original ten-hour
cap. Snapshot: `incumbent-fix7-v5-development.ipynb` in phase3. G is deliberately
withheld from a ready-for-online export. No online learning, category B or
physical robot motion is authorized. Report only the scope actually qualified;
do not mistake partial imitation improvement for a new navigation capability.

Default status/report/stop and `--resume --clear-stop --offline` commands now
target V6 and restore its model override, source reuse and frozen review from
stored configuration. After completion, verify all main and supplemental
receipts, history preservation (68 cells), unchanged theory/scientific sources,
no remaining CUDA worker, refresh the human-readable notebook, update Plan 19
and this handoff, and give a concise honest summary.

## Current: Fix 7 Larger-Batch Repair In V5 (2026-11-28)

Direct host-GPU session **59809** runs `--stage development` in
`cache/numerical_experiment/picar/phase3/incumbent-fix7-v5` (now the CLI default).
Log: `incumbent-fix7-v5-development.log` in the parent phase3 directory.
It reuses the exact V2 data and both earlier fitting protocols by pinned
receipt, then tries the common **Adam .0001 / batch64 / max120 / min40 /
patience20** protocol in U/G. No extra acquisition, new objective, online
learning or B. This is the last targeted optimizer check currently planned.

V3's lower-rate batch16 fit selected G epoch four (.675 validation KL versus
.662 for the first protocol), stopped at eight, and preserved 2/4 initial-A,
1/4 moderate-A successes. It did not improve the first protocol and is sealed.
V4 stopped after software checks, before any new fit, when preflight identified
that storing many epoch checkpoints can exceed the legacy 128MB source reader.
V5 adds a separately bounded 512MB receipt-checked, weights-only distillation
reader. Default six-pass/four-patience trajectories are unchanged and tested.
The archived V2/V3/V4 numerical producer hashes are explicitly accounted for by
the reuse compatibility check; arbitrary numerical changes still fail.

The carried ledger is **2.22742 active h**, including V1, V2's fixed-image
probe and V4's 78-second preflight once. The ceiling remains ten hours total.
Before launch, the affected numerical/reuse/probe/report suite passed 67 tests;
the runner also executes the full Fix7 acceptance suite. All old active-session
notes below are historical. Inspect development, then run the fixed-image
probe for V5 and charge it once as below before any fresh panel. No fresh
assessment has started. Do not let a low KL alone qualify coached steering.

At about **2.81 active h**, V5 U completed its 40-pass minimum and again
selected epoch zero. Its development outcomes retained 2/4 initial-A and 1/4
moderate-A successes. G's long fit is near epoch 102/120; best so far is epoch
99, validation KL .63264, left agreement 1/16 and right 3/6. It is genuinely
lower KL but not reliable steering. All epochs, original/new retention and
named optimizer/RNG state remain checkpointed. The longer reader is needed:
retained epoch states exceed the legacy 128MB bound. No additional data was
acquired. After G development ends, inspect **actual behavior and the fixed-
image probe** before deciding whether there is a useful G initialization.
The runner's `qualify` helper is only an initial-retention screen; it is not
the full behavioral checklist. Do not misrepresent a technical export or a
preserved straight-driving floor as demonstrated coached navigation. Any
necessary handoff-qualification correction must be separately versioned,
reuse all sealed development evidence, and precede the untouched fresh panel.

## Current: Fix 7 V3 Matched Fitting Repair (2026-11-28)

Direct host-GPU session **37961** is running `--stage development`, log
`cache/numerical_experiment/picar/phase3/incumbent-fix7-v3-development.log`.
Root/default CLI target is now `incumbent-fix7-v3` in that same phase3 directory.
Do not duplicate the worker. It reuses V2's completed data/numerical units by
pinned receipt; no recollection or new training observations. U/G both try
Adam .0003, up to 60 passes, with the same validation patience and objective.
V2's 16 units plus parent are sealed, with **1.96656 active h** carried forward
once (including V1 and the 16.42-second language probe). The total cap is still
ten hours. The old V2 running-session notes below are historical.

V2 U selected epoch zero; G selected epoch six, validation KL 1.513 -> .662,
original validation KL .0152, turning agreement 3/22. I/U/G all had the same
development success pattern: initial A 2/4, moderate A 1/4. However, the
separately sealed fixed-image probe showed G's left/right steering nearly
coinciding on three original validation histories. This motivated the matched
lower-rate fitting repair before freezing fresh assessment. Snapshot:
`cache/numerical_experiment/picar/phase3/incumbent-fix7-v2-development.ipynb`.
All 71 targeted tests passed before launch; subsequent report-only corrections
fixed links for supplemental diagnostic receipts. Reuse tests cover immutable
producer identity, exact settings, changed numerical inputs/seeds and fresh
panel exclusion. Scientific numerical modules are unchanged; versioning
changes orchestration, default root and adds receipt reuse.

When development exits, inspect both protocols and run the language probe with
the default V3 root. Its updated scanner includes reused original data/fits.
Charge the sealed probe's cumulative active seconds exactly once into the idle
parent ledger, as described below. Then use `--resume --stage all --offline`
only after inspecting the candidate, freezing the common protocol before fresh
assessment. No online campaign or category B is authorized.

## Current: Fix 7 V2 Teacher Passed; Development Running (2026-11-28)

Direct host-GPU session **46460** is running `--stage development` in
`cache/numerical_experiment/picar/phase3/incumbent-fix7-v2`; do not duplicate it.
Log: `incumbent-fix7-v2-development-run2.log` in the parent `phase3` directory. The
default CLI output now points to v2. `--resume --clear-stop --offline` restores
the model override and prior-attempt identity from its ignored configuration.
The current invocation performs the approved paired 512-capture collections,
feature preparation, warm distillation and matched development checks. Inspect
capability/directional evidence before starting the optional fresh panels;
no further user approval is required within the ten-hour allocation.

U collection is sealed at **522 captures, 456 usable histories, 40 episodes,
7 teacher successes**, with target action counts left 0, right 3, forward 453.
These are teacher-collection outcomes, not student performance. U/G fits have
not started. U frozen-feature preparation combines 580 original histories and
456 new ones. A reporting-only graceful restart stopped session 25581 at a
verified **403/1,036-history** checkpoint (1.0010 total active h); all cached IDs
were unique and scientific fingerprints unchanged. Current session resumes
that cursor. No observation or fit was repeated. Reporting tests now pass
19 cases. The measured operational forecast is roughly **2--4 h remaining**
from .9842 active h, including a repair allowance and optional fresh panels.
It is stored in ignored `agent_forecast.json`; the artifact-only report ages
it by active time, excluding pauses, and respects the completed-state zero.
The running worker was restarted to load these presentation refinements;
subsequent science source edits still require a new version.

G collection also sealed: **515 captures, 460 histories, 36 episodes, 8 teacher
successes**, with action counts left 59, right 65, forward 295, reverse 1,
stop 40. U's semantic dataset is complete (1,036 histories: train 830,
validation 206, disjoint episode split). Current work is G's 1,040-history
semantic preparation, followed by the matched fits/development checks.
Collection success is not student performance and the differing episode
counts are not a paired success-rate experiment.

After `--stage development` exits, run the separately versioned GPU diagnostic
before freezing fresh assessment decisions:

```bash
~/.venv/bin/python -m numerical_experiment.picar_incumbent_language_probe run --offline
```

It evaluates I and every sealed U/G fit on three deterministically selected
**original validation histories**, with none/left/right/straighten instructions
at an identical image/action/time history. It adds no training observations.
The bounded coding agent completed and was closed; nine CPU tests passed.
Output: `diagnostics/language-probe-v1/` under the campaign. Its source producer
and input parent checkpoint are archived there for recovery. The report reads
the sealed summary into a compact steering-in-degrees table; interpret actual
amplitude, not a tiny floating-point sign change as meaningful steering.

The probe has its own active-time ledger. Before resuming the parent, charge
its cumulative `active_seconds` **exactly once** to the idle parent's stored
`charged_seconds`, and record the completed probe receipt in `decisions` and
an `external_charges` map. Use the stored parent RunStore configuration and
transaction APIs; preserve all completed units and do not alter identities.
Then resume the main runner with `--stage all` only after inspecting retained
capability, directional evidence and the common fitting protocol. No user
approval gate was added. The default screening is a development heuristic,
not an equivalence test or a substitute for this inspection.

An incidental evaluator-cache split was checked without changing the scorer.
The two identities differ only in serialized tokenizer backend padding state.
Enabling explicit padding reconstructs the exact two backend hashes; repeated
explicit-padding token IDs match. The one common saved RGB input also has
identical processed-input hash and score. Models, vocabulary and all other
processor fields match. Audit receipt: `diagnostics/tokenizer-state-audit-v1`.
Both cache banks remain untouched; no scientific recipe or label was changed.

The prior teacher-stage session 37645 exited successfully at **.4739 active
hours total**, including v1. V2 reproduced the original binary outcomes again.
Its first revised prompt passed **4/4 requested turn cases**, including both
directions, with about .49 seconds per inference. In the paired closed-loop
trial U drove straight; G produced 5 left, 3 right, 10 forward and 2 stop target
actions. Executed G steering averaged 11.38 degrees, with two turn bouts and
141 degrees cumulative yaw motion. Both failed the trial. Visual inspection
showed G clearing the barrier, approaching the ball, overshooting a late
correction and colliding with a wall. This is improved directional behavior,
not task mastery. The stationary collections will preserve successes/failures.

V1's restoration passed, but all three prompt candidates chose forward in
every paired audit scene, ignoring four turn requests per prompt. V1 acquired
no new fitting data and did not distill a student. Its orchestration is now
sealed as `superseded_teacher_repair`; all eight units and their receipts are
immutable. A notebook snapshot is preserved at
`incumbent-fix7-v1/teacher_diagnostics_report.ipynb`.

V2 separates the constant task from operator corrections in the teacher's
prompt only and adds balanced conditional examples. The persistent task
remains in the teacher system prompt and every student causal history; actual
operator events/statuses are retained. This is a hypothesis under test, not
an established cause. Architecture, incumbent parameters, rewards, splits,
capture budget and fitting objective remain unchanged. No geometry chooses
teacher actions. All **56 new CPU tests** passed before launch.

V2 explicitly carries V1's **0.23957 active hours** into its ledger through
`--prior-attempt`; the ceiling remains **ten hours total across versions**.
The notebook has a concise repair note and a link to the earlier diagnostics.
Earlier Fix 7 sessions and all Fix 6 milestones below are historical.

## Current: Fix 7 Restoration Passed; Teacher Diagnostics Running (2026-11-28)

The user authorized implementation and execution of **Phase 3 Fix 7** with a
**ten-hour incremental active compute ceiling**. This supersedes the historical
"do not start another phase" note below. No online campaign, category B or
physical robot motion is authorized. The deliverable is improved initialization
or a localized failure diagnosis, with a concise chronological notebook section.

New code: `numerical_experiment/picar_initialization_repair/`. All 53 new CPU
tests passed, including numerical merge/fitting, fixed episode splits, actual
simulator pause/resume, no-cue input parity and artifact-only reporting. Both
bounded coding agents completed and were closed. The existing Fix 6 code and
sealed outputs remain untouched. A float32 history-clock rounding defect found
by the short simulator test is corrected only in the new acquisition wrapper;
distinct future timestamps still fail the original causal check.

Direct host-GPU session **68061** is running teacher diagnostics. Do not launch a
duplicate. Root: `cache/numerical_experiment/picar/phase3/incumbent-fix7-v1`.
Log: `cache/numerical_experiment/picar/phase3/incumbent-fix7-v1-teacher.log`.
The first sandboxed invocation sealed software acceptance and exited because
PyTorch could not see CUDA in that sandbox. No observation was collected.
The host-access retry resumes the same identity and completed software unit.
The restoration session 38180 exited successfully: all 580 original histories
were recovered with the original 515/65 split. Saved-output errors across 12
causal histories were feature 1.79e-7, actor 4.77e-7 and control 6.71e-10;
no-cue metadata changed outputs by exactly zero. Old/new interfaces had the
same successes and failures on all eight original layouts: initial A 2/4,
moderate A 1/4. Mean task returns were old/new 30.1996/29.5206 (initial A) and
3.2416/2.9668 (moderate A). Timing differences were retained. No new training
collection or fitting has started. The ledger after restoration was 0.211 h.
The model reuse override is stored in the ignored resolved configuration.
There is no dependency on an outside source-code checkout; a fresh clone can
use the loader's default pinned model download.

The restoration stage verified original data/parameter/receipt identities and
saved features/actions, then ran the incumbent's original four initial-A and
four moderate-A layouts through old and no-cue new interfaces. The full runner includes paired teacher diagnostics,
512 new captures per U/G condition, warm-started LTM distillation with original
equal-weight histories, matched capability checks, optional locked fresh panels,
and accepted critic/Fisher handoffs. It has a matched lower-rate fitting repair
for development retention loss; further targeted repairs are authorized within
the budget. If teacher readiness or capability cannot be resolved automatically,
inspect diagnostics and use that authority rather than escalating immediately.

Status/report/stop commands from the checkout root:

```bash
~/.venv/bin/python -m numerical_experiment.picar_initialization_repair status
~/.venv/bin/python -m numerical_experiment.picar_initialization_repair report
~/.venv/bin/python -m numerical_experiment.picar_initialization_repair stop
```

After checking the active worker and completed stage, continue with:

```bash
~/.venv/bin/python -u -m numerical_experiment.picar_initialization_repair --resume --clear-stop --offline
```

The prior Fix 6 milestones below are historical. Never resume them for Fix 7.

## Current: Fix 6 V4 Complete; GPU Free (2026-11-28)

**The approved task-only coaching scope is complete: 23/23 units sealed.**
Direct session **2194 exited successfully**; no experiment CUDA process remains.
Do not resume training or start another phase without a new user request.
All running/paused entries below are historical. The completed root is
`cache/numerical_experiment/picar/phase3/coaching-fix6-v4`; the final invocation
log is `coaching-fix6-v4-run4.log` in the parent `phase3` directory.

The final audit passed: task-only rewards, no adherence inference/rewards,
unique exactly-once retirement, disjoint initial/replay/retired evidence,
finite learner parameters, rank-64 archive, ten required evaluation panels
per trajectory, and unchanged scientific sources/theory. All **24 completion
receipts** (23 units plus orchestration) were independently checked. Prior
versions remain untouched. The notebook was regenerated from sealed artifacts;
all **64 historical cells** are exactly preserved. The closing CPU suite passed
**460 tests**. Reporting-only refinements explicitly distinguish training
success from unassisted learning and descriptive ranges from confidence
intervals; no mathematical/runtime source or experimental setting changed.

Fresh evidence (two stream pairs, conditional on one fitted U/G initialization):

| Final unassisted panel | U successes | G successes | Mean G minus U task return |
| --- | --- | --- | --- |
| Initial A | 0/16 | 0/16 | -0.82255 |
| Moderate A | 0/16 | 0/16 | -0.22996 |

Coached-condition fresh training had **5/181 successes**, versus U **0/195**.
Training included exploration and tapered G cues; final panels included
neither. These training successes did not establish persistent unassisted
navigation. G-minus-U budget-averaged return was -0.75575 (initial A) and
-0.52039 (moderate A). Both fresh seeds favored U on endpoint task return.
No coaching advantage in unassisted task completion or sample savings was
demonstrated. These are descriptive pilot findings, not an equivalence test
or a general rejection of coaching or FD+TD. Initialization and online
coaching are a combined treatment; this was not an FD-versus-no-FD comparison.

The sealed active-time ledger is **17.162 hours**, including prior/support
charges once and excluding user pauses. Allow about 0.1 additional active
hours for final report/test/documentation closeout (about 17.3 hours total),
well below the 28-hour cap. Recorded storage is **26.91 GB**, below 500 GB.
The canonical output is `numerical_experiment/picar/plan19_results.ipynb`;
the chronological V4 section and its conclusion are at the bottom, progress
near the top. No remaining Fix 6 work or active execution session exists.

## Current Milestone: Last Fresh Trajectory Running (2026-11-28)

V4 has **21/23 sealed units**, about 14.99 active hours. Fresh pair 1's G path
is complete (1,037 acquisitions, natural episode-boundary overshoot); its final
initial-A and moderate-A panels each recorded 0/8 successes. The final U path
has started, followed only by the integrity audit and reporting closeout.
Direct session **2194**, log `coaching-fix6-v4-run4.log`, root
`coaching-fix6-v4` remain active. Do not launch a duplicate worker. All science
and scope remain unchanged; the 28-hour cap still applies. Earlier progress
and interrupted-session entries below are historical.

## Current: V4 Recovering After Chat Interruption (2026-11-28)

The user requested resumption after an interrupted chat turn. The prior
worker/session 27679 was no longer present and CUDA had no compute process;
do not assume a chat interruption leaves a direct worker alive. All **20
sealed units** and the active checkpoint checksums passed validation, and
scientific source hashes still match the stored identity. G in fresh pair 1
is saved at **307/1,024 acquisitions**, stage `label`, checkpoint commit
`52ade6ed288449b8a90f7d65969acc57`, with `reward_mode=task_only`.

The ordinary module command with `--resume --clear-stop --offline` has been
launched in direct session **2194**. New invocation log:
`cache/numerical_experiment/picar/phase3/coaching-fix6-v4-run4.log`.
Do not launch a duplicate. The starting ledger is about 13.043 active hours;
idle time between invocations is excluded and no support charge was added.
Remaining scope is this G path, the final U path, and the integrity audit.
All earlier running-session notes below are historical.

## Current Milestone: First Fresh Pair Sealed (2026-11-28)

V4 is at **20/23 sealed units**, about 12.64 active hours. Fresh stream pair 0
is complete; pair 1's G path is running, followed by U and the final audit.
Session **27679**, root `coaching-fix6-v4` and log `coaching-fix6-v4-run3.log`
remain active. The measured forecast is about **4.6--6.8 hours remaining**.
Do not launch a second worker or change scientific settings.

Fresh pair 0 final panels: U and G each had 0/8 successes in both initial A
and moderate A. G-minus-U task-return gaps were -0.63653 and -0.07100,
respectively. These are one-pair descriptive effects, not significance or a
completed-study conclusion. Paired reporting excludes unsealed pair 1.
Continue the approved scope unchanged; earlier milestones below are history.

## Current Milestone: First Fresh U Complete; G Running (2026-11-27)

V4 is at **19/23 sealed units**, about 10.36 active hours. Both development
paths and fresh pair 0's U path are complete; pair 0's G path is running its
initial unassisted panels. Session **27679**, root `coaching-fix6-v4` and log
`coaching-fix6-v4-run3.log` remain unchanged. No runtime source/config changes
have occurred. Remaining scope is this G path, fresh pair 1 in G/U order,
then the final audit. Continue unchanged within the 28-hour ceiling; prior
progress entries below are historical, not additional execution requests.

## Current Milestone: V4 Fresh Assessment Started (2026-11-27)

Both development trajectories are sealed: **18/23 units complete**. The first
fresh stream pair has begun, U first. Session **27679** and invocation log
`coaching-fix6-v4-run3.log` remain active; do not launch another worker. G
development ended at 1,033 captured acquisitions (natural episode-boundary
overshoot). U and G each had zero successes in both final unassisted panels.
These are development results, not the fresh comparison conclusion.

The ledger is about 8.16 active hours. The measured complete-path forecast is
roughly **9--13 hours remaining**, including closeout, within the unchanged
28-hour allocation. Continue the two fresh stream pairs and final audit;
do not alter rewards, initialization, guidance or learner settings in response
to these development outcomes. All earlier paused/progress entries below are
historical. The task-only amendment and immutable-artifact rules still apply.

## Current: V4 Resumed From The Verified Pause (2026-11-27)

The user returned the node and requested resumption. All 17 sealed-unit
receipts and the active G checkpoint checksums passed; scientific source
hashes still match the resolved configuration and the theory notebook is
unchanged. CUDA tensor allocation passed in the project venv. No experiment
worker was active before launch.

The approved task-only campaign is now running in direct execution session
**27679**, using the ordinary module entry point with
`--resume --clear-stop --offline`. Invocation log:
`cache/numerical_experiment/picar/phase3/coaching-fix6-v4-run3.log`.
Do not launch a duplicate worker. The starting ledger was 6.285 active hours;
no support charge was added and the user pause is excluded. G resumes at
306/1,024 acquisitions, then the existing runner executes both fresh U/G
stream pairs and final integrity audit within the unchanged 28-hour ceiling.
Keep adherence inference/rewards disabled. Earlier paused/running entries
below are historical.

## Current: V4 Gracefully Paused; Node Free (2026-11-27)

The user requested the node. The STOP request was honored at a durable
checkpoint; direct session **7513 has exited** with the expected checkpointed
`InterruptedError`. No experiment worker or CUDA compute process remains.
The following running entries are historical, not instructions to restart now.

V4 has **17/23 sealed units**. Both initializations and U development are
complete. G development is paused at **306/1,024 captured acquisitions**, 22
completed training episodes, stage `fit`, with 1,028 fit-metric rows. Its
nominal n=256 unassisted panels are saved: initial A 0/4 and moderate A 0/4.
This is incomplete development evidence, not a completed paired comparison.
U's final panels remain initial A 0/8 and moderate A 0/8. No fresh stream pair
has started. Remaining scope is G development, two fresh U/G stream pairs,
then the final audit/report, subject to the existing 28-hour active ceiling.

The ledger is **6.285 active hours**, including the original support charge
once. User pauses are excluded. Storage is about 20.65 GB. All 17 completion
receipts and the active G checkpoint manifest/state checksums were verified;
the checkpoint loads on CPU and records `reward_mode=task_only`. Scientific
source hashes still match the resolved configuration. The theory notebook is
unchanged and all 64 historical reporting cells are preserved exactly. The
results notebook has been refreshed from saved artifacts to show paused state.

Root: `cache/numerical_experiment/picar/phase3/coaching-fix6-v4`.
Log: `cache/numerical_experiment/picar/phase3/coaching-fix6-v4-run2.log`.
G unit: `units/trajectory-62c69b689cb0`; checkpoint commit
`879792be1dc942d38ade8fbdc289b6b1`. No source changes are needed for recovery.
When the user returns the node, inspect GPU availability and resume using the
module entry point from the repository root:

```bash
~/.venv/bin/python -u -m numerical_experiment.picar_coaching --resume --clear-stop --offline
```

The ignored configuration restores the explicit model override. Do not add
`--support-seconds` again. Keep adherence inference/rewards disabled, preserve
all sealed units and prior versions, and reforecast after G development ends.

## Current Milestone: V4 Coached Development Running (2026-11-27)

The U development trajectory is sealed; **17/23 units are complete**. G
development has started its n=0 unassisted panels. Session remains **7513**;
log remains `coaching-fix6-v4-run2.log`. Do not launch a duplicate worker.
U training ended at 1,028 captured acquisitions (allowed episode-boundary
overshoot). Its final initial-A and moderate-A panels each had 0/8 successes.
This is a development outcome, not a matched U/G or fresh-assessment result.
Continue G and then both approved fresh pairs automatically if the measured
forecast fits the remaining 28-hour allocation; no review gate was added.

## Current Milestone: V4 Online Development Started (2026-11-27)

Both stationary initializations are complete; **16/23 units are sealed**.
Active session remains **7513**, log `coaching-fix6-v4-run2.log` in `phase3`.
The first U development trajectory has begun its n=0 unassisted panels;
online optimization follows those panels. Do not start another worker.
The remaining scope is the U/G development pair, two fresh stream pairs and
final audit/reporting. The main runner handles this automatically.

Initialization: U 769 captures / 655 usable histories / 515 training histories;
G 770 / 686 / 548. Teacher-collection successes were U 0/68 and G 6/53.
Those are not student evaluation scores. Distillation selected U epoch 12
(validation KL .17758, turning agreement 1.0) and G epoch 10 (validation KL
.71594, turning agreement .79381). Both neutral STM checks and equal-weight
initial Fishers completed without initialization pi decay. G used 106/200
enabled windows and 142 cues; all adherence scoring/reward remains disabled.

The ledger was about 3.49 h including old/support charges at this milestone;
the initialization-complete planning range is 12.5--15.5 h remaining, to be
updated using complete development-path times. Keep the 28 h total ceiling
and .7 h closeout reserve. Earlier progress notes below are historical.

## Launch Correction: Use The Module Entry Point (2026-11-27)

V4's four software/geometry/teacher/resource units passed and sealed. The first
invocation then failed before collecting an observation because Python
multiprocessing cannot respawn the simulator from a `<stdin>` main script.
This was a launcher defect, not a model/scientific change. Session 81033 exited.
The campaign was resumed with the ordinary `python -m` CLI, retaining the same
source/config identity and completed checks. The active direct execution
session is **7513**. U stationary initialization is complete (769 captures,
655 usable histories, 515 training histories in its equal-weight initial
Fisher). G stationary collection is also sealed: 770 captures, 686 usable
histories, 53 episodes and six successes (versus U's zero). Its 106/200 enabled
windows delivered 142 cues; no adherence outcome was scored or rewarded.
G frozen-feature/distillation preparation is running. These are teacher
collection outcomes, not evidence of student learning. U distillation selected epoch
12, with held-out KL 0.17758 and turn agreement 1.0. These are imitation
diagnostics, not navigation success; U's 68 collection episodes had no success.
Current log is
`cache/numerical_experiment/picar/phase3/coaching-fix6-v4-run2.log`.
Use only the module command shown below on future restarts, not an inline
Python/heredoc invocation of `run()`. No initialization observations existed
at the first failure; original invocation/error logs remain preserved.

## Current: Fix 6 Task-Only Campaign Running (2026-11-27)

V4 acceptance passed **455 CPU tests**; both bounded coding agents are closed.
The GPU campaign is running in direct execution session **81033** (not tmux).
Root: `cache/numerical_experiment/picar/phase3/coaching-fix6-v4`.
Durable invocation log: `coaching-fix6-v4-run1.log` in the parent `phase3`
directory. Do not start a second worker. The root has 23 planned units:
software, geometry, teacher, resources; six initialization units per condition;
six online trajectories; final integrity audit.

The launch carries **5,434 support seconds**, including V3's 4,700.91-second
charge once, this amendment/implementation, and a conservative 300-second
allowance for preceding review/closeout not in that sealed ledger. Add runtime
only once; exclude user pauses. The same 28-hour total ceiling and 0.7-hour
closeout reserve remain. The model override is recorded in ignored config;
the repository still defaults to a pinned download for a fresh installation.

After a restart, inspect GPU processes, the invocation log and root
`progress.json`, then resume from the project venv with GPU access:

```bash
~/.venv/bin/python -u -m numerical_experiment.picar_coaching --resume --clear-stop
```

Use the module's `status`, `report` and `stop` commands as needed. Do not add
`--support-seconds` again on resume. Complete the authorized task-only scope
autonomously if geometry/teacher/resource checks pass. Instruction adherence
is disabled, not pending; no compliance audit or model call may be restored.
The new notebook tag `plan19_phase3_fix6_task_only` preserves all 64 historical
cells (including the prior failed readiness section). New progress is near
the top; the chronological V4 section is at the bottom. Earlier notes below
are superseded by this current-running entry.

## Current: Fix 6 Task-Only Amendment Authorized (2026-11-27)

The user authorized removing unreliable Qwen adherence evaluation and then
executing the revised Fix 6 experiment. The amendment is appended to
`plan19.md`. Current implementation targets a NEW root:
`cache/numerical_experiment/picar/phase3/coaching-fix6-v4`.
Preserve all V1--V3 artifacts, audit results and existing notebook cells.

Both U/G now receive only the existing signed-square TASK reward divided by
10; no adherence model is constructed/called, no compliance audit is required,
and no shaping bonus, penalty or pending adherence label exists. G still gets
coached initialization plus tapered online text guidance; U is uncoached.
Instruction histories, causal publication/expiry, steering metrics and
subtitled outcome galleries remain. Keep the V3 teacher prompt, model and seed
namespace, fixed learner recipe and planned 6.2--6.5 scope. Reward-mode recovery
checks reject old mixed-reward/unversioned checkpoints. This is not permission
to replace Qwen rewards with geometric rewards.

The total 28-hour ACTIVE ceiling still includes prior Fix 6 work once. V3's
sealed ledger charged 4,700.91 seconds; add only this new implementation and
execution time, not unrelated idle time or user pauses. Preserve 0.7 hours for
closeout. Reforecast after readiness, initialization and development.
Readiness still requires geometry safety and both teacher turning directions
within the timing margin. Once acceptance passes, execute all approved stages
without a routine user review. No category B, rank sweep or extra conditions.

Two authorized Sol agents own bounded reporting/video and task-only regression
tests; parent owns the campaign, reward path, integration and GPU execution.
Implementation/acceptance is in progress; do not start a duplicate worker.
The new CLI default root is V4. Earlier stop/running notes below are historical.

## Current: Fix 6 Stopped At Readiness; Node Free (2026-11-26)

Fix 6 software and readiness work (6.0--6.1) are complete. The final pilot
failed its adherence-evaluator gate; initialization, development learning and
fresh assessment **have not started**. No sample savings or coaching-learning
effect was measured. Do not resume long collection/training against this
failed evaluator or silently lower the readiness threshold.

Current root: `cache/numerical_experiment/picar/phase3/coaching-fix6-v3`.
Its five units and orchestration are sealed; root `progress.json` records
`readiness_failed` and `node_free: true`. Both coding agents and the GPU worker
have exited. The charged active ledger through the integrity audit is 4,700.91
seconds (1.306 hours), including prior pilots/support once, not 28 hours spent.

- Geometry: 12/12 audited layouts had no unsafe contact.
- Teacher: two correct left turns, two correct right turns and two followed
  straight requests; all 12 paired U/G calls met the timing margin. Median
  inference was 0.507 seconds against the one-second control period.
- Frozen Qwen adherence judge: 15/24 clear sealed audit cases correct (62.5%),
  below the 90% guide. Six of twelve correct maneuvers were called violations;
  three of twelve violations were called adherent. Ambiguous cases are
  reported separately, not included in this denominator.
- Final acceptance rerun: 407 tests passed, including the 90 reporting/video
  tests (also run separately). The five artifact receipts/recovery states, frozen source hashes,
  unchanged theory and all 60 historical notebook cells verified; the audit
  is sealed at `provenance/readiness-integrity-v1` beneath the current root;
  that earlier audit records the preceding 405-test acceptance run. Final
  reporting code, tests and documents are captured separately at
  `provenance/readiness-report-closeout-v1`.

The canonical `plan19_results.ipynb` has concise gate outcomes, confusion
counts, saved before/after image examples and a conclusion. V1/V2 source
snapshots, raw judgments and separate `readiness_report.ipynb` files are
preserved; these prompt-development pilots are not learning replicas.
The remaining question is reliable adherence evaluation, not a demonstrated
failure of coaching. Discuss a separately versioned repair before more model
inference or training. The module's artifact-only `report` command can refresh
the notebook without the GPU. Earlier running/restart notes below are history
and are superseded by this section.

## Current: Fix 6 Final Development Refinement Running (2026-11-26)

Current root is `cache/numerical_experiment/picar/phase3/coaching-fix6-v3`;
log is `coaching-fix6-v3-run1.log` in `phase3`, execution session 67622.
The full campaign is authorized, but collection/training is gated on the new
readiness checks. Do not start a duplicate process. Current default CLI output
is V3, so `--resume --clear-stop` restores this version and its recorded model
override. GPU execution needs the unsandboxed environment; the driver works.

V2 is also sealed as a development refinement, with its own source snapshot
and `readiness_report.ipynb`. Development examples improved turns/stops but
still mislabeled correct reverse motion; teacher diagnostics produced two left
turns, no right turns, with all 12 calls within the timing margin. V3 adds
explicit reverse/pass-right examples. Teacher layout selection is geometry-only
(two left, two right, two straight); compliance audit seeds are new. V2 audit
labels were not used to select this refinement. No student has trained yet.

This is the final prompt candidate within the bounded correction activity.
If it passes, continue all approved initialization/development/assessment
scope automatically. If it fails, preserve/report the failed gate and release
the GPU; do not launch long paths or lower the acceptance threshold silently.
V3 starts with 3,900 support seconds, already including V1/V2 work once.
Do not add the earlier pilot totals again. All code/acceptance checks and
reporting/data mechanics described below apply; both coding agents are closed.

## Current: Fix 6 Corrected Readiness Started (2026-11-26)

The authorized Fix 6 campaign is running under the same 28-hour active ceiling.
Current root: `cache/numerical_experiment/picar/phase3/coaching-fix6-v2`;
invocation log: `coaching-fix6-v2-run1.log` in the parent `phase3` directory.
The direct execution session is 1294. No tmux was requested for this local
session. Do not start a duplicate worker. The notebook now has a Fix 6 progress
cell near the top and a concise chronological section at the bottom.

The first pilot, `coaching-fix6-v1`, is sealed: geometry passed, compliance
judged every example violated (12/24 clear audit correct; zero positive cases
recognized), teacher choices were all forward, and generation took median
1.66 s versus the 1 s control deadline. No learner was trained. Its source
snapshot and `readiness_report.ipynb` remain intact. A bounded versioned
correction is now being tested; do not revert to the failed prompt/path.

V2 changes: short grounded action-only teacher; explicit numeric and verbal
execution evidence for Qwen adherence; fresh compliance audit seeds; coaching
on the control clock, actual cue-exposure IDs and scheduled policy expiry;
full supersession/control evidence through the scoring cutoff; exact backend
execution/expiry segments; discounted fallback gaps retained in real decision
TD targets; physical-time replay-context masking; and resume-status/storage
scan fixes. Both U/G use these corrections. Numerical recipe and planned
scope are unchanged. Expanded acceptance passed 404 CPU tests before the last
small telemetry/context changes; the campaign reruns acceptance itself.

V2 starts with 3,480 support seconds, covering implementation and the first
pilot once. Charge its subsequent execution once; exclude later user pauses.
The first pilot's separate 2,160-second total is already included, not extra.
Current CUDA access requires running outside the restricted process sandbox;
the GPU driver itself works. The model override is recorded in ignored run
configuration and restored automatically by `--resume`.

After a restart, check GPU/processes and `progress.json`, then resume from the
project venv with GPU access:

```bash
~/.venv/bin/python -u -m numerical_experiment.picar_coaching --resume --clear-stop
```

Use the module's `stop`, `status`, and `report` commands as needed. The current
default output is V2. Readiness must pass before any collection/training; if
the corrected audit still fails, report and pause according to the plan.
If it passes, proceed autonomously through both stationary initializations,
one development pair, two fresh stream pairs and integrity/report closeout.
Keep the requested initial/medium/final win/loss gallery, without extra
episodes just to manufacture recordings. Both coding agents are closed.

## Current: Fix 6 Implementation Authorized (2026-11-26)

The user requested execution of Phase 3 Fix 6, including the expanded video
gallery. Work began at approximately 15:59 PST. Implementing a new
`numerical_experiment.picar_coaching` package; Fix 5/5A scientific files and
completed artifacts remain unchanged. No long GPU experiment has started yet.
The proposed campaign root is
`cache/numerical_experiment/picar/phase3/coaching-fix6-v1`.

Scope: U/G, both head-only rank-one STM, TD+FD and rank-64 EWC; 768 stationary
initial captures per condition; one development and two fresh stream pairs,
1,024 new intervals per trajectory. Initial projector/LSTM/action-head LTM
must be refit from common pristine parameters, not inherited from the old
all-forward student. Only the common accepted frozen encoder is reused.
Readiness must establish safe geometry, Qwen compliance and both turn
directions before longer collection. Approved ceiling is 28 active hours,
with 0.7 hours reserved for closeout; count implementation time once.

Parallel Sol agents own `coach.py`/coach tests and `report.py`/`video.py` plus
their tests; coordinator owns remaining integration. Focused core and actual
simulator/recovery tests pass; integration/acceptance is still in progress.
Do not launch a second worker. Before resuming an interrupted implementation,
inspect existing processes, this package, tests and root progress, then finish
acceptance and launch the versioned campaign. No physical robot access.

## Current: Fix 5A Complete; Node Released (2026-11-25 Compute Completion)

**Do not resume or start another phase automatically.** All 12 required
extension units and the parent orchestration are sealed complete. The final
GPU worker PID4747 and tmux `plan19-fix5a` have exited; no GPU compute process
remains. The final invocation is preserved in
`cache/numerical_experiment/picar/phase3/head-awac-rank-fix5a-v1-run6.log`.
Compute finished at 23:50 PST on November 25; closeout followed.

The canonical `plan19_results.ipynb` has a completed Fix 5A conclusion, compact
endpoint table and visible plot captions. All 56 legacy notebook cells are
unchanged. The requested outcome-selected original-camera success clip remains
linked below the preselected clips, with its open-direct-path qualification.

| Condition | Initial A successes | Moderate A successes | Moderate A mean raw return |
| --- | ---: | ---: | ---: |
| TD replay, diagonal (reused) | 8/16 | 3/16 | -2.068264 |
| TD + FD, diagonal (reused) | 8/16 | 2/16 | -8.545098 |
| TD replay, rank 64 | 8/16 | 2/16 | -8.657295 |
| TD + FD, rank 64 | 8/16 | 2/16 | -8.729854 |

These are two paired training seeds on the same eight held-out layouts, not
16 independent training replicas. Every condition has rank-one STM. Wider EWC
changes mean moderate-A return by -6.589030 for TD and -0.184756 for FD. The
positive interaction (+6.404275) is driven by TD losing one success on seed
199102, not by an FD improvement. No samples-saved/S estimate is supported.
Keep diagonal TD replay as the current A-only incumbent, not as a statistically
established universal winner. No B/physical-navigation claim follows.

Rank 64 passed its numerical/resource audit, genuinely expanded critic
correlation coverage (85.1--95.4% at the new assessment endpoints), and added
only +2.2%/+1.4% observed whole-path time for TD/FD. These include different
policy trajectories and evaluation; they are not isolated operation timings.
No rank fallback, ridge correction, numerical repair or scope expansion was
used. Selection remains the original .1 ridge and 12.142951965332031 FD strength.

Final acceptance: **282 tests passed in 15.39 seconds**. All 95 frozen numerical
hashes and theory hash match. The 29 source and 13 extension completion receipts
and all 42 recovery payload checksums passed; all six new trajectories have
unique retired IDs, disjoint 256-item replay and finite rank-64 archives.
Original Fix 5 is unchanged. The first sealed audit is in
`provenance/final-audit-v1`; final reporting/caption acceptance is versioned
separately in `provenance/final-audit-v2`. Final code/docs are captured in
`provenance/source-snapshot-v2`, without overwriting the earlier snapshot.

Campaign charge is **38,581.452 seconds (10.7163 hours)** including its initial
implementation allowance. Total including final checks/support is about 11.1
hours, within the 16-hour incremental ceiling; user pauses are excluded.
See the final audit/snapshot for accounting. The extension occupies about 3.6 GB,
far below the 500 GB ceiling. No agent or unified execution session remains open
once closeout finishes. Historical resume/pause instructions below are history;
a completed `--resume` may only verify/skip, never retrain sealed units.

## Current: Fix 5A Assessment Resumed (2026-11-25 17:55 PST)

The user requested continuation. Both paused checkpoint payloads/manifests and
all 95 numerical source hashes pass; CUDA works, about 496 GB is free, and no
duplicate worker remained. **Current worker: PID4747, tmux `plan19-fix5a`,
`head-awac-rank-fix5a-v1-run6.log`** in the same phase3 directory. Resume
verifies/skips the eight sealed units, then restores the first assessment
path at n619/1024. The selection remains fixed; continue its remaining
assessment scope and closeout only. About 4.79 active hours were charged
before this resumption, excluding the user pause. Prior pause instructions
below are historical and superseded by the user's resume request.

## Current: Fix 5A Cleanly Paused For Node Use (2026-11-25 13:11 PST)

**The node is released. Wait for the user's next resume instruction.**
Worker PID7041 and tmux `plan19-fix5a` exited normally after the STOP request;
NVIDIA reports no compute process. Current log is
`cache/numerical_experiment/picar/phase3/head-awac-rank-fix5a-v1-run5.log`.

Eight of twelve mandatory new units are sealed. Both development paths and
the selection are complete, without a retention correction. The first fresh
assessment path is **TD replay, rank64, seed199101, n619/1024, stage collect**,
unit `trajectory-35515deb6245`. Its midpoint (four held-out episodes/environment)
has initial A 2/4 successes, return 29.820409, and moderate A 1/4, return 2.680148.
These are an unsealed single-path preview, not final paired findings. Continue
this path, then FD seed199101, FD seed199102, TD replay seed199102; do not tune
the already sealed selection or rerun source controls.

The parent and active-child CURRENT manifest/state checksums pass. Parent
commit: `ba4f97e5207446a898173cc0f9a58694`; child:
`83d84a27cd7945438d31f2ce1e70fbd4` (6,710,426 state bytes). All 95 frozen
numerical hashes still match. All 279 focused tests passed after the saved
success-video change. The notebook shows `paused` and retains the requested
outcome-selected success link. No unified execution session or agent is open.

The final invocation reports **17,230.245 charged seconds (4.7862 hours)**;
the conservative saved restart ledger is authoritative. Keep the 16-hour active
ceiling, include small support/reload gaps once during closeout, and exclude
user pauses. Before restarting, check for an existing worker, then run from
the project venv:

```bash
~/.venv/bin/python -u -m numerical_experiment.picar_head_rank --resume --clear-stop
```

Use a new invocation log if launching in tmux. Resume restores the explicit
model override. At completion, add the actual-results conclusion, audit seals,
source receipts/payloads and acquisition pairing, refresh acceptance snapshot
to include the reporting/media changes, and update plan/handoff. No B, extra
replicas or broader grid is authorized. Historical running entries below are
superseded by this pause entry.

## Current: Fix 5A Selection Sealed, Assessment Started (2026-11-25 12:19 PST)

Eight of twelve mandatory new units are sealed. Both rank-64 development
paths completed; no retention correction was indicated. The frozen selection
is `selection-e58244573019`: ridge .1, FD coefficient12.142951965332031 in
TD+FD and zero in TD replay, all other original settings unchanged. Initial-A
development gaps against expanded T0 are -0.046585 for T+ and +0.165910 for
F+; both meet the five-unit matching band. Both have initial A3/8 and moderate
A0/8 successes. Their moderate-A returns are -19.989765 and -20.117650.

The first fresh rank-64 assessment path (TD replay, seed199101) has started.
Current worker remains PID7041 in tmux `plan19-fix5a`, run5.log. About3.93
active hours are charged; measured remaining planning range is5.7--8.1 hours.
Continue four assessment paths with sealed recipes, then actual-results
conclusion/audit/closeout. Do not tune on these assessment outcomes. All279
focused unit tests pass, including new camera recovery and video-link tests.
Earlier entries below retain their historical process states only.

## Current: Saved Success Clip Added; Fix 5A Continues (2026-11-25 11:19 PST)

The user requested a successful final moderate-A recording beneath the
preselected-video table, then continuation. First-layout preselection had
captured failures only. An offline CPU producer recovered the original scored
camera images by verified raw-pixel identities and assembled the TD-replay
seed199101 endpoint success (`eval:7363326094351058254:102`). It is explicitly
outcome-selected, not a new evaluation; the final-distribution layout has an
open direct path. No top-down history was saved for that episode. The separate
immutable media artifact is `head-awac-rank-fix5a-v1-success-example-v1` beside
the extension root; its provenance and video hashes are sealed. Code is in
`numerical_experiment/picar_saved_episode_video.py`; reporter and recovery
tests pass (39 tests). All 95 scientific hashes still match.

A brief clean checkpoint/reload made the link survive automatic refreshes.
**Current worker: PID7041, tmux `plan19-fix5a`, run5.log** in the same parent
directory. Run4 exited cleanly at n521 in midpoint evaluation; six units are
sealed. Continue the original approved scope, without retraining controls or
adding conditions. Count small support gaps once at final accounting. This
entry supersedes the PID/log in the prior resume entry below.

## Current: Fix 5A Resumed (2026-11-25 11:05 PST / 19:05 UTC)

The user requested resumption. Both paused checkpoint manifests/payloads and
all 95 numerical source hashes passed integrity checks. CUDA is available;
approximately 496 GB is free. No prior worker remained. The new worker is
Python PID **4693**, tmux session **`plan19-fix5a`**, with log
`cache/numerical_experiment/picar/phase3/head-awac-rank-fix5a-v1-run4.log`.
It restored the rank-64 TD+FD development path at n423/1024, stage `label`;
six units are sealed. The STOP flag was cleared by the resume CLI. Earlier
pause notes below remain history, not a current instruction to stay stopped.

Continue through the remaining FD development work, optional one correction,
frozen selection and four assessment paths under the existing 16-hour active
ceiling. Do not duplicate this worker. Source code/settings remain frozen;
the user pause is not charged. The same resume command in the prior entry
applies after any later halt, once the user authorizes continuation. Finish
the results-specific conclusion, tests, source/artifact audit and closeout.

## Current: Fix 5A Cleanly Paused At User Request (2026-11-25 17:44 UTC)

**The node is released. Do not resume until the user asks.** The extension
worker exited normally after its STOP request. Python PID 19419 is gone,
tmux session `plan19-fix5a` has exited, and NVIDIA reports no compute process.
The canonical notebook has refreshed and explicitly shows `paused`.

Extension root:
`cache/numerical_experiment/picar/phase3/head-awac-rank-fix5a-v1`.
Log: `head-awac-rank-fix5a-v1-run3.log` in the parent directory. Six of twelve
mandatory new units are sealed. The first rank-64 TD-replay development path
is complete at actual n1039: initial A 3/8, return 16.636658; moderate A 0/8,
return -19.989765. Its initial-A retention gap against expanded T0 is
-0.046585, within the declared five-unit band. The rank-64 TD+FD development
path is checkpointed at **n423/1024**, stage `label`, before its midpoint.
Partial outcomes are not fresh assessment or evidence of an FD/rank winner.

Paused parent and active-child CURRENT manifests and state payload checksums
were verified. Child commit is `5ab51850ac7d4e83888f854efb04943b` (5,593,337
state bytes); parent commit is `99bab4b6e12447128b009edd93af8ebd`.
All 95 frozen numerical source hashes still match. Report acceptance remains
35 passing tests; the earlier combined suite was 273 passes before two added
report tests. No sub-agent or unified execution session is running.

Final invocation log reports **9,711.413 charged seconds (2.6976 hours)**;
the saved conservative restart ledger is authoritative on resume. Preserve
the 16-hour incremental ceiling, count support/reload gaps once at closeout,
and exclude this user pause. Resume only after checking for another worker:

```bash
~/.venv/bin/python -u -m numerical_experiment.picar_head_rank --resume --clear-stop
```

That restores the recorded explicit model override and continues the same
FD path, then the optional single development correction, frozen selection
and four new assessment paths. It does not rerun sealed work. Tmux is an
available execution choice, not a scientific requirement. Finish the actual
results/conclusion, integrity audits, tests and plan/handoff closeout later;
do not expand to B or new replicas. Historical running entries below are
superseded by this pause entry.

## Current: Fix 5A In Tmux, First Development Path Past Midpoint (2026-11-25)

**Authoritative launch:** tmux session `plan19-fix5a`, Python PID **19419**;
`cache/numerical_experiment/picar/phase3/head-awac-rank-fix5a-v1-run3.log`.
Earlier unified sessions 20765/8498 exited cleanly for reporting reloads;
their logs are preserved. Do not start another worker while this session runs.
Check progress and the live process/session before any resumption.

The first rank64 TD-replay development trajectory is at about **581/1024
incoming intervals**, 1.347 cumulative charged hours, five sealed units. Its
midpoint at actual n525 retained initial A 2/2 (return 80.9104), moderate A
0/2 (return -19.6976). These are development diagnostics, not final calibration.
Expanded T0/F0 initial-A retention references are both 3/8, returns
16.6832/16.7246. Six new training paths are still the whole approved scope;
four old diagonal assessment paths are reused.

The full reporter is now loaded, with an explicit unsealed held-out preview
and a coarse measured remaining-time estimate after the first new path seals.
Reporting tests are **35 passed**; the earlier combined focused suite was
**273 passed** (two new reporting tests were then added). All **95 frozen
numerical hashes** still match. No scientific source changed after admission.
There are no open sub-agents. A sealed source/acceptance snapshot of 98 files
is at `provenance/source-snapshot-v1` beneath the extension root.

Continue monitoring the autonomous run through development, optional one
retention correction and four assessment trajectories under the 16-hour cap.
When complete, inspect paired rank/FD/interaction results, improve the final
notebook conclusion with actual findings, audit all source/completion/state
checks, update the plan and this handoff, and release GPU. Do not execute B or
new replicas. Before finishing, include any post-pilot support/reload overhead
in the final accounting (the runner's 240-second closeout reserve covers the
small support gaps between recorded invocations). Original Fix 5 artifacts
must remain unchanged. Restart command from the venv remains
`python -u -m numerical_experiment.picar_head_rank --resume --clear-stop`.

## Current: First Fix 5A Rank-64 Development Path Active (2026-11-25)

Both diagonal endpoint expansions are sealed and verified to leave learner
state unchanged. T0/F0 initial-A successes are both 3/8, with mean raw returns
16.6832/16.7246; moderate-A successes are both 0/8, returns -20.1788/-19.8600.
The first new path is TD replay, rank64, development seed 199301. At this
check it has 44 incoming intervals and 92 accepted fits. EWC proposal
influence and post-fit penalty are positive; no numerical error is reported.
Five units are sealed, about .614 incremental hours charged. Worker session
8498 / PID16792 and run2.log remain current. No agent remains open.

After an unexpected halt, inspect root `progress.json` and check for an
existing worker before launching `python -u -m numerical_experiment.picar_head_rank
--resume --clear-stop` in the project venv. The autonomous script still has
the remaining rank-64 development, optional single retention correction and
four paired assessment paths to execute under the 16-hour cap. The expanded
controls and numerical pilot need not be rerun. Keep all 95 frozen numerical
source hashes unchanged; only reporting/docs may change during execution.

## Current: Fix 5A Full Report Loaded, Calibration Resumed (2026-11-25)

All **273 focused tests** pass. Both Sol agents are closed. The full report
has been visually inspected and preserves every earlier notebook cell.
The worker was cleanly paused to reload the reporting module, then resumed
in unified exec session **8498**, Python PID **16792**. Current log is
`cache/numerical_experiment/picar/phase3/head-awac-rank-fix5a-v1-run2.log`;
the original run.log preserves the first invocation and planned stop.

Four units are sealed. The expanded T0 development endpoint has initial A
3/8 successes, mean raw return 16.6832; moderate A 0/8, -20.1788. The source
learner state was verified unchanged. The second F0 development expansion is
active. Use the original model, archived source hashes, rank64 admission and
16-hour incremental cap. Current charged total is about .51 hours; the six
new training paths have not started yet. Progress and read-only diagnostics
are now refreshed with the full Fix5A report. This entry supersedes the
earlier request below to reload reporting. No extra phase is authorized.

## Current: Fix 5A GPU Calibration Running (2026-11-25)

The actual rank-64 resource pilot is sealed, all **36 extension numerical,
source-integrity and scheduler tests pass**, and the real JSON report reads
three pilot units plus six reused diagonal controls with rank-64 validation.
GPU calibration is now running in unified exec session **20765**, Python
PID **15612**, with about 6.9 GiB allocated on the RTX 4070. Log:
`cache/numerical_experiment/picar/phase3/head-awac-rank-fix5a-v1-run.log`.
The runner begins with expanded held-out development evaluations of the two
sealed diagonal endpoints, then two new rank-64 development paths, optional
bounded retention correction, and four new assessment paths. No B learning.

The reporting agent is still finishing plots and tests. The working scaffold
updates progress already; once reporting is finished, pause/resume the worker
cleanly once to reload that reporting module. It is excluded from the frozen
numerical fingerprint. Never edit the frozen numerical modules mid-run.
Use `python -u -m numerical_experiment.picar_head_rank --resume --clear-stop`
from the project venv for restart, after checking that no duplicate worker
remains. Signal/STOP interruption uses the journal checkpoints.

## Current: Fix 5A Resource Pilot Complete, Rank 64 Admitted (2026-11-25)

The source-compatible initial Fisher and cached numerical/resource audit are
sealed under `cache/numerical_experiment/picar/phase3/head-awac-rank-fix5a-v1`.
All four tested ranks are numerically healthy. The initial full diagonal is
bit-identical to the saved source geometry. Initial critic correlated trace
coverage is 59.86% at rank 10, 92.95% at rank 32, and 97.65% at rank 64.
Cached selected-recipe three-step fits are 11.05/11.54 ms for diagonal/rank-64
TD replay and 32.18/32.86 ms for diagonal/rank-64 FD; retirement is about
5.7--6.0 versus 7.9--8.0 ms. Rank 64 was admitted without a resource fallback.

The profile invocation exited normally at 0.379 incremental hours, including
0.375 hours of overlapping implementation/support time since 14:58:50 UTC.
The remaining forecast is about 10--12.8 active hours under the 16-hour ceiling.
Three units are sealed. The notebook currently has a working progress scaffold;
the reporting agent is completing its full plots/tests before long GPU work.
Do not interpret profile-complete as completion of development or assessment.

Resume with `~/.venv/bin/python -u -m numerical_experiment.picar_head_rank
--resume --clear-stop`. The launcher restores the recorded explicit model
override automatically. Keep the existing numerical sources frozen; reporting
alone may continue improving. The GPU has passed acceptance but no learning
trajectory has started yet. A previous profile session 70502 exited cleanly.

## Current: Fix 5A Authorized, Implementation In Progress (2026-11-25)

The user instructed Sol to execute Fix 5A and authorized two parallel Sol
agents for numerical audits and reporting. Implementation began at
2026-11-25 14:58:50 UTC. CUDA execution on the RTX 4070 passed; all 89
upstream numerical hashes and the theory notebook match. Approximately
497 GB is free on the primary filesystem. The original Fix 5 stays sealed.

New implementation lives in `numerical_experiment/picar_head_rank`. The
runner and read-only source verification are being integrated; the numerical
and reporting agents own separate files. No long experiment has started yet.
The planned output is `cache/numerical_experiment/picar/phase3/head-awac-rank-fix5a-v1`.
Keep the 16-hour incremental cap, including implementation/support time.
Read the latest entry above the historical notes before restarting.

## Next Design: Fix 5A Authored, Not Started (2026-11-25)

The user approved the proposed correlated-EWC extension and requested only
plan authoring in this turn. See [Phase 3 Fix 5A](plan19.md#plan19-phase3-fix5a).
**Do not implement or execute until the user instructs Sol to proceed.** Sol
owns all post-planning implementation, acceptance, calibration and execution;
no return to Astra is required. Fix 5 remains complete and immutable.

The new scope reuses its initialized model/data and four diagonal TD/FD
assessment trajectories. Prefer EWC rank 64, with 32 as a documented resource
fallback, paired under TD replay and TD+FD. Rebuild the wider initial Fisher
from the same 515 training records; do not widen an already truncated factor
or continue from trained diagonal endpoints. Keep the frozen heads-only
architecture and A-only 1,024-interval law. Two positive-rank development paths
and expanded eight-layout endpoint panels precede four new assessment paths
on the original two seeds. At most one extra development correction is allowed
within the 16-hour incremental ceiling (11--14-hour base forecast, including
implementation). Retention, numerical checks, exact reuse contracts and
exploratory interpretation are detailed in the amendment.

Use a separate versioned extension runner/directory with `--resume`, source
receipts and a new chronological notebook section. The old continuation API
rejects completed parents; do not mark the old campaign incomplete. The
current notebook has not been changed for this planning request. No experiment,
implementation or profiling was started.

## Reporting Review: EWC Rank (2026-11-25)

Fix 5 remains complete; no new experimental run was started. User requested
a richer interpretation of EWC rank before choosing the next navigation
condition. The notebook now has **EWC Rank: Development And Selection** near
the start of Fix 5, before fresh outcomes: four development paths, their
retention/acquisition curves, and the cached rank timing table. All previous
phase cells and immutable artifacts are preserved. Ninety-six reporting
tests pass, including development/confirmation separation and rank-cost
coverage; all 89 scientific hashes and the theory hash still match.

Rank zero was selected over rank ten by a tiny summed-return margin,
123.2639 versus 122.5493, from one seed and two evaluation episodes/environment.
All four methods/ranks had 2/2 initial-A and 0/2 moderate-A successes.
Ranks 3/5 had cached checks only; positive ranks had no fresh assessment or
separate retention refinement. This is not strong evidence against positive
rank. A CPU-only verified-checkpoint audit found that rank ten's correlated
factor covers seven actor and three critic directions: it preserves about
99.7--99.8% of actor trace but only 23.4--24.5% of critic trace in correlated
form at the two development endpoints. Residual diagonal retains the rest.
See Plan 19 Fix 5 section 19 for exact numbers, source unit IDs and the
proposal to retain a positive-rank FD condition in the next design. Do not
launch that proposed comparison without a new user request. Use the existing
explicit complete-cohort action extraction when refreshing the notebook.

## Current: Fix 5 Complete (2026-11-24)

**Do not resume or expand this completed scope.** All 28 units, all six fresh
trajectories and `v3/orchestration/COMPLETED` are sealed. The GPU worker exited
normally, unified exec session 99197 is closed, and no compute process remains.
Final cumulative charge is **19.024 active hours**, within the 20-hour cap;
this resumption added approximately 3.07 active hours. No next phase is
authorized. Older paused/running entries below are preserved history.

Final initial-A successes are 8/16 for each method (two replicas, eight shared
layouts each). Moderate-A successes: MC 2/16, TD replay 3/16, TD+FD 2/16.
Mean moderate-A raw returns: -8.5555, -2.0683, -8.5451 respectively. FD-minus-TD
paired mean gaps: -6.4768 raw return, -6.25 pp success. No demonstrated FD
success advantage, equivalence, significance or sample savings; only two
paired replicas. Mean paired FD/TD whole-path active-time ratio is 1.01847.

The notebook includes final paired tables, corrected post-fit EWC, 14 valid
video links and all-six-path action diagnostics. A new immutable derived
analysis is `head-awac-fix5-v3-action-diagnostics-complete-v2`, beside v3;
earlier partial v1/v2 analyses remain untouched. It recovers 147 complete
late-window command histories of 510 training episodes. FD's second replica
has 16 turns / 27 recovered episodes, versus zero / 25 in the first; do not
generalize the earlier no-turn observation. The full ramp cannot be recovered.

For a reporting-only refresh, use the explicit complete-cohort extraction:

```python
from pathlib import Path
from numerical_experiment.picar_head_awac.report import build_notebook
root = Path("cache/numerical_experiment/picar/phase3/head-awac-fix5-v3")
build_notebook(
    root,
    Path("numerical_experiment/picar/plan19_results.ipynb"),
    action_report=root.with_name(root.name + "-action-diagnostics-complete-v2"),
)
```

All **202 focused tests** pass. Verified 29 completion seals and all 58
final-file checksums, finite/exact-anchor/nonnegative-residual/count integrity
of the two newly completed learner checkpoints, all 89 frozen numerical hashes
and the unchanged theory notebook. The only restart correction was raising
the reporting aggregate JSON limit from 64 to a bounded 96 MiB; full scope
uses about 73 MiB. Preserve its traceback in resume2.log and the successful
resume3.log, and keep v2/v3 roots for provenance. The numerical learner,
experimental settings and selection were not changed.

## Current: Final Fresh FD Path Remaining (2026-11-24)

Seed 199102 TD replay is sealed: 1,025 actual intervals, 3,700 accepted
fits, 4/8 initial-A successes (mean raw return 30.3063), and 2/8 moderate-A
successes (4.4745). There are now 27/28 sealed units and five/six fresh paths.
The runner then stopped on a reporting-only scalar-JSON size guard: completed
summaries reached 65.90 MiB, above the old 64 MiB aggregate cap. Scientific
artifacts were preserved and all 89 numerical hashes still match. No new FD
path was started before this stop. Cumulative charge is about 17.317 hours.

The report bound is now a finite 96 MiB, accommodating the approximately
73 MiB expected for the complete planned scope, with a new aggregate-bound
regression test. All 100 report/action tests pass and the notebook rebuilds.
Numerical code, settings and scope are unchanged. Resume only the remaining
seed 199102 FD path under the same 20-hour cumulative cap; no additional
allocation is needed. Preserve `resume2.log` with its reporting traceback.
The current invocation uses `head-awac-fix5-v3-resume3.log`, unified exec
session **99197**. The final FD unit is `trajectory-a6b55f82374c`; its first
verified progress is 24 incoming intervals / 60 accepted fits, label stage,
at about 17.3705 cumulative active hours. Inspect live process and progress
before launching a duplicate. Session 30061 has exited. Report tests now
include explicit selection of a new immutable action-analysis directory
(101 report/action tests pass), so final six-path diagnostics can be refreshed
without overwriting the earlier four-path analysis.

## Current: Finishing Existing Fix 5 Scope (2026-11-24)

The user explicitly requested resumption with a whole work day available.
This continuation allocates **20 cumulative active hours**, announced in the
reply, to finish the existing remaining scope (about three active hours).
The old 16-hour budget-pause entries below are historical. Do not add replicas,
change scientific settings, or start another phase. All 89 scientific source
hashes and the theory notebook match; CUDA tensor execution succeeds on the
RTX 4070. No other GPU compute worker was present before launch.

Recovery passed for seed 199102 TD replay, `trajectory-fe9d97340450`: 316
incoming intervals, 1,080 accepted fits, 3,240 inner steps, replay 256, and 14
unique retirements. Learner/target/moments/anchor are finite, accepted-anchor
equality and archive residuals pass, and the completed episode awaiting labels
is preserved. Resume that episode's labels, not a replacement episode. Then
finish seed 199102 TD+FD; four earlier fresh trajectories remain immutable.

Launcher: `numerical_experiment.picar_head_resume --resume --clear-stop
--max-hours 20`; fresh log `head-awac-fix5-v3-resume2.log` beside the v3 root.
Unified exec session **30061** is the current monitoring handle; it is not a
guarantee of process survival. Startup has restored CUDA Qwen and is validating
sealed units normally. Check current progress rather than trusting this note
after another interruption.
Keep previous logs and both v2/v3 roots. GPU commands require sandbox escalation.
Check process/progress before any duplicate launch. For a new user halt, create
v3/STOP and await saved exit. The corrected EWC panel and HTML video index are
rebuilt by the report module. The current action diagnostic remains a clearly
labeled four-trajectory late-window analysis until a new immutable extraction
is produced for all six completed paths; never overwrite its completed data.

## Current: Fix 5 Budget-Paused; Additional Allocation Required (2026-11-23)

**Turning diagnostic (2026-11-24):** added `Turning During The Curriculum`
below the video index, with mean commanded steering bouts per episode and
mean absolute commanded steering while commanding motion. Definition: >5 deg
steering, |drive| >.04 m/s, contiguous same-sign commands count once. Values
are episode means within progress bins followed by equal replica means;
they describe exploratory training, not greedy evaluation or measured yaw.
Full action histories were NOT retained in completed summaries. An explicit
CPU-only extractor, `numerical_experiment.picar_head_action_report`, verified
current checkpoint seals and recovered the final replay windows into a
separate immutable `head-awac-fix5-v3-action-diagnostics-v2` sibling directory.
The notebook reads only that derived scalar JSON, never checkpoints. Earlier
histories are unavailable; the graph shades that gap, and the coverage table
lists the included replicas/episodes. Future fresh replicas will require a
new versioned extraction; do not mutate this completed analysis.

V2 includes 94 complete command histories: MC/199101 23 (2 turns), MC/199102
20 (14 turns), TD/199101 26 (8 turns), FD/199101 25 (0 turns). Earliest usable
episode starts at 753/1024; sigma covers only .5--.5169, not the full ramp.
Do not infer full-ramp behavior or general absence of FD steering from these
late, thresholded counts. The companion angle panel includes smaller turns.
The preliminary v1 analysis used observation-time control readouts, which
become neutral on episode termination. It is preserved but superseded; V2
maps saved seven reference logits through each episode's recorded calibration
and requires every post-startup command. Neither analysis ran any new episode,
reward scoring, model fitting, or GPU work. Scientific sources/settings and
the exhausted-budget pause remain unchanged.

**EWC/video reporting correction (2026-11-24):** the old `ewc` series sampled
the start of every accepted fit, always exactly at the anchor. Its entire
zero trajectory was therefore uninformative, not just its initial point.
The grid now plots saved `post_step_ewc` as `ewc after fit`, evaluated against
the fit's original anchor. All 15,228 completed fresh fit records have positive
post-fit penalties and proposal differences; inner steps two/three also have
positive EWC. Missing post-fit values are not replaced with first-step zeros.
This is archive-wide displacement energy, not a newly retired observation's
loss, accumulated memory size, or proof of STM-to-LTM transfer. The glossary
now explains the measurement times. The recording taxonomy is an HTML code
output with source hidden, not a Markdown cell that double-click enters into
edit mode. It remains pre-rendered and refreshable using only scalar metadata.
All 103 focused report/learner tests pass. No scientific code, settings or
artifacts changed, and the budget pause remains in force.

**Reporting follow-up (2026-11-24):** the nine definitions previously lived
inside a rich code-cell output. They now occupy a real Markdown cell titled
`Training Diagnostic Headers`, immediately after the training grid. Reporting
is split into prediction, training and archive cells. `Episode Recordings`
follows the success figure, with collapsible condition/environment/win-loss
groups, shared initialization deduplicated, and explicit recording coverage.
All ten linked clips exist. Only preselected initial/final episodes were
recorded; moderate-A wins and all midpoint episodes have no saved videos.
The outcome/training cohort is fresh selected-rank-zero; the archive section
also includes earlier rank-ten initialization/geometry diagnostics, now
explicitly labeled. Rank-zero EWC is diagonal, not absent. All 88 reporting
tests pass; all 89 frozen source hashes and the theory notebook match. No
scientific artifacts or settings changed. The exhausted-budget pause remains.

**Reporting-only clarification (2026-11-24):** added nine diagnostic-header
definitions immediately below the training-fit grid, through the report
builder so refreshes preserve them. All 82 reporting tests pass. No numerical
code, artifact, settings or allocation changed, and compute was not resumed.
The green moderate-A success curve covers three identical method means, not
missing runs. Completed online training episode counts are 76 (MC/199101),
83 (TD/199101), 81 (FD/199101), and 84 (MC/199102), separate from initialization
and evaluation episodes. The budget-pause instructions below remain current.

**No GPU worker is running. Do not restart under the exhausted 16-hour
allocation.** This invocation reached the approved cumulative active limit
and exited through the normal saved-checkpoint path, with the expected
`TimeoutError: Fix 5 active limit reached with closeout reserve`. It charged
**15.950324 active hours**, retaining the three-minute closeout reserve.
Inactive pause time was excluded. The earlier 20-hour proposal is still
unapproved; a plain resume request must not silently enlarge this budget.

The canonical v3 campaign has **26 of 28 units sealed / four of six fresh
trajectories complete**. Seed 199101 is complete for all three methods;
seed 199102 MC replay is also complete. The current incomplete unit is:

- `units/trajectory-fe9d97340450`, seed 199102, TD replay, EWC rank zero.
- **316 acquired intervals / 1,080 accepted fits / 3,240 inner steps**.
- Stage `label`, cursor zero, round zero. The current episode is complete;
  resume remaining labeling before fitting or starting another episode.
- Replay 256, ready queue zero, 14 unique retirements. All numerical source
  hashes (89) match; finite learner/target/moments, accepted-anchor equality,
  archive residuals and retirement/fit/step counters pass recovery checks.

Remaining scope: finish this TD trajectory and its final panels, then run
seed 199102 TD+FD. Expected additional active compute is **about three
hours** (roughly 2.7--3.3), implying around 19 cumulative hours. A 20-hour
allocation would provide contingency, but requires explicit approval. No
fresh paired conclusion or sample-savings claim is warranted while the
approved scope is incomplete. First-replica success counts are identical
across methods (4/8 initial A, 1/8 moderate A). Second-replica MC replay also
has 4/8 and 1/8; this does not establish method equivalence.

Notebook refreshed after exit. All scientific settings and source files are
unchanged. Keep both v2 and v3 for recovery. Last log:
`cache/numerical_experiment/picar/phase3/head-awac-fix5-v3-resume1.log`.
Unified exec session 11672 has exited. There is no user STOP request here:
the reason is budget exhaustion. Preserve this log on the next invocation.

**Only after an explicit increased-allocation approval**, resume using the
same launcher, e.g. `--resume --max-hours 20` if 20 total hours is approved.
It restores recorded lineage and paths automatically; do not change the
scientific configuration, reset charged time, or replay completed evidence.
CUDA needs an escalated Python tool command in this sandbox. No tmux is
required unless detached execution is requested. Older milestones below
remain preserved history, not instructions to keep running at 16 hours.

## Milestone: First Fresh Three-Method Replica Sealed (2026-11-23)

V3 has 25 sealed units. Seed 199101 is complete for MC replay, TD replay,
and TD+FD; seed 199102 MC replay is active. All three completed methods have
initial-A success 4/8 and moderate-A success 1/8. Final mean raw returns:

| Method | Initial A | Moderate A | Full-Path Active Hours |
| --- | ---: | ---: | ---: |
| MC replay | 29.7900 | -8.4665 | 1.6824 |
| TD replay | 29.9039 | -8.6110 | 1.6648 |
| TD+FD | 30.1099 | -9.2551 | 1.6864 |

This is **one completed fresh replica**, descriptive only: no demonstrated
success-rate advantage, no equivalence claim, and no sample-savings estimate.
The approved scope is incomplete and final paired tables remain completion
gated. The latest check is 14.413 charged hours with the second MC path at
397 intervals. Continue session 11672 under the unchanged **16-hour cap**;
expect an honest checkpointed stop before all remaining paths finish. The
20-hour proposal is still unapproved. The resume entry below supplies paths
and halt instructions; this milestone does not authorize a cap increase.

## Current: Fix 5 Resumed From Verified Fresh-FD Checkpoint (2026-11-23)

The user requested resumption. The pause below is historical, not an
instruction to remain stopped. Recovery checks pass: all 89 numerical source
hashes match, learner/target/moments are finite, the accepted anchor is exact,
archive residuals are nonnegative, and retirement/fit/step counts agree.
Continue the saved 796-interval / 2,896-fit seed-199101 FD checkpoint,
including the completed episode awaiting remaining labeling. No numerical
settings or scientific code changed.

Invocation: `numerical_experiment.picar_head_resume --resume --clear-stop
--max-hours 16`. The new log is
`cache/numerical_experiment/picar/phase3/head-awac-fix5-v3-resume1.log`, and
unified exec session 11672 is the monitoring handle. Preserve the older log.
The approved cumulative cap remains **16 hours**, with about **2.62 hours**
left at restart; inactive pause time is not charged. Finishing all outstanding
scope still needs roughly 5--6 active hours. The earlier 20-hour extension
request is not treated as approved. Stop/checkpoint honestly at the current
cap if no approval arrives. Check live v3/progress.json and the GPU before
launching any duplicate worker. To honor a new halt, touch v3/STOP and await
the normal checkpointed exit, then refresh the notebook and prepend notes.

## Current: Fix 5 Cleanly Paused At User Request (2026-11-23)

**Do not resume until requested.** The user needs the node. V3 acknowledged
STOP through its normal checkpoint path and exited with the expected
`InterruptedError: Fix 5 saved`. No experiment GPU process remains; no forced
termination was used. The STOP marker is deliberately retained. The notebook
was refreshed after exit. All earlier "Current" entries below are history.

Authoritative campaign:
`cache/numerical_experiment/picar/phase3/head-awac-fix5-v3`.
There are **24 sealed units of 28 planned**, including all development,
retention calibration, selection, shared fresh initialization, and the first
replica's MC-replay and TD-replay paths. The first fresh TD+FD path is saved:

- Unit `units/trajectory-4ca46ea0e2ad`; seed 199101, rank zero, C=256,
  b=64, four rounds, three inner steps, FD strength 12.1429519653, ridge .1.
- **796 acquired intervals / 2,896 accepted fits / 8,688 inner steps**.
- Stage `label`, cursor zero; the current episode is complete and preserved.
  Resume its remaining reward/feature labeling rather than replacing it.
- Replay 256, ready queue zero, 468 unique retirements. Parameters, targets,
  optimizer moments and anchor are finite; accepted-center equality, archive
  residual nonnegativity, unique retirements and fit/step counts all pass.
- All **89 frozen source hashes match**. The theory notebook is unchanged.
- **13.379307 cumulative active hours** charged, including old profiles and
  invocations exactly once. The approved cap remains **16 hours**, leaving
  about **2.62 active hours**. The 20-hour proposal is still unapproved.

Remaining full scope: finish this FD path and its final evaluation, then all
three seed-199102 fresh paths. That is approximately **5--6 further active
hours** at observed costs, so the unchanged cap will not cover everything.
Resume within the existing allocation and checkpoint any unfinished work;
only increase the cap after explicit approval. Unit counts are not
time-weighted progress. No fresh FD efficacy or sample-savings claim exists.

Upon a later user resume, from the checkout root:

```bash
~/.venv/bin/python -u -m numerical_experiment.picar_head_resume \
  --resume --clear-stop --max-hours 16
```

The launcher defaults to v3 and restores v2 lineage and model overrides from
ignored configurations. Keep **both v2 and v3** for recovery. The v3 run log
is `head-awac-fix5-v3-run.log`; choose a new filename for the next invocation.
Old unified exec session 27164 has exited and must not be reused. CUDA needs
an escalated Python tool command in this sandbox, not a driver repair. No
tmux is required unless detached execution is explicitly requested. Before
restarting, check that no worker has already resumed. The numerical sources
remain frozen; report/docs/tests and the standalone launcher are excluded.

## Current: Fix 5 Development Complete; Fresh Assessment Starting (2026-11-23)

V3 is running normally in unified exec session 27164, log
`cache/numerical_experiment/picar/phase3/head-awac-fix5-v3-run.log`. At the
latest milestone, 21 units are sealed and 8.858 cumulative active hours are
charged. All four full rank-by-FD paths and the extra retention-calibration
path are complete; selection is sealed. Common rank is **zero**; C=256,
b=64, four rounds, three inner steps, learning rate .001, advantage
temperature 1, critic variance 16, exploration SD 2, ridge .1. Selected FD
strength is 12.1429519653 with ridge .1. Development initial-A raw-return gap
is +0.1968, within the five-unit calibration tolerance, not evidence of
statistical equivalence. Rank scores are 123.2639 (zero) and 122.5493 (ten).

The shared fresh initial evaluation is active. Next are six 1,024-interval
fresh paths: seeds 199101 and 199102, each MC replay, TD replay, TD+FD. Final
panels have eight episodes per environment. Completed development endpoint
panels all retain initial-A success (2/2) and have moderate-A success 0/2;
do not present the tiny development return differences as a confirmed win.
The approved cap remains **16 hours**, not the pending 20-hour proposal.
The remaining compute-heavy scope may not fit: stop/checkpoint honestly at
the hard cap rather than quietly enlarging it. Progress is in v3 and the
notebook; earlier "Current" headings below remain preserved history.

## Current: Fix 5 Orchestration Continuation (2026-11-23)

The user requested resumption. The earlier worker did not survive the
interruption; there is no active GPU writer. V2's latest mirror records
936 acquired intervals / 3,376 fits in rank-10 TD+FD, the fourth full
development path, with 18 sealed units and about 7.05 charged active hours.
Canonical checkpoint integrity is checked before continuation.

An orchestration-only correction now continues in `head-awac-fix5-v3`.
It imports verified exact checkpoints and sealed results without mutating
v2, inherits prior charge once, and avoids the old guard's double pricing of
completed work. `continuation.py` validates all other numerical source
hashes and full experimental identity. The numerical learner, likelihood,
archive, features, simulation, curriculum, and selection rules are unchanged.
The source changes are limited to campaign bookkeeping, the output default,
and this explicit continuation support. Keep v2 and v3 for recovery.

The approved limit is still **16 cumulative active hours**. The 20-hour
request in the historical entry below remains pending. No new arms, physical
motion, or B curriculum are authorized. The current invocation will use
`--continue-from cache/numerical_experiment/picar/phase3/head-awac-fix5-v2
--resume --clear-stop --max-hours 16` and preserve older logs. Later resumes
omit `--continue-from`; the launcher restores it from v3's config. To stop,
touch v3/STOP, wait for the worker to release CUDA, then refresh the notebook.

Acceptance passed: **180 focused tests**, including exact next-update
continuation equivalence. The canonical v2 child was actually at 940 acquired
intervals / 3,388 fits (the parent mirror lagged by four intervals). Recovery
audit is saved as `head-awac-fix5-v2-recovery-audit.json` next to the roots.
The v3 GPU worker is now progressing beyond that checkpoint: the first check
shows 982 intervals / 3,518 fits, 18 sealed units and 7.158 cumulative charged
hours. Invocation log: `head-awac-fix5-v3-run.log`; unified exec session 27164
is only a monitoring handle, not a guarantee of process survival. Inspect
GPU/process state and v3/progress.json before launching a duplicate. Scientific
sources are frozen again (89 files); reporting/docs/tests remain editable.
Older "Current" headings below are preserved history, not the authoritative
run position. Remaining: finish rank-10 FD development, retention calibration,
selection, and six fresh assessment paths, stopping honestly at the approved
cap if necessary.

## Current: First Full Development Path Sealed; FD Running (2026-11-22)

The resumed rank-zero TD-replay control is complete and immutable:
`units/trajectory-2cc3fac3fc81`, 1,034 actual incoming intervals, 98 training
episodes, and **1.48218 active hours** across both invocations. Eight nonshared
evaluation episodes contributed 98 additional scored intervals. Fitting took
38.79 seconds and reward scoring 1,649.13 seconds; the remainder includes
collection, frozen-feature extraction/re-encoding, storage and reporting and
must not be assigned to one unmeasured component. Initial-A endpoint success
is 2/2, moderate-A is 0/2. This is development evidence, not the FD contrast.

The paired rank-zero FD path has started at
`units/trajectory-73c3f6817013`. Sixteen units are sealed. Scientific code,
initialization, curriculum, replay recipe and sample accounting are unchanged.
The runner session remains on the **approved 16-hour cumulative cap**.

The first full path shows the short pilot underestimated long-path cost.
Extrapolating its duration across the ten remaining paths gives roughly
17.7 cumulative hours even before the larger fresh panels and extra FD work.
A revised practical forecast is **18--20 cumulative active hours**. The user
has been asked whether to approve 20 hours or retain 16 and checkpoint
unfinished work. **That reply is pending; 20 hours is not authorized yet.**
The current run continues under 16 while awaiting the answer; no scope or
scientific settings have been altered. Existing pilot forecast artifacts are
preserved, not rewritten to hide the revision.

If a larger cap is approved, the running process captures its cap at startup;
record the decision and use a clean checkpoint/restart to adopt it. Do not
merely edit runtime_budget.json and assume the live process reads it. See the
long-stage admission caution below if a later restart conservatively prices
already-completed paths again.

## Current: Fix 5 Resumed After Verified Pause (2026-11-22)

The user requested resumption. CUDA and recovery checks passed: all 88
scientific source hashes match, parameters/targets/moments are finite,
accepted-center equality and archive residual nonnegativity hold, retirement
IDs are unique, and accepted-fit/inner-step counts agree. Continue the saved
562-interval / 1,972-fit checkpoint, including its completed episode awaiting
labels, under the unchanged **16-hour cumulative cap**. The inactive pause is
not charged. This invocation uses `--resume --clear-stop --max-hours 16` and
logs to `cache/numerical_experiment/picar/phase3/head-awac-fix5-v2-resume1.log`;
the earlier log is preserved. The pause entry below remains the recovery
snapshot, not an instruction to stay paused after this request.

## Current: Fix 5 Cleanly Paused At User Request (2026-11-22)

**Do not resume until requested.** The user needs the node. A STOP request
was acknowledged through the normal checkpoint path; the launcher exited
with the expected `InterruptedError: Fix 5 saved`. No experiment GPU process
remains. The STOP marker is deliberately retained. The notebook was refreshed
with paused progress. No forced process termination was used.

Current campaign is `cache/numerical_experiment/picar/phase3/head-awac-fix5-v2`.
Fifteen units are sealed, including all four short resource/likelihood paths.
The first full development path is incomplete:

- Unit: `units/trajectory-2cc3fac3fc81`; TD replay, diagonal EWC (rank zero),
  seed 199301, nominal total 1,024 incoming intervals.
- Saved **562 acquired intervals / 1,972 accepted fits / 5,916 inner steps**.
- Stage `label`: the current episode is complete and saved; its labeling
  cursor is zero. Resume labels that episode, then continues fitting. Do not
  discard it or start another episode to replace it.
- Replay has 256 records, no ready fitting records, round zero, and 237 unique
  retired IDs. Learner/target/moments/anchor are finite; accepted-center
  equality, archive residual nonnegativity, unique retirement IDs and fit/step
  counters passed recovery checks. All 88 scientific source hashes match.
- Charged time is **7,455.665 seconds / 2.071 active hours**, including profiling
  and prior invocations. The approved cumulative ceiling remains **16 hours**;
  inactive time must not be charged.

Resume from the project root, using the recorded paths:

```bash
~/.venv/bin/python -u -m numerical_experiment.picar_head_resume \
  --resume --clear-stop --max-hours 16
```

CUDA needs an escalated Python tool command in this sandbox; no driver repair
is indicated. No tmux is required unless detached execution is requested.
The last invocation log is
`cache/numerical_experiment/picar/phase3/head-awac-fix5-v2-run.log`; preserve it
by choosing another log filename on the next invocation.

Selected development recipe: C=256, b=64, four rounds, three steps,
temperature=1, critic variance=16, exploration SD=2, learning rate=.001.
The recalibrated FD coefficient is 12.14295 at relative initial force .3.
The first full rank-zero control's midpoint panels retain initial-A success
(2/2) but not moderate-A success (0/2); this is incomplete development evidence,
not a treatment result. Remaining scope: finish that path, the other three
paired rank/FD development paths, one retention-calibration path, select the
common rank/recipes, then all six fresh assessment paths and closeout.

Reporting-only additions now provide strict confirmation endpoint pairing,
descriptive non-CI ranges, budget-matched active-time ratios and an
artifact-grounded final conclusion. All **174 focused unit tests passed**.
The running interpreter had cached an earlier reporter, so the next clean
invocation/final manual refresh should use the updated report module. These
edits do not change numerical identity or completed evidence.

**Known orchestration caution for later restarts:** the existing admission
guard at `campaign.py`'s long-stage entry prices the entire long scope again,
even when some long paths are already complete. It remains within 16 hours at
this saved position, but a later restart could be refused conservatively.
If encountered, implement/test a separately versioned orchestration correction
that prices only remaining work and preserves existing checkpoints; do not
bypass the 16-hour cap, change scientific settings or edit frozen v2 sources
in place. The actual checkpoint/STOP machinery is functioning correctly.

## Current: Fix 5 Sixteen-Hour Allocation Approved (2026-11-22)

The user approved **up to 16 cumulative active compute hours for the full
Fix 5 scope**, including the 0.375 hours already charged. The pending-budget
note below is historical. Resume the verified v2 identity with the standalone
launcher command below and `--max-hours 16`; this changes only the compute
allocation, not the frozen scientific settings. Continue development,
retention calibration, the three-learner/two-stream fresh assessment, and
closeout within that cap. No physical run, B curriculum or later phase is
authorized. Keep notebook progress current and retain immutable artifacts.

## Current: Fix 5 Preflight Complete; Long Run Awaits Budget Choice (2026-11-22)

The older opening below records the first pilot, not a currently running job.
Implementation and the bounded GPU/resource pilot are complete. No long
development or fresh-assessment trajectory is running. All **141 unit tests**
pass, including the final reporting-only additions; rerun the six
`test/unit/test_picar_head_awac_*.py` modules after any further edits.

Current identity is
`cache/numerical_experiment/picar/phase3/head-awac-fix5-v2`, status
`profile_complete`, seven sealed units, charged time **1,349.244 seconds /
0.375 active hours**, including the first pilot exactly once. Preserve v1's
sealed evidence. The corrected orchestration source fingerprint contains 88
files and matches the current scientific code. Do not change those files and
then resume v2; a numerical change requires another versioned identity.
Reporting, tests, this note, and the standalone launcher are outside that
scientific fingerprint.

The first forecast double-counted evaluation overhead by dividing all pilot
time by training observations alone. Correct component accounting uses 279
training/evaluation scored intervals: **3.304 seconds per scored interval**.
The revised central estimate is approximately 13 more active hours, with a
wide pilot-derived range of 8.5--17.6 hours. Allowing contingency, the assistant
asked whether the user approves a **16-hour cumulative cap**, or prefers the
existing 13-hour cap with reduced evaluation scope. **That reply is pending;
16 hours is not yet authorized.** Do not bypass the long-run budget guard.

After approval of the revised allocation, resume from the project root:

```bash
~/.venv/bin/python -u -m numerical_experiment.picar_head_resume \
  --resume --max-hours 16
```

Without an approved change, the recorded/default limit remains 13 hours.
The launcher restores the optional model override and source/reuse paths from
ignored configurations; no personal model paths belong in public notes.
Use `--clear-stop` only to acknowledge an intentional STOP. CUDA works in an
escalated Python command, not in this restricted sandbox. The GPU is currently
idle. No tmux session is required for this local execution.

Corrections made before freezing v2: CPU head fitting / CUDA frozen encoder
and scorer; factorial cached rank-by-FD timing with repeated fits and measured
retirement; episode-completion-safe milestone resumption; actual versus
nominal acquisition counts; resumed-unit time accounting; complete numerical
dependency fingerprints; shared initial behavioral panels with explicit
provenance; and a four-recipe short resource/likelihood survey. Initialization
features, fitted heads and base equal-weight Fisher were reused only after
checking compatible sealed units. Report rendering remains JSON-only and
preserves older notebook cells. There is no efficacy result from the resource
pilot and no sample-savings claim yet.

## Current: Fix 5 Execution Authorized And Resource Pilot Started (2026-11-22)

The user authorized execution of the full new subphase. The design-only
restrictions in older entries below are historical. Code is
`numerical_experiment/picar_head_awac`; run with `~/.venv/bin/python -m
numerical_experiment.picar_head_awac --resume` and the same output/model
arguments recorded in the campaign config. `--clear-stop` acknowledges an
intentional prior STOP. Never resume completed Fix 4.

Current campaign: `cache/numerical_experiment/picar/phase3/head-awac-fix5-v1`.
It is initially running `--stage profile` to establish end-to-end costs before
longer development and assessment; then continue the same identity with
`--resume --stage all`. Active compute is capped at 13 hours. The explicit
model override is in the ignored orchestration configuration; do not put its
personal path into source-controlled notes. Defaults remain pinned downloads.
CUDA is unavailable inside the restricted sandbox but works in escalated
commands; no host driver repair is needed. Use the user's venv.

CPU likelihood/archive/learner tests pass, including rollback and exact RNG
recovery. The report is appended chronologically to the same Plan 19 notebook,
with current progress near the top. Preserve accepted conditioned-model and
signed-square decisions below. No physical motion or later phase is authorized.

Implementation checkpoint: `--stage profile` is active and must finish or be
cleanly stopped before numerical source edits. Its source fingerprint is frozen.
All 580 initialization features, the head fit, 515-history equal-weight Fisher
and cached resource screen are sealed. New heads have 2,472 total parameters.
Cached three-step fits were roughly 20 ms without FD and 60 ms with FD, but
rank and FD are confounded in that first timing loop; do not infer isolated
rank overhead. Initial critic MSE fell from 34.7/28.45 train/validation to
30.13/27.49 at epoch 60; the best-validation checkpoint was selected, not an
assertion of exact solving or model correctness. Initial rank-10 archive has
trace 21.6766, correlated trace fraction .8948 and no material negative residual.
Gradient-based initial FD scale is 29.1393 for target relative force .3.

Before the long stage, review the resource forecast componentwise. The short
pilot has relatively heavy evaluation overhead, so multiplying its entire
duration by training intervals alone is overly conservative. Avoid repeating
identical initial-policy evaluations across learner conditions; sharing them
requires explicit provenance and honest contributing counts. Final panel sizes
were provisional pending timing. Inspect candidate rank selection and actual
temperature/critic-scale survey breadth before freezing the long run. Any
numerical correction must use a new immutable run identity/version, preserving
these sealed initialization assets where proven compatible. No in-place edits
of a frozen computational unit. Keep the initial 13-hour accounting explicit.

## Latest: Fix 5 Conditional Likelihood And Signed-Square Rewards Agreed (2026-11-22)

**Do not resume the old campaign or start a new experiment from this note.**
Fix 4 is complete: its orchestration `COMPLETED` marker is present, status is
`complete`, all four trajectories / two paired streams are sealed, and charged
time is 70,871.7245 seconds / 19.6866 hours. Its final notebook was refreshed on
2026-11-20. The older live-run and pause entries below are historical.

The user requested a new repair draft to protect the agreed design during
continued mathematical discussion, not implementation or GPU execution. They
called it Fix 4; preserve that completed identifier and use **Phase 3 Fix 5**.
The append-only section at the foot of `plan19.md` has explicit anchor
`plan19-phase3-fix5`; the end of the old Fix 4 section points to it.

Preserve these design decisions:
- AWAC with refreshed one-step Bellman targets, Gaussian action coordinates,
  small action-conditioned critics, and refreshed actor advantage weights.
- Use the explicit frozen-reference conditional likelihood in Fix 5 section 5
  for training data NLL, EWC Fisher and STM joint predictive KL. The user has
  accepted this practical contract; the self-consistent-model efficiency proof
  is deferred and is not an implementation gate.
- All three learners use signed-square rewards: raw stage reward is
  dt*(.01*q*abs(q)-.04) + b*abs(b), then divide by ten. Raw success/collision/
  timeout bonuses are +100/-25/-1; encoded bonuses are +10/-2.5/-.1.
  Keep the frozen six-example scorer unchanged. Calibrate advantage temperature
  and critic variance in encoded units; rebuild compatible heads and Fisher.
- Freeze Qwen/adapters, the input projector and LSTM/adapters after compatible
  initialization. Only output/action and critic heads are tunable; use head-only
  rank-one STM. The user now requests LTM EWC ranks 0, 3, 5, 10 using
  low-rank-plus-diagonal representations; admission remains eviction-only.
- Memoize the exact frozen history representation; history trimming, language,
  controls, time and encoder identity must invalidate incompatible cache entries.
- A-only appearance/steering, with modest continuous barrier-difficulty change,
  not a return to the reliably blocked B endpoint. No LFU/adaptive pi/physical run.
- Broader development-only replay/optimization/rank survey, then FD/ridge retention
  calibration and fresh assessment with settings frozen. Development may learn
  from the entire new A curriculum; it does not mean old-data-only calibration.
- The draft proposes MC-Replay, TD-Replay and TD-FD controls, matched episode-end
  admission, a 1,024-interval moderate-A path, two fresh paired replicas, and a
  roughly 5--13-hour compute forecast after implementation. These specifics are
  reviewable proposals, not authorized numerical settings or measured timings.
- Keep the notebook concise and chronological, with live progress near the top,
  held-out observed rewards/losses, replay age/reuse and update-time diagnostics,
  top-down videos, immutable units and tested `--resume` semantics.

**Theory is consolidated into one local framework.** Fix 5 sections 1--4
define one conditional likelihood, its Fisher and efficient local estimate,
an exact Gaussian Bellman example, and a sufficient score-equation criterion
for a numerical solver to inherit MLE efficiency. The user's goal is local
data-use efficiency, not global trajectory-wide MLE efficiency. The lengthy
sequence of alternative formulations has been replaced. Section 5 is now the
accepted operational contract, not an unresolved choice: differentiate only
candidate parameters in the normalized conditional working likelihood.
Hold the reference, targets and realized per-transition advantage weight fixed
through every inner fit, Fisher integration and both FD endpoints. Do not
recompute a weight from a newly sampled model action. The working actor uses
covariance Gamma/w, distinct from the executed policy's Gamma. Integrate the
critic part of the joint KL over the source working actor, preserving its
candidate-parameter dependence when differentiating the FD objective.
The twin-disagreement regularizer is outside data NLL/Fisher. EWC admits the
LTM block only on retirement. The MC control has the same conditional family
with encoded observed return as response and continuation offset zero.
Refresh references only between local fits; retain snapshot identities and
RNG state across resume. Do not implement total continuation derivatives or
claim the abstract result proves this sequence achieves MLE efficiency.
All theory remains in `plan19.md`; the mathematical overview is unchanged.

**Low-rank plan:** prefer incremental thin SVD of old factor plus weighted
fresh Fisher columns, returning discarded diagonal mass to the residual.
Preserve the full represented diagonal/trace. Reuse `src/representations.py`
quadratics/Woodbury solves; no production dense reconstruction. This is not
Plan 18's exact dense recompression: old discarded correlations are lost.
Profile small Gram versus thin SVD/QR, audit compression, and retain wider
sketch/Frequent Directions/Lanczos as recorded fallbacks. Track the spectrum
of L^T L (nonzero LL^T spectrum), trace share, residual/PSD integrity, operator
and solve errors, timing and bytes. Distinguish EWC rank from STM LoRA rank.
The main fresh TD-FD versus TD-Replay contrast shares a development-selected
EWC rank; a small development rank comparison checks zero versus a shortlisted
positive rank under both methods. No four-rank full online factorial is
authorized. Reprice this survey in the resource pilot; the 5--13 h forecast
is still provisional. No implementation or GPU execution has begun.

## Latest: User Authorized Detached Fix 4 Completion (2026-11-20)

The user requested the remaining experiment run in `tmux` so discussion of
the next repair can proceed concurrently. Restarted the existing campaign in
`plan19-fix4` with `--resume --clear-stop` and its recorded optional model
override. CUDA, the 1,027-capture / 938-event checkpoint, finite parameters and
Fisher, accepted-center equality, solver counts, retirement ledger, all 102
frozen numerical source hashes and unchanged theory passed preflight.
The recovery ledger starts from 13.1649 h against the same 28 h ceiling;
approximately 544 GB was free. No scientific settings changed.

Let the runner finish seed 198102 FD, then its matched control, audit/seal
the campaign and refresh the notebook automatically. There is no automatic
Phase 4 or physical operation. Status and checkpoint-boundary STOP commands
remain available below. New buffer/capacity designs are discussion only and
must not alter this frozen run. The pause record below is historical.

Architecture clarification from the saved parameter inventory: the input
projection is 2,053 -> 64 (2,048 Qwen channels plus four executed controls and
elapsed time), not the backbone's visual projector. A single 64-input /
64-hidden LSTM cell has 33,280 dense LTM coordinates plus 640 rank-one STM
coordinates, total 33,920 excluding the separate input/output maps. Total
STM is 55,021, of which 51,968 belongs to the final transformer block.
Replay capacity is eight transitions with one replay draw per new fitting
event, three steps on that selected pair. In the first sealed FD trajectory,
626/1,781 fitted histories (35.15%) were never selected for replay afterward;
they were still initially fitted and admitted to EWC upon retirement.

## Latest: Paused For User Interim Review (2026-11-20)

**Do not resume until requested.** The user interrupted the monitoring turn
and requested an interim review. On inspection no tmux server or experiment
GPU process remained; the parent heartbeat was stale, not a current running
status. A STOP marker was placed to preserve the requested pause. Do not
describe this absence as an acknowledged clean runner stop. No numerical
traceback explains the earlier disappearance in the saved log.

The third main trajectory (seed 198102 / FD),
`units/trajectory-ddc969b05575`, has a verified committed checkpoint at
**1,027 observations / 938 accepted events / 2,814 optimizer steps**, in
checkpoint evaluation near nominal 1,024. Targets 0, 448 and 768 are complete;
the 1,024 A panel was partially scored. Replay has eight eligible histories,
no pending labels or ready updates, and 1,445 retired histories including
initialization. Recovery seal, finite parameters and nonnegative Fisher,
accepted-center equality, event counts, all 102 frozen source hashes and the
unchanged theory passed the audit. The parent recovery charge is **13.1649 h**
including its conservative 60-second unclean-recovery reserve; the last
displayed heartbeat charge was 13.1482 h. Do not charge the inactive gap.

Two of four main trajectories are sealed; nominal acquired training workload
is 62.54% complete, with all setup/calibration done. Measured remaining FD
time plus one full control suggests about **7--9 additional active hours**
including closeout; the original 28 h cumulative ceiling remains unchanged.
No automatic Phase 4 or physical operation is authorized.

Interim artifact-only layout review of the completed seed-198101 pair:
final A has eight clear and four blocked layouts. FD succeeds on four clear
layouts and zero blocked layouts; control succeeds on none. Both B panels
have twelve blocked layouts and zero successes for both methods. This is
evidence of retained clear-path A behavior without demonstrated detour skill,
not established robotics sample savings. A/B labels denote fixed test
environments evaluated separately at every checkpoint, not segments of the
smooth training curriculum. Current Fix 4 uses linear rewards only and
diagonal-only LTM EWC in both learner conditions; signed-square results are
historical Fix 3. The first-step training plot is not held-out loss: it is
data-only new/replay NLL before each three-step fit, in 32-observation bins.
Whole-episode overshoots and the final bin center explain x=2,064.

## Latest: First Fix 4 Pair Sealed, Second Seed Running (2026-11-19)

Both seed-198101 trajectories are complete. FD at
`units/trajectory-a4860df2bfdb` captured 2,056 observations, accepted 1,781
events, recorded 5,226 FD evaluations and nonzero first-step EWC influence in
all events, with no pending updates or incomplete episode. Its active time
was 14,805.347 s / 4.1126 h versus control 5.0225 h. Final successes are FD
A 4/12, B-initial 0/12, B-final 0/12; control 0/12 in each environment.

One-pair budget-averaged fixed-reference joint NLL differences (FD minus
control) are A +.74465, B-initial -.55544, B-final -2.22989. No between-replica
CI is estimable from one pair, and reference NLL is not navigation or sample
savings. Retention accuracy and reference NLL do not tell the same story.
FD/control total-time ratio .81883 is policy/history dependent: fit time per
accepted event was about 1.647 s versus 1.583 s, while FD had shorter evaluation
rollouts and more collision-ended training episodes. Do not infer a cheaper
FD primitive from total time, or add overlapping component timers.

The campaign admitted seed 198102 and runs FD first at
`units/trajectory-ddc969b05575`, then its control, as frozen. Initial evaluation
is underway. Cumulative active charge was approximately 11.2 h / 28 h at this
milestone; consult committed progress for current values. The notebook is
refreshed from the two sealed main units. Continue Fix 4 only; earlier
milestones and pauses below are history, not a current stop request.

## Latest: First Fix 4 Control Sealed, FD Started (2026-11-19)

Main control seed 198101 is complete and immutable at
`units/trajectory-1b1d7fd79434`: 2,053 captures (five over nominal), 1,898
accepted events, 2,405 retired histories including initialization, zero FD
evaluations, and nonzero first-step EWC influence in all 1,898 events. Active
trajectory time is 18,081.021 s / 5.0225 h, inclusive of evaluations/scoring
and checkpointing; overlapping component timers must not be added.
All final A/B-initial/B-final panels have zero successes out of 12 each.
This is a completed control result, not an FD efficacy conclusion.

The same campaign automatically started the first positive-FD trajectory,
seed 198101, at `units/trajectory-a4860df2bfdb`, with strength
4498.478657338156 and ridge .1. Its initial evaluation is underway. The notebook
has been refreshed with the sealed control curves and provisional active
progress. There is not yet a complete paired result. Continue the authorized
four-trajectory Fix 4 campaign under the existing 28 h cumulative ceiling;
no Phase 4 or physical operation. Earlier pause counts below are history.

## Latest: Fix 4 Resumed From Final-B Hold (2026-11-19)

The user requested resumption after the second pause. Restarted the existing
campaign in detached `plan19-fix4` tmux with `--resume --clear-stop` and its
recorded optional model override. Preflight reverified the 1,787-capture /
1,636-event checkpoint seal, accepted-center equality, finite parameters and
nonnegative Fisher diagonal, retirement ledger, three-step counts, all 102
frozen numerical source hashes and unchanged theory. PyTorch CUDA passed on
the RTX 4070; approximately 545 GB was free. No numerical settings changed.

Continue the saved final-B hold, including the ten ready updates and five
pending-return intervals, then the final evaluation and remaining main runs.
The cumulative allowance starts from 5.7929 h charged out of 28 h, not zero.
Reuse sealed preparation/calibration. Monitor the notebook and committed
progress; stop after Fix 4 closeout, without Phase 4 or physical operation.
The pause entries below are historical, not current stop requests.

## Latest: Fix 4 Paused Again At User Request (2026-11-19)

**Stopped cleanly; wait for the next explicit resume request.** The STOP
marker is retained, `plan19-fix4` has exited, and the GPU has no experiment
compute process. The final `InterruptedError` in `runner.log` is the expected
checkpoint-boundary stop. No Phase 4 or physical motion is authorized.

The first main trajectory, **seed 198101 / Replay/EWC control**, is saved at
**1,787 captured training intervals / 1,636 accepted events / 4,908 optimizer
steps**, in the final-B hold (which starts at 1,664). It has 2,143 retired
histories including the 515-record initializer, 18 eligible histories, five
pending-return intervals and ten ready updates. An episode is in progress;
the simulator, recurrent history, learner, optimizer and RNG states are saved.
Do not discard or manually drain these queues during recovery.

Checkpoints 0, 448, 768, 1,024 and 1,664 have complete three-environment task
and fixed-reference evaluations. Actual acquisition boundaries are 0, 450,
771, 1,032 and 1,667. The final 2,048 evaluation remains to be run. Zero of
four main trajectories is sealed, so there is no complete FD/control pair.
At the latest panel the control has zero successes in all three environments;
these are interim control results, not a treatment conclusion.

Charged active compute is **20,854.472 seconds / 5.7929 h** against the same
28 h ceiling (22.2071 h remains). User pauses are excluded. Checkpoint seals,
finite parameters and nonnegative Fisher diagonal, accepted-center equality,
retirement ledger, three-step event counts, all 102 frozen numerical source
hashes and unchanged theory passed the post-exit audit. The canonical notebook
has been refreshed from scalar artifacts; no training was run by reporting.

On a later authorized resume, use the existing `run --resume --clear-stop`
command and the recorded optional model override, recreating detached tmux
session `plan19-fix4` if desired. Current unit:
`cache/numerical_experiment/picar/phase3/curriculum-fix4-v1/units/trajectory-1b1d7fd79434`.
Reuse all sealed preparation/calibration and the partial trajectory. Frozen FD
strength remains 4498.478657338156 / ridge .1, control FD=0 / ridge .1. Earlier
resumption and pause entries below are historical.

## Latest: Fix 4 Resumed After User Pause (2026-11-19)

The user requested resumption. The existing campaign was restarted in detached
`plan19-fix4` tmux with `--resume --clear-stop` and its recorded optional model
override, without changing the scientific sources or selected settings.
Preflight verified the sealed 517-capture / 463-event checkpoint, accepted
parameter center, finite/nonnegative diagonal Fisher, retirement accounting,
all 102 numerical source hashes and the unchanged theory notebook. Actual
PyTorch CUDA execution passed on the RTX 4070; approximately 546 GB was free.
The saved charge is 2.9522 h of the same 28 h ceiling, not a reset allowance.

Continue the four main trajectories and close out Fix 4 only. Completed
initialization, reference banks and calibration are reused. Preserve the
partial episode and pending labels; monitor scalar progress and notebook
updates. The pause record below is historical, not a current stop request.
No physical operation or automatic Phase 4 is authorized.

## Latest: User-Requested Fix 4 Pause (2026-11-19)

**Stopped cleanly; do not resume until requested.** The checkpoint-boundary
STOP was acknowledged, the `plan19-fix4` tmux runner exited, and NVIDIA reports
no experiment compute process. The STOP marker is intentionally retained.
The interruption traceback in `runner.log` is the expected stop acknowledgement,
not a failed numerical update. No Phase 4 or physical motion is authorized.

Saved first main trajectory: **seed 198101, Replay/EWC control**, 517 newly
captured training intervals out of nominal 2,048, still in the blocking ramp.
It has 463 accepted learning events / 1,389 optimizer steps; 970 retired
histories (including the 515-record initializer), eight eligible histories,
16 pending-return intervals, no ready updates, and an in-progress episode.
The simulator, recurrent history, learner/optimizer and RNG state are saved.
The initial and nominal-448 evaluations are complete (the latter at 450 actual
captures), including all three fixed-reference banks. Zero of four main
trajectories is sealed; shared preparation and calibration remain complete.
Charged active compute is **10,628.005 seconds / 2.9522 hours** of the approved
28-hour ceiling; this user pause is not compute time.

After runner exit, the trusted checkpoint load verified its recovery seal,
finite model parameters, unique/disjoint retirement ledger, accepted event and
three-step counts, and all 102 frozen numerical source hashes. The current
unit is `units/trajectory-1b1d7fd79434` under
`cache/numerical_experiment/picar/phase3/curriculum-fix4-v1`.
The canonical notebook was refreshed from saved scalar artifacts.

For a later authorized restart, first check status and GPU availability, then
use the existing `run --resume --clear-stop` command below with the same
optional model override recorded in `orchestration/config.json`. A detached
`plan19-fix4` tmux session may be recreated. Do not restart initialization,
repeat completed calibration, discard the partial episode, change frozen
settings, or launch duplicate runners. Earlier active-run entries are history.

## Latest: Fix 4 Main Runs Started (2026-11-19)

The three reference banks are sealed: A 147 usable histories / 155 captures,
B initial 68 / 76, B final 53 / 61, each from eight complete episodes. No bank
has a target shortfall or enters learning. The real STOP/resume test completed
without restarting those collections. FD resolution passed at .005/.01/.02.
The separate 128-interval timing run and three FD calibration runs completed,
followed by the matched control on seed 198301. No extra ridge trial was needed.

Frozen selection: **FD strength 4498.478657338156, ridge .1**, versus control
FD=0/ridge=.1. This multiplier targets the probed FD/live-gradient norm ratio
1; it is not a learning rate. All ordinary optimizer/exploration settings stay
unchanged. The tiny two-layout A matching diagnostic passed relative to the
control; this is not absolute retention, equivalence, or main efficacy evidence.

Preparation charged 1.942 h before main admission. Measured forecast for all
four main trajectories is **17.634--22.924 additional active hours**, or about
**19.576--24.866 total**, below the approved 28-hour ceiling. Actual timing and
artifacts, not this estimate, determine the remaining allowance. Main boundaries
remain 0,128,768,1024,1664,2048; no ramp/hold was shortened. Seed 198101 runs
Replay/EWC then FD; 198102 reverses order. The `plan19-fix4` tmux campaign and
the same status/stop/resume commands below remain current. Do not launch a
duplicate runner, Phase 4, or physical motion.

Reporting-only additions compute paired budget-averaged fixed-reference risk
and final task gaps from complete pairs. They retain the original normalized
likelihood, and no samples-saved statistic is invented for flat task curves.
Training-clock conversion can verify its 752-observation initialization offset
from the full contiguous saved arrival ledger, rather than requiring a redundant
summary field. The shared summary reader remains bounded at 128 MiB per summary
and 512 MiB total here, with all seals/schema checks intact. These reporting
changes are outside the 102 frozen numerical sources; all those hashes match.

**Main reporting reload:** a clean checkpoint/resume at seed 198101/control,
414 captures / 363 accepted events / 1,089 optimizer steps activated the tested
reporting refinements in the long-lived Python process. The checkpoint passed
its payload seal, finite-parameter and accepted-center checks, unique/disjoint
retirement ledger checks, and exact event/step counts. It retained 870 retired
histories, 28 eligible records and one pending-return interval at the saved
boundary (verify live state rather than using these historical counts).
No numerical source, selected hyperparameter, seed or curriculum changed.
The same tmux session name and command resume the existing unit, not a new
replica. This also exercises real-model recovery during ongoing learning.

## Current: Fix 4 Authorized, Implementation Underway (2026-11-19)

The user approved Phase 3 Fix 4 and a **28 additional active-hour ceiling**.
The earlier draft-only and Fix 3 stop instructions below are historical.
Implement/run `numerical_experiment.picar_curriculum_repair` under the separate
`cache/numerical_experiment/picar/phase3/curriculum-fix4-v1` root. Preserve the
completed Fix 3 artifacts and the theory notebook. The GPU was available at
preflight, with about 509 GB free on the working disk. No physical motion or
automatic Phase 4 is authorized. New CPU recovery/prediction tests and a
bounded real-model pilot must pass before the four main trajectories.

The staged simulator is opt-in (`staged_curriculum=True`); its default remains
historical. Main stage boundaries are 0,128,768,1024,1664,2048. Compressed
128-interval calibration runs are engineering/development diagnostics, never
substitutes for the main slow curriculum or members of its paired outcomes.
Fixed-reference data never enter fitting, replay, EWC or baseline updates.

Implemented entry point (run from the checkout, using the user's venv):

```bash
~/.venv/bin/python -m numerical_experiment.picar_curriculum_repair status
~/.venv/bin/python -m numerical_experiment.picar_curriculum_repair stop
~/.venv/bin/python -u -m numerical_experiment.picar_curriculum_repair run \
  --resume --clear-stop --model-path "$MODEL_PATH" --offline
```

Set `MODEL_PATH` to the **same explicit optional model override recorded in
the orchestration configuration** for this local campaign. The default for a
fresh campaign remains a pinned Hub download into the ignored project cache;
no sibling-project software import is used. Do not start a second runner if
one already owns the orchestration lock. The commands never move the physical
robot. `--stage software`, `references`, or `calibration` provides bounded
check-ins without sealing the whole campaign; later `--resume` continues the
same identities. Reporting-only refresh uses the `report` command.

Acceptance so far: eight deterministic trajectory/recovery tests, 27 control-
plane tests, the standalone real-PyBullet CPU smoke (12 accepted events, all
with first-step EWC influence, 21 FD evaluations), plus the bounded predictive
and staged-simulator suites. The canonical software unit is running the
combined acceptance suite before any new Qwen learning. Main trajectories have
not started. Five minutes of prelaunch checks are conservatively charged once;
subsequent runner wall time is charged continuously, with a 60-second recovery
margin on the latest uncleanly interrupted heartbeat. User pauses are excluded.

**Reporting-only restart (2026-11-19):** the eight-episode A reference bank
produced 147 usable histories / 155 captures. This showed that main summaries
could exceed the old 16 MiB reader limit. After a clean STOP while scoring the
B-initial bank, the scalar reader now allows at most 128 MiB per sealed summary
(configuration/other JSON still 16 MiB) and 512 MiB cumulatively for this report.
All checksum, schema and nonfinite checks remain. Fifty-five shared/Fix 4
reporting tests pass; all 102 frozen scientific source hashes still match.
The same `plan19-fix4` tmux command resumed with `--resume --clear-stop` and
the same optional model override; no initialization, completed bank or sampled
episode was discarded. This is an operational reporting correction, not a
change in the likelihood, model, curriculum, optimizer or treatment settings.
Current scalar previews are provisional; complete paired results remain pending.

## New Draft: Phase 3 Fix 4 (2026-11-19)

The user requested a written repair for review, **not execution**. The new
Fix 4 section in `plan19.md` proposes one persistent learner progressing
through A hold, blockage-only ramp, B-initial hold, steering/texture ramp, and
full-B learning. The provisional budget is 2,048 new intervals per trajectory,
with a small pilot before freezing common stage lengths. Linear rewards are
fixed; the main comparison explicitly restores positive FD versus the
capacity-matched Replay/EWC control. Held-out NLL is required.

The plan and a draft-only notebook introduction share the diagram in
`docs/figures/plan19_phase3_fix4_transition.png`; regenerate it with
`~/.venv/bin/python docs/plan19_fix4_diagram.py`. This is a documentation
renderer, not implemented experimental scheduling. Fix 3 reporting preserves
the tagged Fix 4 draft after its historical conclusion on refresh.
The initial forecast is 16--26 additional active hours and the proposed hard
ceiling is 28 hours, all awaiting user approval. Do not start implementation
of the experiment, new GPU work, Phase 4 or physical motion from this draft.

## Current: Fix 3 Complete And Stopped (2026-11-17)

All four authorized pilots and both paired seeds are sealed; none was omitted.
The GPU runner exited successfully and released its compute resources. **Do
not resume learning, spend unused allowance, start Phase 4, or actuate the
physical robot without a new request.** Earlier active/pause entries below
are historical. Campaign: `cache/numerical_experiment/picar/phase3/reward-fix3-v1`.

Charged runner compute is **28,578.719 seconds (7.9385 h)** against the approved
twelve-hour ceiling; additional closeout checks are lightweight CPU work.
The campaign occupies about 1.2 GiB. The notebook has been regenerated from
sealed artifacts, with chronological Fix 3 results and a final conclusion.

**Reporting follow-up (2026-11-19):** the user requested online training NLL
trajectories, despite the intentionally changing sampling distributions. Plot
first-inner-step data-only NLL from the sealed pilot metrics, with equal replica
weights in 32-captured-interval windows and the 752-interval initialization
offset removed. The reward recipes have different likelihood targets; held-out
online NLL was not recorded. Record held-out NLL and actor/return components in
the next authorized experiment, with explicit targets/conditioning and outputs
sufficient for an audit. No new GPU work or Phase 4 is authorized by this
reporting follow-up. Fixed A and B evaluations use the same frozen checkpoint,
A then B, without learning between them; their differences are not texture-only.

| Seed | Reward | Captured | A initial / mid / final | B initial / mid / final | Active min |
|---|---|---:|---|---|---:|
| 197101 | Linear | 620 | 5/20 / 5/20 / 5/20 | 0/10 / 0/10 / 0/10 | 66.73 |
| 197101 | Signed square | 630 | 5/20 / 4/20 / 3/20 | 0/10 / 0/10 / 0/10 | 68.85 |
| 197102 | Signed square | 622 | 5/20 / 2/20 / 5/20 | 0/10 / 0/10 / 0/10 | 64.63 |
| 197102 | Linear | 625 | 5/20 / 0/20 / 4/20 | 0/10 / 0/10 / 0/10 | 78.56 |

No hard-task acquisition is established, and neither recipe is ready for
promotion. Mean final A success is 22.5% linear and 20% signed square, versus
25% shared initialization. These are two development replicas, not significance
or retention-equivalence evidence. Only 2/187 training episodes succeeded;
successful-path coverage and the documented Qwen false-zero issue are plausible
bottlenecks, not established causes. FD was off in both conditions, so this
does not test an FD benefit or establish a sample-efficiency result.

Closeout verified all 21 completed envelopes (20 units plus orchestration),
20 distinct evaluation panels, reward arithmetic on 487 episodes / 5,305
intervals, 20 videos, and 5,773 frame blobs. All 2,299 learning events have
unique IDs and nonzero first-step EWC influence; optimizer/retirement counts
match three steps per event and exactly-once admission. No score retries were
needed. The 93-source numerical fingerprint, frozen theory snapshot and current
user-updated theory notebook all pass their respective hash checks.
The focused regression suite passes **317 tests**. Report-only fixes populate
collision counts from saved end reasons and average success by checkpoint,
including mean captured counts, rather than joining independent replicas.

The operational resume wrapper, its exact source snapshot and its successful
outcome receipt are preserved under `resume_provenance/`. The current theory
notebook was not edited by this work. No mathematical treatment or hyperparameter
was changed after launch. Completed resumption is verification only, not a way
to extend this pilot. Discuss reward support, behavior and coverage before
designing the next repair.

## Current: Fix 3 Resumed (2026-11-17)

The user explicitly requested continuation. Parent/child recovery hashes and
all 17 sealed units passed preflight; the GPU was available. The run is active
again through `numerical_experiment.picar_reward_resume` (exec session 25955),
appending to the existing `reward-fix3-v1-run.log`. The original twelve-hour
ceiling, saved seeds, numerical sources, prompt and comparison are unchanged.
Finish the partial seed-197101 signed-square pilot, then seed 197102 in
signed-square/linear order. The paused record below is historical.

The ordinary command correctly refused resumption because the user committed
new STM theory to `mathematical_overview.ipynb` while paused. No numerical
source changed. The separately versioned operational wrapper recovers the
exact original theory notebook from Git (`dd447dce15779ee4408037be48dd4729d01f8322`)
into ignored `resume_provenance/`, verifies its frozen hash, and redirects
only the campaign's theory-provenance reads to that snapshot. It does not
replace the current notebook, fake a checksum, or relax other identity checks.
Receipts record both document hashes, current Git state and wrapper hash.
Seven CPU tests cover isolation, corruption, identity rejection and cleanup.
The snapshot's bytes and the original 93-source fingerprint remain enforced.

Subsequent restart command (the saved model-data override and cap are read
from the original resolved configuration):

```bash
~/.venv/bin/python -u -m numerical_experiment.picar_reward_resume \
  --output cache/numerical_experiment/picar/phase3/reward-fix3-v1 \
  --resume --clear-stop --offline
```

Use two CPU threads and CUDA as before. Stop via the original campaign's
`stop` subcommand; it is the same checkpoint protocol. Do not launch a second
writer. Phase 4 and physical robot motion remain deferred.

## Current: Fix 3 Paused By User (2026-11-17)

The user requested the node back. The checkpoint-boundary stop completed;
the runner exited and `nvidia-smi` shows no compute process. **Do not resume
until requested.** The expected `InterruptedError` at the end of the log is
the deliberate stop, not a numerical failure. `STOP` remains in the campaign.

Campaign: `cache/numerical_experiment/picar/phase3/reward-fix3-v1`.
Charged additional active compute is **18,718.244 seconds (5.200 h)**, leaving
**6.800 h** of the approved twelve-hour ceiling; idle time is not charged.
Both reward-specific initializers/Fishers, both initial panels, and both
readiness checks are sealed. Initial A/B success counts are 5/20 and 0/10 for
each condition. Linear retained NLL pass five of sixteen; signed square
retained pass nine of twelve.

Seed 197101 linear is sealed (`pilot-b628efa4825a`): 620 captured transitions,
A 5/20 -> 5/20 -> 5/20 and B 0/10 at every panel. Its first-step EWC proposal
changed in all 568 recorded learning events. The corresponding signed-square
pilot is paused at **544 captured transitions**, with initial/midpoint A/B
panels fully scored. Its unfinished episode labels resume from their saved
per-image cursor. Active unit: `units/pilot-b49beea18668`. Then finish the final
panel and run seed 197102 in reversed order (signed square, then linear).
Do not rerun a completed unit or treat the partial pilot as a final result.
Approximately 2.5--3.5 further active hours are plausible; admission checks
still enforce the original cap.

Parent and child CURRENT manifests, progress/evidence files, and recovery
payload hashes verified after exit; all **17 sealed units** validate. The
active child journal sequence is 1875, commit
`8c4aa5c702ac451ca0ad6429b9e3e6c0`. Scientific fingerprints remain unchanged.
The focused suite passed 307 tests before the final report-only plot-label
test; the reporting suite now passes 53 tests. The notebook was refreshed to
show the pause and only sealed outcomes. Keep the small-visible-ball/zero-score
qualification below. No prompt, numerical recipe, or learning scope changed.

On explicit resumption, use the same optional model-data override recorded
as `model_source` in `orchestration/config.json`:

```bash
~/.venv/bin/python -u -m numerical_experiment.picar_reward_repair run \
  --output cache/numerical_experiment/picar/phase3/reward-fix3-v1 \
  --max-hours 12 --resume --clear-stop \
  --model-path <same-local-model-directory> --offline
```

Use the user's venv, two CPU threads, and actual CUDA access. Preserve/append
the existing log rather than truncating it. A fresh reporting process picks up
the report-only legend/import fixes; regenerate the canonical notebook at
closeout. Phase 4 and physical robot motion remain unauthorized.

## Phase 3 Fix 3: Reward Repair (2026-11-17)

Execution is authorized with **12 additional active compute hours**. The new
`numerical_experiment.picar_reward_repair` package implements the six-example
frozen width evaluator and linear/signed-square comparison, holding FD off.
Historical numerical files and completed campaigns remain unchanged.

New campaign root: `cache/numerical_experiment/picar/phase3/reward-fix3-v1`.
The exact 515 training/65 validation histories and common post-KL checkpoint
were recovered; no new demonstrations or physical motion are needed. Re-score
stationary images once, refit each reward likelihood and its equal-weight
four-draw Fisher, then run readiness and paired seeds 197101/197102. Keep the
three-step proximal solver. The reward/return-unit contract is in Phase 3 Fix 3
of `plan19.md`; raw squared bonuses are +100/-25/-1 and coded returns divide
by ten. Both models use 161 coded bins on [-6,12] and the common coded
temperature. Never transplant the old reward's Fisher or targets.

The numerical/scoring and reporting agents finished their bounded changes.
Integration/recovery acceptance passed 287 tests, including fake-clock complete
pilots and exact accepted-state recovery at reward-label and midpoint/final
evaluation-score boundaries. The GPU campaign is now active. Its log is
`cache/numerical_experiment/picar/phase3/reward-fix3-v1-run.log`.
The report snapshots existing notebook history rather than rebuilding every
historical campaign. The new notebook section is chronological, with progress
near the top. Save both training and held-out rewards. Do not start Phase 4.

Planned restart command from the repository root (same optional model override
as the initial invocation, if used):

```bash
~/.venv/bin/python -u -m numerical_experiment.picar_reward_repair run \
  --output cache/numerical_experiment/picar/phase3/reward-fix3-v1 \
  --max-hours 12 --resume
```

Add `--model-path <local-model-directory> --offline` to reuse local model data;
without an override the pinned model downloads into the project cache.
`status`, `stop`, and `report` replace the `run` subcommand. A graceful stop
leaves `STOP`; use `--clear-stop --resume` only for intentional continuation.
An unannounced restart resumes from committed scoring, fit, Fisher, learner,
simulation and evaluation cursors. Do not launch a second writer.

**Initialization milestone (2026-11-17):** all 659 unique stationary images
are scored without retries. Linear fitting completed 16 passes and retained
validation-best pass five; signed-square fitting completed 12 passes. Both
equal-weight Fisher assets are sealed. Linear initial A/B counts are 5/20 and
0/10, and its readiness run is complete; signed-square initial evaluation is
in progress. The expanded focused suite passes 307 tests. All 16 notebook code
cells also execute from the notebook directory with model/simulator imports
blocked. Numerical source hashes remain unchanged.

The linear initial B panel has zero Qwen scores on all 58 saved frames. A
qualitative spot check of its first frame, `sha256:bc04b838327c1797d1575c053c99a90b280e314ac85f080d8c3030909957c73c`,
shows a small red ball above the blue barrier despite that zero judgement.
Do not infer that every zero means true absence. This remaining evaluator
blind spot is a qualification, not permission to tune the frozen prompt or
change the learning comparison. Continue the approved curriculum/pilots.

## Training Reward Review (2026-11-16)

The user requested quick reward diagnostics, then explicitly declined new
evaluation-image scoring. Use saved training rewards only. The canonical
notebook now adds a compact review before the final conclusion: cumulative
reward by recorded clear/blocked path and early/middle/late exposure third,
plus visual-score/dense-rate plots. These are not frozen A/B test rewards or
initial/mid/final policy snapshots. The plotting module is
`numerical_experiment/picar_reward_review.py`; no scientific source or sealed
run is modified. Reward handling preserves ended episodes in cumulative means
and weights replicas equally. Empty groups have no fabricated curves.

Training successes are 3/115 episodes Replay/EWC and 1/96 FD; collisions are
98/115 and 71/96. The equal-replica fraction of visible observations assigned
proximity 1/10 is 98.4% and 96.8%. Collision penalties are already -5, versus
-1 timeout and +10 success. Full completed-episode discounted returns supply
training targets, not one-step TD. Weak distance shaping and insufficient
coherent successful detours are hypotheses, not causal diagnoses.
Acceptance passed 129 focused tests; all 14 notebook code cells execute with
model/training/runtime imports blocked. Scientific fingerprints, completion
envelopes and the reserved theory notebook remain unchanged. No GPU work ran.

**Future requirement:** record and plot test rewards by method, A/B and
initial/mid/final. See the new Phase 4 requirement in the plan. Implement a
separately versioned, resumable post-rollout scorer before new evaluations;
retain strict training isolation and include reward-scoring cost in forecasts.
Do not backfill old runs, start the declined 2,090-image scoring job, or launch
another experiment without authorization. Fix 2 remains complete and stopped.

## Current: Phase 3 Fix 2 Complete And Stopped (2026-11-15)

All four authorized development trajectories, both readiness checks, twelve
recorded forks and selection are sealed. The guarded GPU runner (exec 53949,
host PID 5111) exited successfully. Do not restart learning, spend the unused
allowance, start Phase 4, or actuate the physical robot without a new request.
The active campaign is now complete at `phase3/solver-fix2-v3`; v1/v2 stay
preserved and excluded. Completed `--resume` is verification only.

Selected `proximal_3`, alpha .001, changed first proposals through EWC in
256/256 recorded events. Isolated cost is 1.43x/1.65x proximal-one for control/FD;
three iterations do not establish convergence. Both lagged-anchor objectives
failed at both scales. Current, historical and supervisor source fingerprints
and `mathematical_overview.ipynb` are unchanged.

| Seed | Method | Captured | A initial / mid / final | B initial / mid / final | Cumulative active / fit min |
|---|---|---:|---|---|---:|
| 196101 | Replay/EWC | 621 | 5/20 / 5/20 / 5/20 | 0/10 / 0/10 / 0/10 | 43.49 / 13.40 |
| 196101 | FD | 621 | 5/20 / 4/20 / 3/20 | 0/10 / 0/10 / 0/10 | 49.83 / 16.77 |
| 196102 | Replay/EWC | 622 | 5/20 / 4/20 / 5/20 | 0/10 / 0/10 / 0/10 | 44.96 / 14.01 |
| 196102 | FD | 621 | 5/20 / 5/20 / 5/20 | 0/10 / 0/10 / 0/10 | 49.25 / 17.70 |

This verifies the numerical repair, not hard-task learning or FD efficacy.
Both conditions share trainable banks/replay/EWC/ridge. Their inherited penalty
strengths were not freshly retention-matched; no significance or sample-savings
claim follows. Coverage/exploration is a next-step hypothesis for review.

The whole repair charge is 4.3381678497 h (v3 charge 14,117.4043 s plus 1,500 s
superseded-attempt carry); the 300 s closeout reserve is included. Cumulative
study charge is 22.2496703707 h. Four accepted-center/Fisher/queue/count audits,
25 completion envelopes, 4,989 frame blobs, 16 videos and 120 focused tests pass.
All 275 pre-resumption completion markers are preserved. The canonical notebook
is `numerical_experiment/picar/plan19_results.ipynb`; its 13 code cells run with
model/training/runtime imports blocked and its conclusion is last. Reporting
uses cumulative learner timers across resume, not last-invocation callback
timers. Scientific artifacts remain immutable. See the plan's Fix 2 execution
closeout for the scope and limitations; older notes below are historical.

## Historical: Restart In Progress (2026-11-15)

After the node reboot, CUDA was available and no experiment writer remained.
The guarded v3 `--stage all --resume` command is running in exec session 53949
(host PID 5111); its new log is
`cache/numerical_experiment/picar/phase3/solver-fix2-v3-resume-20261115.log`.
Both seed-196101 pilots remain sealed. The unfinished seed-196102 Replay/EWC
pilot is `units/pilot-260b692cb82f` (last parent counter 490/640; child mirror
495/640). The final seed-196102 FD pilot follows it. Do not start a second
writer. The nine-hour repair ceiling, scientific settings, and Phase 4 hold
are unchanged. Regenerate the canonical notebook in a fresh process at closeout.

The third pilot has now sealed: seed 196102 Replay/EWC captured 622 transitions;
A initial/mid/final counts are 5/20, 4/20, 5/20 and all B panels are 0/10.
Its accepted-center/queue/retirement/Fisher audit passed (566 events, 1,698
gradients, 1,073 archived records, eight eligible records). The final FD pilot
is `units/pilot-95149ae18f3b` and is active in the same session. Its parameters
are unchanged. Reporting now prefers checkpointed `timings.active_seconds`
over callback `active_seconds` for forecasts/throughput: the third pilot's
values are 2,697.7063 s cumulative versus 764.6256 s for the resumed invocation
only. Sealed artifacts are unmodified; this is a reader-side correction.
Forty solver-report tests pass. The notebook is refreshed after the third seal.

## Historical: Phase 3 Fix 2 Authorized; Implementation (2026-11-14)

The user authorized execution of Phase 3 Fix 2. The next action is the bounded
three-solver comparison, then selection of one solver for two paired 640-interval
development seeds. The separate ceiling is nine additional active compute
hours. Phase 4 and physical robot motion remain deferred. The earlier suggestion
to change steering coverage is superseded by the agreed solver repair first.

New scientific code lives in `numerical_experiment/picar_solver_repair/`.
Historical numerical files and completed runs must remain recoverable. The new
recipes are `proximal_1`, `lagged_1`, and `proximal_3`; all use the specified
live-gradient second moment and implicit ridge. The accepted recurrent center
advances once per statistical event; Fisher admission remains retirement-only.

Reuse `phase3/initialization-fix1-v1`'s sealed 515-history initializer and primary
four-draw Fisher, not the independent reference. The recorded source is its
Replay/EWC seed 195101 pilot. Early/late 64-event forks both start from the
common pre-stream initializer, rather than a future historical checkpoint.
Validation episodes remain disjoint. Candidate solver states, center history,
RNGs, cursor and resource ledger must survive `--resume`.

Current campaign root is
`cache/numerical_experiment/picar/phase3/solver-fix2-v3`. The entry point is
`python -m numerical_experiment.picar_solver_repair.campaign` with optional
`--source`, `--output`, `--model-path`, `--offline`, `--resume`, and
`--stage software|screen|all`. Supply a reused model directory explicitly or
allow the project-local pinned download. The canonical reporting notebook is
still `numerical_experiment/picar/plan19_results.ipynb`.

The first `solver-fix2-v1` diagnostic was stopped at 88 committed events to
correct validation context trimming before live admission. Its four completed
administrative units, partial diagnostic, source archive and STOP marker remain
preserved. Never resume v1 for selection or live learning. The corrected code
is `plan19-phase3-fix2-v2`; the active root will be `solver-fix2-v2`, and 700
seconds are charged to the same nine-hour allocation for the first attempt.
The remaining corrected allocation is 31,700 seconds. Full held-out contexts
are now evaluated without replay trimming; training/replay trimming is unchanged.

The numerical agent completed its implementation/tests and is closed. The
reporting agent is finalizing artifact-only diagnostics and version handling.
The main agent is integrating and running the corrected comparison. GPU access works in an
escalated execution session; the ordinary sandbox reports CUDA unavailable.
Use the user's `~/.venv/bin/python`, with `OMP_NUM_THREADS=2`,
`MKL_NUM_THREADS=2`, and a `/tmp` Matplotlib cache. Do not silently run the VLM
experiment on CPU. Record the launched session and subsequent milestones below.

**Active execution:** corrected v2 is running the bounded `--stage screen`
command in the main agent's exec session. Its persistent log is
`cache/numerical_experiment/picar/phase3/solver-fix2-v2-screen.log`. The optional
existing-model/offline override is the same one recorded in the v2 resolved
configuration, not a new source dependency. At the next stage boundary, inspect
the sealed comparison, then use the same flags with `--stage all --resume` to
continue within the existing authorization. Do not start a second writer while
the screen process is active. Both coding agents have completed and are closed.
Focused checks passed 54 numerical/campaign tests and 34 reporting tests before
the corrected comparison. Full historical/scientific source hashes and the
reserved theory notebook were verified unchanged.

**Latest correction:** v2 subsequently stopped during `lagged_1` after nonfinite
predictions reached its retirement Fisher sampler. The new v3 supervisor records
that as a failed candidate while retaining exceptions for unrelated schema/data
defects. V2's two complete, full-context `proximal_1` measurements are explicitly
reused by seal after numerical-source/protocol checks; they are not extra
replicas. V1 remains excluded and stopped. V3 gives every method the one common
`.003 -> .001` scale correction if the base screen has numerical failure.
The first two attempts cost a conservative 1,500 seconds in the shared nine-hour
ceiling; corrected v3 has 30,900 seconds. The current screen log will be
`cache/numerical_experiment/picar/phase3/solver-fix2-v3-screen.log`.
Never resume v1 or v2 for live work. Start/resume v3 only, with identical model
override flags and `--stage screen` until its diagnostic review is complete,
then `--stage all --resume` under the same execution authorization.

**Current launch uses the recorded supervisor guard:** run
`python -m numerical_experiment.picar_solver_supervisor` with the same source,
v3 output, model/offline and resume/stage flags. Its source is sealed separately
in `solver-fix2-v3/supervisor-guard-v1`; all frozen v3 scientific fingerprints
are unchanged. It represents undefined scalar diagnostics as null plus signed
field metadata and isolates finite-output numerical failures without changing
updates or suppressing schema defects. Five guard tests and 34 reporting tests
passed. The active main-agent exec session is running the screen and writes
`cache/numerical_experiment/picar/phase3/solver-fix2-v3-supervised-screen.log`.
Use this guarded entry point for subsequent live continuation too. The older
v3 log preserves the strict JSON rejection of an infinite lagged diagnostic.

**Screen complete; live work admitted (2026-11-14):** all twelve recorded forks
and the selection are sealed. Both lagged objectives fail at both scales. After
visual review, use the guide's `proximal_3`, alpha .001, for BOTH live objectives.
Average old-pool gap is 9.8097 versus one-step 9.8476; live NLL is 23.4717 versus
23.7325. The three-step mean fit times are 1.1356 s control and 1.5163 s FD,
1.43x/1.65x one-step cost. Residuals do not establish convergence. No guide
override, new hyperparameters, or efficacy claim is added. Pre-live planning
range is roughly 3.4--4.8 h for four pilots plus short checks/closeout, inside
the same nine-hour additional ceiling. The guarded screen process exited cleanly.
Continue v3 through the guarded entry point with `--stage all --resume`; do not
restart the screen, any historical campaign, or another writer. The new live log
is `phase3/solver-fix2-v3-supervised-live.log`. Reporting includes compact tables,
an objective residual panel, and live-derived remaining-time ranges. Scientific
sources are still frozen; report-only source is excluded from those hashes.

**Live checks complete; pilots active:** both 48-interval checks sealed with
38 captured transitions, 35 optimizer events, zero inference-deadline misses
and no non-startup fallback commands. Mean fit service times are 1.1573 s
Replay/EWC and 1.3223 s FD; maximum actor model-lease waits are .3307 s and
.3837 s. Wall costs are 117.6051 s and 126.0766 s. These are latency checks,
not acquisition evidence. The live-derived four-pilot planning range is
2.38--4.76 h; 7.96 h remains under the shared repair ceiling at admission.
The main agent's active exec session is 49101, logging to the guarded live log
above; first pilot is Replay/EWC seed 196101. Both agents remain closed.
The latest focused acceptance is 96 tests in 11.35 s. Canonical notebook
progress shows stage counts, completed pilots, and the live-derived forecast.

**First pair sealed; second seed running:** seed 196101 captured 621 transitions
in each condition. Replay/EWC's A counts were 5/20 -> 5/20 -> 5/20; FD's were
5/20 -> 4/20 -> 3/20. All B panels were 0/10. Wall costs were 2,609.5907 s and
2,990.0184 s. Both had three non-startup deadline-related fallback commands.
The observed full-pilot FD/control wall ratio is 1.146, not an isolated causal
FD overhead estimate because visited histories and episode lengths differ.
Do not infer an FD benefit or matched retention from this pair. Settings remain
unchanged for seed 196102, whose Replay/EWC run is now active in session 49101.
At second-pair admission the whole repair charge was 2.604 h and the remaining
two-pilot planning range was 1.17--2.33 h, below the 6.40 h remaining ceiling.

Both completed recovery states passed accepted-center/Fisher/queue/counter
checks. They contain 559/567 events and 1,677/1,701 gradients. Retirement IDs
are unique and include the 515 initial bulk records: total archived counts are
1,066/1,074; both have eight eligible replay records. The archival counter must
equal the complete retired-ID list length, not 515 plus that length. An initial
ad hoc audit incorrectly double-counted initialization; its corrected audit
passed without any artifact or numerical change. Current reporting additionally
shows endpoint preselected clips, compact runtime health and an outcome-based
conclusion; final fresh regeneration is needed because the running process has
its earlier report module cached. The 38 solver-report tests passed before the
last small quantile-label refinement; rerun focused acceptance at closeout.

## Historical: Phase 3 Fix 1 Complete And Stopped (2026-11-13, 18:43 PST)

**No experiment tmux session or CUDA compute process remains.** The bounded
initialization repair and both two-seed development comparisons are complete.
The independent Fisher reference is also sealed. Do not resume these completed
campaigns for more learning. Phase 4 and physical actuation remain unauthorized;
the development decision is not ready to propose confirmation.

### Results And Limits

Initialization used nested, independently refitted 259- and 515-history
training sets with the same 65-history, 12-episode validation pool. Accepted
validation NLL was 19.3439 and 19.3282, respectively; the sealed growth rule
stopped before 1,024 because improvement was below 1%. Initial fitting kept
STM neutral, fitted LTM over multiple KL/NLL passes, and selected validation
checkpoints explicitly. Both full selected-checkpoint A panels were 5/20:
joint-NLL fitting did not erase that initial skill, but did not improve it.
Training plateau/selection passed the declared rule, not proof of a global
MLE, sufficient data, or a high-quality navigation policy. Teacher argmax
actions remained forward-only; the coverage limitation is preserved.

The selected `units/bootstrap-0b5531537490` bulk Fisher equally weights all
515 training histories at the accepted anchor (four model-label draws/history),
with no initial pi/EMA/ridge. All 515 histories enter the archive once, and
online replay starts empty. The independent reference used 16 draws/history
on the SAME histories/anchor without changing primary D0 or model parameters:
primary trace 176.1032, reference trace 200.3178, global relative diagonal L2
difference .24687. The eight-history subset remains substantially noisier
(primary-four versus reference-sixteen relative difference 1.2166). The new
reference is not truth and does not retroactively change the failed initial
small-subset stability guide or the experimental settings.

| Seed | Method | Captured intervals | Endpoint A / 20 | Endpoint B / 10 | Training successes / episodes |
|---|---|---:|---:|---:|---:|
| 195101 | Replay/EWC | 634 | 0 | 0 | 0 / 37 |
| 195101 | STM FD | 619 | 4 | 0 | 1 / 44 |
| 195102 | Replay/EWC | 628 | 4 | 0 | 1 / 40 |
| 195102 | STM FD | 628 | 4 | 0 | 1 / 38 |

Every pilot started at A 5/20 and B 0/10; B remained 0/10 at midpoint too.
FD preserved more endpoint A skill on the first seed and tied on the second.
Retention matching passed only the second seed. There are only two development
seeds sharing one initialization and fixed panels: no fresh significance,
retention-equivalence or sample-savings claim is supported. Training had only
three successes in 159 episodes. Prioritize a separately versioned diagnostic
of steering coverage, successful exploration and online acquisition before
confirmation; this repair does not isolate the acquisition bottleneck.

### Final Resource Ledger

- Main repair: 25,536.977911302 s = 7.093605 h, including its 600 s closeout allowance.
- Reference: 354.395144109 s charged, including its 60 s closeout allowance.
- Combined repair: **25,891.373055411 s = 7.192048 h**, within the ten-hour cap.
- Historical study charge remains 38,590.03602203 s; cumulative study is 17.911503 h.
- Unspent repair allowance is 2.807952 h; it is not authorization for a new experiment.

### Integrity And Continuity

All 45 completion seals across the two historical Phase 3 campaigns, the main
repair and the reference passed scalar verification. All 74 frozen scientific
source hashes and the reserved theory notebook are unchanged. Each completed
pilot recovery checkpoint is `done`, with no pending labels/ready updates,
unique exactly-once retired IDs, and no initialization records in online replay.
Completed main `--resume` preserved all 25 seals and returned without importing
Torch. The full canonical notebook's 12 code cells executed with Torch, model,
training and numerical runtime imports blocked. Final focused acceptance:
**146 tests passed in 38.10 seconds**. `git diff --check` passed.

The main process logged a post-seal reporting failure: generic held-out curves
treated metadata-only campaign versions as efficacy versions, then the frozen
handler attempted to checkpoint the already completed parent. Scientific
artifacts were unaffected. Reporting-only filtering and non-confirmatory
campaign classification are repaired and regression tested; the traceback
remains historical evidence. Do not edit frozen code or reopen completed runs
to erase it. The notebook was rebuilt from a fresh process with all final
outcomes, an independent-reference table, a concise retention summary and a
qualified next-action recommendation.

Canonical report: `numerical_experiment/picar/plan19_results.ipynb`.
Main artifacts: `cache/numerical_experiment/picar/phase3/initialization-fix1-v1`.
Reference: `cache/numerical_experiment/picar/phase3/initialization-reference-v1`.
Both numerical and reporting agents are closed. The notes below are historical;
their old resume commands are not instructions to restart completed learning.

## Historical: Main Repair Sealed; Fisher Reference Running (2026-11-13, 18:36 PST)

All four repaired development pilots and the parent orchestration are sealed.
Main repair charge: **25,536.977911302 seconds = 7.094 hours**, including the
600-second closeout allowance. No learning remains to resume in this campaign;
never reopen its completed units. Initial A success was 5/20 in all pilots.
Endpoint results: Replay/EWC 0/20 and 4/20; STM FD 4/20 and 4/20 for seeds
195101/195102, respectively. Every initial/midpoint/final B panel was 0/10.
The recorded development decision is NOT ready for confirmation. Retention
matching passed only the second seed. No sample-savings claim is supported.

The scientific seals were written before a final notebook-refresh exception.
The generic held-out renderer treated metadata-only campaign versions as
efficacy versions, then the frozen exception handler tried to checkpoint the
already completed parent. This did not change any scientific payload or seal.
Reporting-only version filtering is repaired, completed campaign metadata is
explicitly non-confirmatory, and all 85 reporting regressions pass. Do not edit
the frozen campaign to erase its historical traceback. Rebuild the notebook
from a fresh reporting process after the reference finishes.

The sole current GPU writer is tmux `plan19-fisher-reference`, running
`python -m numerical_experiment.picar_initialization_reference` with
`--source-campaign cache/numerical_experiment/picar/phase3/initialization-fix1-v1`,
`--output cache/numerical_experiment/picar/phase3/initialization-reference-v1`,
`--draws 16 --offline --resume` and the same optional model-path override.
Its log is `cache/numerical_experiment/picar/phase3/initialization-reference-v1.log`.
This is an independent model-label diagnostic at the accepted anchor and all
515 selected training histories; no new data, fit, replay or primary-Fisher
replacement. It has a 1,200-second local cap and shares the ten-hour repair
ceiling. If interrupted, resume only this sidecar with identical flags and
preserve its charged ledger. Phase 4 and physical actuation remain unauthorized.

## Historical: Resuming Phase 3 Fix 1 (2026-11-13, 16:26 PST)

Update after the first repaired development pair sealed: control seed 195101
captured 634 intervals, A 5/20 -> 0/20 -> 0/20, B 0/10 throughout. FD on the
same seed captured 619 intervals, A 5/20 -> 2/20 -> 4/20, B 0/10 throughout.
These are initial/midpoint/final fixed-panel counts. FD has a descriptive
retention lead, not retention matching, new-task efficacy or sample savings.
Its accumulated trajectory time is 43.31 minutes versus 51.61 for the control;
do not use the resumed callback's shorter `active_seconds` as total cost.
The second-seed control `units/pilot-42a8581497e7` is now running; the second
FD trajectory remains pending. At 139/640 intervals the repair charge was
5.522 hours. Both conditions still use the same frozen settings.

Reporting-only tests passed 67 checks after adding a compact completed-pilot
table and correctly recognizing the independently versioned optional Fisher
reference. The four diagnostic plot groups were inspected. Scientific hashes
remain unchanged. The live worker imported an earlier reporting module, so
rebuild the canonical notebook from a fresh process at closeout to include
the newest reporting-only corrections.

The user authorized resumption. The saved parent/active journal checkpoints,
21 completed-unit scalar seals, all 74 scientific source hashes and the
unchanged theory notebook passed verification. Actual PyTorch CUDA works in
the execution environment. Only the new initialization repair's STOP marker
was intentionally removed; historical campaign stop markers remain untouched.
Resume uses the identical optional model-path/offline override and `--resume`
in tmux `plan19-phase3-fix1`. Continue FD seed 195101's midpoint evaluation
from 329 captures, then the remaining admitted development pilots. Preserve
the existing 17,376.676289215-second repair charge and ten-hour cap. Do not
start Phase 4, additional collection/refitting, or physical robot operation.

The pause record below is historical; its checkpoint details still describe
the resume boundary, not a new trajectory.

## Historical: User-Requested Pause (2026-11-13, 12:09 PST)

The user needs the node. Phase 3 Fix 1 stopped cooperatively, with its STOP
marker deliberately left in place. No tmux server or CUDA compute process
remains. Do not restart anything until the user asks. Phase 4 and physical
actuation remain unauthorized. Earlier running-state notes below are historical.

The saved active unit is `units/pilot-f97f546f5194` under
`cache/numerical_experiment/picar/phase3/initialization-fix1-v1`:
STM FD, seed 195101, **329/640 incoming intervals**, stage
`midpoint_evaluation`. The midpoint panel is not complete; its live simulator
session/history and learner/RNG checkpoint are preserved. No pending labels
or ready updates remain at this boundary. The preceding Replay/EWC trajectory
`units/pilot-68cb4a663a6c` is complete (634 captures); the second-seed pair has
not started. Do not interpret an unfinished FD panel as an outcome.

The parent checkpoint preserves **17,376.676289215 seconds = 4.827 hours** of
repair compute, leaving about **5.173 hours** of the separate ten-hour cap,
including the still-required closeout allowance. Preserve the historical
38,590.03602203-second study charge separately. Initialization is sealed at
515 training histories with 65 fixed validation histories; no new collection
or refitting is needed on resume.

Handover verification passed: 21 completed-unit scalar seals, all 74 frozen
scientific source hashes, trusted parent/active journal recovery checkpoints,
and the unchanged mathematical overview. Opening the journals for verification
did not advance training or write a new checkpoint. The stop traceback is the
expected cooperative `InterruptedError`, not a numerical failure.

### Resume Only On Request

From the checkout root, retrieve the same optional model-path override from
the ignored `orchestration/config.json` (`model_source`). Then remove only
this repair's root STOP marker intentionally and run the same command/flags,
preferably in tmux `plan19-phase3-fix1`:

```bash
env OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  MPLCONFIGDIR=/tmp/plan19-fix1-matplotlib \
  ~/.venv/bin/python -u -m numerical_experiment.picar_initialization.campaign \
  --output cache/numerical_experiment/picar/phase3/initialization-fix1-v1 \
  --teacher-source cache/numerical_experiment/picar/phase1/fix3-v2/units/bootstrap-5f42cbe3df8a \
  --model-path "<same-existing-model-directory>" --offline --resume \
  >> cache/numerical_experiment/picar/phase3/initialization-fix1-v1/run.log 2>&1
```

Do not clear historical campaign STOP files or reopen their completed runs.
Continue the saved FD midpoint evaluation and remaining admitted pilots before
closeout. Both coding agents are closed. The optional independent 16-draw
Fisher reference entry point and tests are implemented in
`numerical_experiment/picar_initialization_reference.py`, outside the frozen
scientific roots, but **have not run**. Admit it only after the main campaign
finishes and only within the shared remaining repair cap; never replace the
primary four-draw Fisher or launch it alongside policy trajectories.

## Historical: Phase 3 Fix 1 Started (2026-11-13, 07:28 PST)

The user authorized executing the new **Phase 3 Fix 1** initialization repair.
This supersedes the historical instruction below not to begin new learning,
but does NOT authorize Phase 4 or physical actuation. The repair has its own
ten-hour additional active-compute ceiling; the old whole-study 20-hour target
has been relaxed. Preserve the historical 10.719-hour charge separately.

Implementation and acceptance passed in `numerical_experiment/picar_initialization`.
The new campaign is running in tmux `plan19-phase3-fix1`; progress and `run.log`
are under `cache/numerical_experiment/picar/phase3/initialization-fix1-v1`.
Both historical Phase 3 campaigns are
complete and must never be reopened for learning. Their 19 completion seals,
scientific source hashes and the reserved theory notebook passed read-only
verification. Actual PyTorch CUDA works with the updated driver and venv.

The new runner is `python -m numerical_experiment.picar_initialization.campaign`:
use `--teacher-source` pointing to the original completed Fix3 bootstrap,
`--output cache/numerical_experiment/picar/phase3/initialization-fix1-v1`,
and `--resume`. Default model loading downloads the pinned project-local
checkpoint; optional `--model-path`/`--offline` overrides must match on resume.
The numerical/reporting components are integrated and scientific sources are
frozen. All 69 combined repair tests passed, including the tiny CPU
collection/fit/bulk-Fisher/online-handoff smoke. Sealed runner acceptance also
passed 69 tests. Both coding agents are finished and closed. Report-only
changes may continue without changing the scientific fingerprint.

The coordinator owns campaign/config/data and their tests; the two authorized
agents supplied numerical fitting/Fisher tests and reporting/tests.
Initial collection stays at A; split entire episodes, keep a fixed validation
panel, fit only LTM while STM is neutral, then bulk-average model scores at a
fixed accepted anchor without initial pi/EMA. All selected training records
enter EWC once; online replay starts empty. Offline block checkpoints retain
optimizer/order/RNG/Fisher cursors. Reused online collection safety is unchanged.

The data-size ladder is approximately 256/512/1024 training histories, with
at least two rungs attempted when admitted. Select among completed fits using
minimum joint NLL on the same fixed validation pool, not navigation luck.
Publish diagnostic epochs while fitting, plus distillation/accepted-NLL
easy-A checks. Reserve budget for paired development when initialization is
usable; report omissions rather than fabricate failures. STOP/SIGTERM and
abrupt-halt recovery remain mandatory. The campaign includes a conservative
600-second pre-execution validation charge, in addition to timed acceptance,
and a conservative 600-second closeout charge. Data-growth decisions are
sealed units: resumption must not reinterpret a prior four-hour cutoff and
silently skip already admitted data-size rungs. STOP/SIGTERM checkpoint the
active unit; a restart can use the same command and flags with `--resume`.

The older notes below are historical, not instructions to resume their writers.

### Fix 1 Initialization Sealed (2026-11-13, 10:59 PST)

Two fitted rungs completed: 259 and 515 training histories, sharing a fixed
65-history, 12-episode validation set. Selected validation NLL was 19.3439
and 19.3282 respectively. The sealed growth rule stopped before 1,024 because
the improvement was below 1%; no extra collection is planned. The selected
515-history asset is `units/bootstrap-0b5531537490` under the new campaign.
The first Replay/EWC pilot is running (seed 195101),
with common LR .003, one optimizer step, pi .025, variance 16, exploration
SD 4 and ridge .1. Positive FD passed numerical checks; the middle initial
gradient-ratio strength is 1742.42640280057 at epsilon .01. No efficacy result
is yet available.

Bulk Fisher trace is 176.1032, with four model-label draws on every training
history, no pi/EMA, and empty initial replay. Numerical validity passed but
MC stability remains qualified: two-versus-four draws relative L2 .2001;
an independent four-draw check on only eight histories differed by .7945.
Do not call this proof of Fisher convergence. Initial full A/B evaluations
and their clips are sealed separately; inspect their summaries for outcomes.

A resumed numerical sidecar is implementing a separate, optional 16-draw
reference entry point outside all frozen source roots. It must run ONLY
after the main GPU campaign exits and only inside the remaining shared
ten-hour repair cap. It must not change primary D0 or either comparison.
This is a diagnostic follow-up to the observed MC flag, not a new training
condition. Do not launch it concurrently with policy trajectories.

### Fix 1 Controlled Recovery Check (2026-11-13, 08:00 PST)

The first new collection sealed 152 incoming intervals and 123 usable teacher
histories in 520.8 seconds. The first selected training rung has 259 histories
across 48 episodes; its fixed validation has 65 histories across 12 episodes.
All 370 available teacher histories still use forward as the dominant action;
this is an explicit coverage limitation, not an ignored success filter.

A planned STOP at the first live GPU fit committed KL epoch 7, next cursor
223, with 1,777 KL exposures and seven diagnostic rows. The worker exited
cleanly, CUDA contexts were released, and trusted journal/state verification
found no source mismatch. The same command/flags restarted in tmux; check
that exposures continue from that cursor, never from zero. This is a recovery
test, not a new scientific version or extra data. Reporting-only fixes make
return bins numeric and KL tail convergence visible; 79 reporting regressions
passed. Mathematical/numerical sources remain frozen.

## Phase 3 Complete And Stopped (2026-11-12, 21:35 PST)

**No tmux worker or CUDA compute process remains.** Phase 3 completed its
bounded development/check-in scope; its scientific readiness guide FAILED.
Do not resume learning or start Phase 4 without a new user instruction.
Both orchestration versions are immutable: original
`superseded_after_ridge_screen`, supervisor `ready_for_checkin`.

Five completed control trajectories are preserved. Easy-A success began at
5/20 throughout. Ridge .1 and .03 ended at 0/20; ridge .3 ended at 2/20 on
seed 193101 and 0/20 on 193102. The gentle variance-16 repair ended at 2/20,
but preserved 5/20 at midpoint. Its average A deterioration was 3.54 points
versus 16.11 for original ridge .3 on the same seed. This is a descriptive
multi-setting lead, not an isolated causal effect or replicated repair win.
Hard-B success remained 0/10 at all measured checkpoints in every candidate.
The recorded rule retained original ridge .3 for replication; its mean
endpoint A loss was 20 points, above the ten-point guide.

FD numerical resolution PASSED at epsilon .005/.01/.02; selected epsilon
.01, initial gradient-ratio strengths .8177/8.1773/81.7725. Reversible scratch
fits measured .2653 s control versus .3799 s middle-FD (1.43x update cost),
not whole-trajectory overhead. No FD trajectory was admitted: estimated
69.8 minutes before safety margin versus 63.8 minutes remaining excluding
closeout. Do not treat this omission as an FD failure or claim sample savings.

The final parent charge is **17,870.41121297 s = 4.964 h for Phase 3**,
including one five-minute closeout allowance; cumulative study charge is
**38,590.03602203 s = 10.719 h**, leaving 9.281 h of the 20-hour target.
Use this final parent ledger, not the earlier forecast's slightly lower
snapshot. Selected control processing measured 3.12 s/captured interval.
Full FD trajectory cost remains unmeasured, so no certified total fresh-study
forecast is available; the forecast's panel-time rows are evaluation-only.

Final checks: all 19 completion seals, 72 frozen scientific sources and the
unchanged mathematical overview verified. Actual completed resume verified
unchanged seals without Torch. All 11 notebook code cells executed without
Torch; final reporting acceptance passed 53 tests. Supervisor runtime
acceptance passed 79 tests. Both new trajectories drained to zero pending
updates. The Phase 3 artifact tree occupies about 1001 MB. Notebook conclusions
now include a compact outcome table, the versioned repair rationale and
explicit budget omissions. No Phase 4 or physical actuation occurred.

The live-stage notes below are historical. Completed `--resume` may verify
and return, but must not reopen either campaign for additional learning.

## Selected Control Replication (2026-11-12, 20:38 PST)

The variance-16 gentle repair is complete at
`development-retention-v1/units/pilot-fc99666062ff`: 623 captures, easy-A
5/20 initially, 5/20 at midpoint, 2/20 finally; hard-B 0/10 throughout.
Its endpoint retention did not improve over the original ridge-.3 control,
so the recorded conservative selection rule kept `control_ridge_0.3`.
Do not change that rule after observing outcomes. The second-seed control is
running at `units/pilot-b3f65d164c07` (seed 193102), using the ORIGINAL
variance-1 initialization/Fisher/panels, LR .003, two steps, pi .025 and SD 8.
This fallback is intentional; the variance-16 Fisher must not be used for it.

The supervisor remains the sole writer. Resume ONLY its command below.
The new initialization (`bootstrap-6d4c1a77310c`) sealed successfully:
247 original eligible demonstrations, 239 retired and eight still eligible;
zero new teacher transitions, no old Fisher reuse. Supervisor acceptance
passed 79 tests in 153.69 s. The reporting-only rationale update passed
35 tests; all 72 supervisor scientific source hashes remain unchanged.

## Retention Supervisor Owns Continuation (2026-11-12, 19:33 PST)

All three ridge candidates are complete. Ridge .3 ended at 2/20 easy-A
successes versus 5/20 initially; hard-B stayed 0/10. Thus none met the
retained-acquisition guide. The original orchestration is now immutable and
sealed as `superseded_after_ridge_screen`, charged 10,388.198198782002 s.
No plasticity-repair trajectory was started. Its STOP must remain in place.

ONLY tmux `plan19-phase3-retention` is running, at
`phase3/development-retention-v1`. Resume ONLY its command below after any
later interruption; never restart the original campaign. The supervisor is
performing acceptance before the fresh variance-16 initialization and shared
retention-directed repair (ridge .3, LR .001, one step, pi .01, SD 4).
Historical controls remain explicit references, not newly acquired data.
The old and new orchestration charges still share one six-hour ceiling.

## Resumed (2026-11-12, 19:02 PST)

The user authorized resumption. Both STOP files were intentionally cleared,
and tmux `plan19-phase3` plus `plan19-phase3-retention` restarted with the
same model-path/offline overrides and `--resume`. The supervisor uses
`--wait`; it has not taken over yet. The original runner must finish the
saved ridge-.3 trajectory before that decision. All seven completed units,
both partial journal chains/recovery snapshots, and all 69 scientific source
hashes passed read-only verification before launch. PyTorch CUDA is available
in the tmux execution environment (RTX 4070, torch 2.10.0+cu128). The restricted
sandbox alone cannot access CUDA; do not mistake that for a driver failure.

The prior pause record below is historical, not the current running state.
Resume carries forward the durable 8,658.508928239-second Phase 3 charge;
the five-hour node-borrowing pause is excluded. Continue monitoring to the
development check-in only. Phase 4 and physical operation remain unauthorized.

## Paused For Node Handover (2026-11-12, 21:56 UTC)

**Both tmux workers have exited cleanly and CUDA has no remaining compute
process.** The user requested the pause; do not resume until instructed.
STOP files exist in BOTH `phase3/development-v1` and
`phase3/development-retention-v1`. The latter stopped while waiting; it has
not taken over, sealed the source, initialized a model or acquired data.

Two controls are complete and immutable: ridge .1 (`pilot-e50a89383d05`,
627 captures) and .03 (`pilot-6ff65bb6993d`, 625 captures). Both went from
5/20 easy-A successes to 0/20 at midpoint/final, with 0/10 hard-B throughout.
The ridge-.3 control (`pilot-470d6557397f`) is checkpointed at **330/640
incoming intervals, midpoint evaluation**. Resume its saved evaluation and
trajectory; do not restart it or classify its missing endpoints as failures.

The source parent durable charge is **8,658.508928239 s (2.405 h)**; prior
study plus this charge is **29,378.133737569 s (8.161 h)**. About 3.595 h of
the shared six-hour Phase 3 ceiling remains, including final verification.
Idle node-borrowing time must not be charged. This is a remaining allowance,
not an estimate that every proposed candidate will fit.

Restart: intentionally remove BOTH STOP files, launch the original campaign
using the command below, and launch the conditional supervisor with `--wait`
using its command below. Supply the same optional model-path/offline overrides
from the source `orchestration/config.json`. Use separate tmux sessions as
before. The source must finish its third ridge candidate; the supervisor then
decides whether to leave the original running or checkpoint/seal it and take
over. After a takeover, never resume the original writer again.

Shutdown verification checked all seven completed unit seals, all 516 parent
journal entries and all 1,035 active-pilot journal entries, including the
required recovery snapshots. All 69 frozen historical scientific sources and
the mathematical overview remain unchanged. The notebook was refreshed by
the runner's clean-stop handler. Independent supervisor/reporting acceptance
passed **59 tests in 49.26 s**; its agent also passed 78 combined runtime,
analysis and probe checks. All coding agents are closed. No FD development,
Phase 4 or physical robot operation has started.

## Phase 3 Authorized (2026-11-12)

The user authorized Phase 3 only. The campaign started at 19:39 UTC in tmux
session `plan19-phase3`, at
`cache/numerical_experiment/picar/phase3/development-v1`. Acceptance passed
109 tests in 159.47 s. CUDA initialization completed and is sealed at
`units/bootstrap-715cd4052b9c` (850.57 s, fresh KL/NLL/Fisher). The recorded
temperature is 2.8375266913896, action variance 1. All 247 original actions
were forward; no new teacher data were acquired. Scratch calibration selected
LR .003, two optimizer steps and exploration SD 8. The first ridge-.1 pilot
is complete at `units/pilot-e50a89383d05`: 627 captures, no pending updates;
easy-A 5/20 initially, 0/20 at midpoint/final; hard-B 0/10 throughout.
These are NEW development layouts, not Phase 2's 7/20 panel. The lower-ridge
.03 candidate is now running at `units/pilot-6ff65bb6993d`; .3 follows.
The new independent package is
`numerical_experiment/picar_phase3`; the scientific sources from Phases 1/2
and the mathematical overview remain frozen. Two reused Sol sidecars own
the development runtime/tests and reporting/tests. The coordinator owns
calibration, selection, budget, scheduler and GPU execution. Both sidecars
have finished and are closed. Runtime tests passed 30 checks and 42 earlier
regressions; the coordinator independently passed 47 runtime/probe checks.
Seven minutes of conservative pre-execution CPU validation and five minutes
of closeout allowance count inside the six-hour phase ceiling.

### Conditional Retention Repair Armed

After the first pilot's 25-point retention loss and zero hard-task gain, the
coordinator is preparing a separate `picar_phase3_retention` supervisor. The
original three ridge candidates CONTINUE UNCHANGED. Independent retention and
reporting acceptance passed 59 tests in 49.26 s. Before the user-requested
pause, the frozen supervisor waited in tmux `plan19-phase3-retention`
(launched about 21:28 UTC), logging to
`phase3/development-retention-v1/run.log` under the PiCar cache root.
It will take over only after all three are complete and none
provides a retained hard-task gain; otherwise the original schedule continues.
Do not resume the original past that gate without reviewing this amendment.

The refined common repair is LR .001, steps 1, pi .01, exploration SD 4 and
action variance 16 (same tau 2.8375266913896/ridge selected from original
controls). This replaces the unexecuted higher-plasticity repair. It needs
fresh KL/NLL/Fisher initialization from the recorded demonstrations because
Sigma_A changes; old Fisher/panels cannot be transplanted. No teacher queries
or retired-data online replay are added. The same six-hour Phase 3 budget
carries across the source handover; waiting overlaps existing work and is
not charged twice. No Phase 4 is authorized. See the appended plan refinement.

Supervisor resume command (same model-path/offline overrides as the source):

```bash
~/.venv/bin/python -u -m numerical_experiment.picar_phase3_retention.campaign \
  --output cache/numerical_experiment/picar/phase3/development-retention-v1 \
  --source-campaign cache/numerical_experiment/picar/phase3/development-v1 \
  --resume --wait
```

Before the three-control gate, resume both the original runner and waiting
supervisor. After the source orchestration is sealed as
`superseded_after_ridge_screen`, resume ONLY the supervisor. Never remove the
source STOP after takeover. New-run STOP/SIGTERM preserves the current repair
checkpoint. The waiting supervisor performs cheap discovery and validates all
seals before taking ownership; idle waiting is not charged twice.

The appended Phase 3 execution recipe records the exact calibration and
candidate sequence. Use feature plus projection RMS, a fresh initial Fisher
for any changed likelihood scale, three ridge candidates and up to two
documented repair rounds. Attempt two development seeds and report any budget
omissions. Initial/midpoint/final fixed-layout evaluation is descriptive, not
confirmation or a sample-savings estimate. The maximum Phase 3 charge is six
hours inside the cumulative 20-hour target; prior charge is 20,719.62480906 s
(5.76 h). No automatic Phase 4 or physical actuation is authorized.

The standalone resume command, once acceptance passes, is:

```bash
~/.venv/bin/python -u -m numerical_experiment.picar_phase3.campaign \
  --output cache/numerical_experiment/picar/phase3/development-v1 \
  --teacher-source cache/numerical_experiment/picar/phase1/fix3-v2/units/bootstrap-5f42cbe3df8a \
  --prior-review cache/numerical_experiment/picar/phase2/readiness-rms-v1/reviews/closeout-v1 \
  --resume
```

Supply the same optional model-path/offline overrides recorded in the resolved
configuration. Default loading downloads the pinned model into project cache.
Never run a duplicate writer. STOP/SIGTERM checkpoint; remove STOP only before
intentional resume. All old completed runs remain immutable. The runtime
source/config fingerprint is frozen when the campaign starts; report-only
edits may continue. Check `orchestration/progress.json` and `run.log` for state.

## Phase 2 Complete (2026-11-12)

**Latest state, 17:56 UTC: complete and stopped for review. GPU is free; no
tmux job remains.** Both original baseline pilots and both normalization
rescues retained 7/20 easy and 0/10 hard successes. Captures were 620/619 for
the baselines, 635 for feature RMS and 623 for feature plus projection RMS.
Each finished with zero pending updates. The original orchestration is sealed
as `superseded_after_baselines`; the rescue orchestration is sealed as
`ready_for_checkin` with 12 completed child units. Completion is NOT a
readiness pass: the operational hard-panel improvement guide was not met.

Feature RMS alone left the initialization projection saturated. Adding
projection RMS produced zero saturated coordinates on the archived probes,
median local tanh slope .462 and maximum instruction logit difference .051
(originally about 4.77e-7). This repaired measured local sensitivity, not
instruction following or navigation learning. No FD comparison was run.

Phase 2 campaigns charged 12,290 seconds (3.41 h). Including a five-minute
conservative final-verification allowance, Phase 2 totals 3.50 h, inside its
shared five-hour cap. The conservative cumulative study charge is 5.76 h, leaving 14.24 h
of the 20 h target before additional development. Measured processing was
2.92 s/captured interval. Four pairs of 1,200 intervals/condition would take
7.8--11.7 h processing plus 1.41 h evaluation under hypothetical FD cost
multipliers 1--2; six pairs of 2,400 would take 23.4--35.1 h plus 2.12 h.
FD overhead is UNMEASURED and later development/closeout are extra. These are
conditional forecasts, not admitted studies. First resolve common-controller
learning. No Phase 3, additional rescue or physical robot work is authorized.

Closeout passed 124 focused Phase 2 tests and 51 final reporting tests. All
23 pre-closeout seals verified, and all ten notebook code cells executed
without importing Torch. Completed `--resume` verified unchanged seals without
Torch or GPU work. All 63 scientific sources match the archived fingerprint;
the mathematical overview is unchanged. Final outcome and sensitivity plots
were visually inspected. The separately sealed `reviews/closeout-v1` records
the verification and extra allowance without mutating the campaign forecast.
The complete Phase 2 artifact tree occupies about 854 MB.
The final report refresh exposed a metadata-only closeout review being treated
as a scientific experiment version. A reporting-only classification fix and
regression test resolved it; no sealed artifact or scientific source changed.
All ten notebook cells and all 24 seals (including closeout) verified afterward.

### Completed Execution Details And Recovery History

The user authorized Phase 2 only, ending at the readiness/forecast check-in.
Implementation is in `numerical_experiment/picar_phase2`, separate from the
frozen Phase 1 numerical sources. See the appended Phase 2 execution recipe
in `plan19.md`: compatible initial asset reuse, 20 easy/10 hard fixed layouts,
two 640-interval baseline pilots, at most two bounded common rescue recipes,
five active compute hours maximum. No FD comparison, Phase 3 or physical
operation is authorized. Preserve all prior artifacts and the theory notebook.

Two bounded Sol 6.1 Extra High sidecars implement the evaluated runtime/tests
and artifact-only reporting/tests. The coordinator owns configuration,
scientific integration, scheduler, resource limits and GPU execution. Their
write sets do not overlap. This records the plan's explicit routing settings;
token/credit usage is unavailable, not inferred.

Both sidecars are now complete/closed. Runtime recovery tests and reporting
acceptance passed; integration additionally fixed the language unit's full
checkpoint publication and action-variance compatibility checks before
freezing sources. The original campaign ran in tmux session `plan19-phase2`:
`cache/numerical_experiment/picar/phase2/readiness-v1`. Its `run.log` captures
the invocation, and `orchestration/progress.json` tracks the current stage.
Five minutes of conservative pre-execution validation reserve are included
in the charged phase allowance. The runtime source archive and resolved
recipe are immutable child artifacts; report-only improvements are excluded
from the scientific fingerprint.

Resume command from the checkout (also supply the same optional model-path
and offline overrides recorded in `orchestration/config.json`):

```bash
~/.venv/bin/python -u -m numerical_experiment.picar_phase2.campaign \
  --output cache/numerical_experiment/picar/phase2/readiness-v1 \
  --bootstrap-source cache/numerical_experiment/picar/phase1/fix3-v2/units/bootstrap-5f42cbe3df8a \
  --resume
```

Do not launch a second writer while tmux is running. A root STOP file or
SIGTERM requests a checkpointed halt; remove STOP before intentional resume.
The initial asset has passed the compatibility/disjointness audit. No
repeated KL or unrecorded use of retired data is allowed. The original
52 scientific sources and mathematical overview retain their hashes.

### Targeted Conditioning Rescue Handover (2026-11-12)

The first 640-interval baseline completed at its episode boundary after 620
captures: easy-A remained 7/20, hard-B remained 0/10. The second planned seed
finished after 619 captures with the same outcomes. Initial frozen teacher readiness was also 7/20 easy-A; both
teacher and student succeeded on 7/11 clear and 0/9 blocked layouts.

The language probe changes Qwen features but barely changes action logits
(maximum difference about 4.77e-7). An artifact-only CPU reconstruction found
all projected coordinates saturated at abs(tanh(z)) > .99; median absolute
preactivation was 11.59 and median local tanh derivative zero in float32.
The sealed diagnostic is `readiness-v1/reviews/feature-health-v1`. This is a
concrete conditioning concern, not isolated causal proof or an STM result.

The appended plan amendment replaces the two UNEXECUTED ridge/floor rescues
with feature RMS normalization, then optionally feature plus projection RMS
normalization. All other scientific settings and parameter counts stay fixed.
Each new model reconstructs the 247 original demonstrations and receives fresh
weights, optimizer state, one-time KL, likelihood fit and Fisher. No historical
model-dependent Fisher is transplanted into a different forward model.

The supervisor ran in tmux session `plan19-phase2-rms` and is now complete:

```bash
~/.venv/bin/python -u -m numerical_experiment.picar_phase2_rescue.campaign \
  --output cache/numerical_experiment/picar/phase2/readiness-rms-v1 \
  --source-campaign cache/numerical_experiment/picar/phase2/readiness-v1 \
  --teacher-source cache/numerical_experiment/picar/phase1/fix3-v2/units/bootstrap-5f42cbe3df8a \
  --resume --wait
```

Use the same optional model-path/offline overrides as the original command.
Its log is `readiness-rms-v1/run.log`. It waits for BOTH baseline seals, stops
the original writer before the old rescues, and seals that orchestration as
`superseded_after_baselines`. It then owns the remaining Phase 2 work. Both
versions share ONE five-hour active-compute ceiling; this is not a fresh
five-hour allowance. Waiting overlaps the original campaign and is not charged
twice. Neither campaign automatically starts Phase 3.

The following describes interruption recovery during execution; both runs
are now complete and must not be reopened for additional learning. A completed
`--resume` verifies and returns without importing Torch or starting new work.
After a reboot before both baselines finish, resume the original command above
AND this waiting supervisor. After the original orchestration is sealed,
resume only the rescue command. Never launch duplicate writers. Remove the
appropriate root STOP file only for intentional resumption. Both numerical
source sets are frozen now; use a new version for any material correction.
Only reporting-only changes can be made without changing their fingerprints.
Both implementation sidecars have finished and are closed; 62 focused rescue,
health and manager tests passed before the supervisor was launched.

## Previous Check-In (2026-11-11)

**Fix 3 is complete and stopped for review. GPU is free; no worker remains.**
`cache/numerical_experiment/picar/phase1/fix3-v2/orchestration/COMPLETED`
seals 23 child units. Both real student pilots ran completely. Each retained
2/2 easy and 2/2 middle successes; hard success remained 0/2 before and after.
This supplies a useful approach bootstrap, not demonstrated learning of the
new obstacle task. The common learner must acquire the changed skill before
an STM comparison is informative. Phases 2--5 and physical operation remain
pending. No further parameter or prompt sweep was started.

The notebook has the complete chronological Fix 3 section, compact success
plot, reward contact sheet, before/after clips and a concise conclusion.
Final reporting fixes prevent a null live timestamp on the old stopped
attempt from superseding the completed campaign, verify pairing using the
recorded seed/geometry, and keep legends off the data.

Closeout reran all 19 focused reporting tests and executed all nine notebook
code cells without importing Torch. The final two-student success figure was
visually checked. Completed resume verifies/skips without importing Torch;
the GPU has no remaining compute process. The mathematical overview retains
its original SHA-256.

Scientific Python sources remain frozen and match the campaign fingerprint.
`units/provenance-*/sources.tar.gz` preserves the runtime code. Keep unrelated
dirty Plan 18 files and `.gitignore` changes. The mathematical overview is
unchanged. A completed resume verifies/skips without importing Torch:

```bash
~/.venv/bin/python -u -m numerical_experiment.picar.phase1_fix3 \
  --output cache/numerical_experiment/picar/phase1/fix3-v2 --resume
```

Supply the same optional `--model-path` and `--offline` values recorded in
`orchestration/config.json`. A root `STOP` file requests a checkpointed halt;
remove it before an intentional resume. Pending episodes retain their state
and never receive fabricated failure returns. The CLI ends after the two
bounded Replay/EWC student pilots and the task/resource check-in, not the
full STM comparison or physical operation.

- The stopped `fix3-v1` attempt and its exact source snapshot are retained:
  combined proximity/centering judgments saturated almost all visible scores
  at 10. It charged 264.7 seconds and trained no student.
- The permitted targeted repair separates the exact Fix 2 contact/proximity
  query from a horizontal-image-coordinate query. Camera pan discounts the
  half-point centering addition. Development approach ordering is 4/6 and
  centering ordering 4/6; validation approach ordering is 4/6, centering 2/6.
  The signal is useful but coarse, with off-axis detection errors. No further
  prompt search is authorized by this amendment.
- Software acceptance passed 705 tests. A preceding incomplete software unit
  retains `pytest-initial-report-failure.txt` for a reporting-string assertion;
  it was corrected without changing scientific settings.
- The geometry audit has 58.2% clear early layouts and 100% blocked late
  layouts. Privileged diagnostic pursuit reached contact in 12/12 checked
  level/gain cases; none of those controls enter demonstrations.
- Return-bin calibration selected 161 bins to preserve more of the small
  centering signal. Model context 4, hidden width 64, top-L 1, LTM/STM ranks
  4/1, replay capacity 8, new/replay batch 1/1, FD strength zero in this pilot.
- Prior repairs/recognition plus the stopped attempt were 37.0 minutes at
  v2 admission. V2 has its own two-hour ceiling inside the cumulative
  three-hour repair envelope and 20-hour overall study ledger.
- Actual CUDA recovery acceptance halted one-time distillation at step 95
  after 292 captured transitions (44 episodes, 247 executed teacher examples,
  16 successes). A fresh GPU process restored parameters, KL Adam tensors and
  named RNG states exactly; the check is in `fix3-v2/gpu-recovery-check.json`.
  The STOP flag was removed and the same immutable configuration resumed.
- Corrected campaign compute was 80.5 min; both Fix 3 attempts total 84.9 min.
  Cumulative recorded repairs/recognition were 117.5 min; a conservative
  further 5 min reserve covers development/verification work outside those
  invocations. Including earlier acceptance/profiling, the conservative
  overall study charge is about 2.22 h. Budget caps remain unchanged.
- The bootstrap took 33.2 min across invocations; do not use only its final
  invocation's 12.2 min as its cost. Pilots took 17.2 and 17.6 min, captured
  305/300 intervals, and completed 276 updates each (255 online, 21 stopped).
  Ordinary non-startup misses were 2/278 and 1/277. Final replay has 8 entries,
  with no pending updates and exactly-once retirement accounting.
- Review artifacts: `review/integrity.json`, `review/video-checks.json`, and
  `review/resource-forecast.json`. Audit verified 32 completed units across
  attempts, 1,898 frame blobs, 203 media files and two source archives with
  unchanged completion markers. All six clips decode and show motion.
- Conditional Replay/EWC processing throughput is 2.95 s/captured interval:
  four pairs x 1,200/arm would take about 7.9 h processing; six x 2,400 about
  23.6 h. These exclude additional FD cost, development, evaluation and
  closeout, and do not admit a study whose new-task learning gate is unmet.

## Reader-Requested Hard-Task Recording (2026-11-12)

The old `seed-8-B/scene.mp4` gallery clips are privileged scripted feasibility
runs, not learned-student runs. The latest Fix 1 version records success at
13.5 s. Original Fix 3 final hard evaluations instead all collided at
4.8--5.7 s; only the easy evaluation panel originally had video capture.

At the user's request, `numerical_experiment.picar_evaluation_video` recorded
a separate no-learning evaluation of student 193701's final checkpoint on
hard layout 195803. Output: `diagnostics/fix3-final-hard-video-v1` (completed).
The synchronized camera/top-down MP4 reproduced a collision at 7.23 s versus
5.30 s in the original trial. This is explicitly supplemental footage with
fresh real-time scheduling, not recovery of the original trial's footage.
All learner parameters, optimizer, Fisher, anchors, RNGs and counters were
checked unchanged. Six focused tests pass, the original campaign numerical
sources remain unchanged, and the GPU is free. The successful invocation took
22.8 s; a preceding sandbox-restricted CUDA load failed before any rollout.
Original results and completion seals are untouched; no main-study result
or treatment comparison was added. This separate CLI stays outside the
frozen campaign's source tree and accepts an optional model path as usual.

## Historical Fix 2 Check-In

**Fix 2 complete, stopped at the task/resource check-in (2026-11-09).**
`phase1/fix2-v2/orchestration/COMPLETED` seals the corrected campaign. All six
software deliverables are present; integrated acceptance passed **637 tests**.
The notebook is artifact-only and includes the full Fix 2 diagnostic section
and conclusion. No Phase 2--5, physical motion or scientific STM comparison
has started. No worker needs to remain running. Preserve the already-dirty
worktree; do not revert earlier implementations or artifacts.

- Contact-aligned generated scores are valid and separate absence from close
  approach, but strict far/intermediate/close ordering passed only 5/12
  development and 8/12 held-out pairs (80% guide unmet).
- Ported Qwen: 3/6 unobstructed successes. Longer grounded prompt: 0/6.
  Full obstacle task: 0/12 across both interfaces, all collisions. Teacher
  rollouts are accelerated diagnostics, not real-time-control admission.
  Fresh 20-layout validation was not admitted.
- Each real-time student/control pilot completed three episodes, 44 updates
  (28 online, 16 stopped drain/sleep), 36 retirements and zero non-startup
  fallbacks. Peak label backlog 17, final zero. Students were untrained;
  all episodes collided. These are execution tests, not learning results.
- Return/bin gradient checks pass with 41 bins. Retired-data sleep is
  implemented/default off and crash-tested. Pi hardware/speech interfaces
  have injected-input acceptance; real calibration/STT/actuation untested.
- Corrected campaign charged 17.9 minutes; both Fix 2 attempts 21.3 minutes;
  all Fix 1+2 repairs 31.1 minutes, below the three-hour repair cap.
- Updated conditional study forecasts: **21.4--30.8 h** nominal, or
  **11.6--17.2 h** at the smaller permitted scope. Notebook totals explicitly
  add 10.6 minutes of earlier acceptance/profiling omitted by the sealed
  forecast. Fit timings include cooperative waits; these are conditional
  serial forecasts, not readiness or compute approval.

Next decision: settle teacher/reward readiness and a study scope with the
user. Do not automatically start Phase 2. Completed `phase1_fix2 --resume`
must use the same configuration/model/source identity and only verifies/skips
the campaign. New numerical/role changes require a new campaign version.
Exact source snapshots are retained in both attempts under
`source-snapshots/verified-source-v1`; the completed corrected campaign also
has its final provenance source archive. Rebuild the notebook with the
artifact-only `picar.run report` command in README.

Closeout verified 60 completed units, three source archives, unchanged
completion markers and a completed-resume skip without importing Torch.
All eight notebook code cells execute artifact-only. Focused reporting tests
pass (24), all four preselected videos decode with motion, and the GPU has
no remaining compute process. Fix 1's section and the theory notebook retain
their original hashes. Report-only grouping/figure-label changes are outside
the frozen scientific source identity; all 45 scientific source files match.

**Recognition follow-up (2026-11-10):** at the user's request, the new
`visual_questions` entry point queried four saved initial images plus a
ball-absent control, six independent questions each. The separate immutable
run `diagnostics/visual-questions-v1` contains all 30 raw answers and a sealed
CSV (89.3 active seconds). Spontaneous red-sphere recognition passed on all
four positive images. Direct presence/location questions rejected the absent
control, while distance questions hallucinated its position. Apparent depth
relationships and metric distances remain unreliable. No main experiment
scope changed. Three focused unit tests pass; saved frames/CSV/seals verify,
and completed resume skips without importing Torch. The GPU is free.

**First Fix 2 attempt retained:** `phase1/fix2-v1` checkpointed a requested
stop after 201.8 active seconds, with 20 complete units. Software acceptance
passed 635 tests. Qwen often generated valid action/reward JSON inside a
single Markdown fence, which the initial strict parser rejected. Those
teacher rows are interface failures, not measured navigation failures.
The new parser accepts only bare JSON or one complete JSON fence, keeping
keys/numeric validation strict. The timing pilot now masks retired context
predecessors. Both corrections receive a new source/configuration version
`phase1-fix2-v2` under `phase1/fix2-v2`; never overwrite v1 artifacts.
All three Sol sidecars have finished and closed. New resource forecasting
uses measured generated-role, fit, Fisher and durable journal costs.

### Historical Planning And Prior Acceptance Notes

The following notes describe earlier states and are superseded by the
completed Fix 2 status above; they are retained for continuity.

**Planning update (2026-11-09):** the user requested a further amendment
as a separate **Phase 1 Fix 2** for review, with Sol to execute subsequently.
Read "Phase 1 Fix 2: Restore Dense Visual Rewards And The Robot Workflow"
in `plan19.md` before making changes. It is **planned, not implemented or
executed**. This turn changes documentation only; no experiment was launched.
The earlier unexecuted draft was nested under Fix 1; the user corrected that
numbering. Fix 1's specification, execution history and artifact names are
preserved. Append future material amendments rather than rewriting that work.

The draft restores generated 0--10 RGB reward scores, proposes explicit
`ball-contact-v1` success semantics and accumulated `dense-visual-v1` rewards,
and tests simple approach before the full obstacle task. It requires causal
conversation/coaching context, a public task countdown, return bounds/bin
resolution checks, and sustained queue/timing accounting. Historical safe-stop
and potential-shaping versions remain intact. The normalized joint likelihood,
STM FD and diagonal eviction-only EWC mathematics remain the same family;
new reward labels/scales and initialization need their own version.

All related corrections are explicit implementation deliverables. Item 5
implements default-off retired-data sleep with supplemental-rehearsal
accounting and exact resume tests; primary scientific conditions keep it off.
Item 6 implements the actual actuator/camera adapter and typed/speech event
bridge with injected hardware and recorded-input tests. Real calibration,
microphone use and physical actuation are not part of this acceptance run.

Expected additional active compute is 0.9--2.4 h, with 4--9 h of implementation
estimated separately. Keep Fix 2 charges distinct, counting them together
with Fix 1's 9.8 minutes against the existing three-hour repair envelope and
overall study budget. Proposed output family:
`phase1/fix2-v1`. There is no new runnable command yet; the existing
`phase1_fix --output .../fix1-v2 --resume` only verifies the old campaign.
After implementation/readiness, stop for the resource check-in; no automatic
Phase 2--5 or physical motion. The added software features do not authorize
additional scientific treatment arms or real-world deployment tests.

**Completed prior work:** Phase 1 Fix 1 is implemented and its two bounded campaigns are
complete: `phase1/fix1-v1` and `phase1/fix1-v2`. Native/split parity and the
revised stop/left/right instruction checks pass. Context-4 cooperative pilots
had zero fallbacks at .75/1/1.25 s; scripted feasibility passed 10/10 at .75/1 s
but only 8/10 at 1.25 s. These are two-update burst diagnostics, not sustained
online-load admission. Teacher navigation and the visual potential remain
unready. No fresh teacher validation or Phase 2--5 learning was launched.

Repair compute was 590.4 recorded seconds across both passes. A Tk backend
abort during v2 was recovered through `--resume` with Agg; completed units
were preserved/skipped and the incomplete short timing pilot retried. The
new notebook section and Plan 19 execution record describe both successes and
remaining blockers. The separate Fix 2 draft above addresses that scope decision;
its execution still awaits the user's next instruction.

New code: `role_repair.py` (versioned grounding, causal multi-image input,
FP32 answer readout, native reference/generation); `phase1_fix*.py` (bounded
resumable diagnostics and artifact-only reporting). `MemoryLearner.fit`
accepts a graph-safe `cooperate` callback; `ControlSession.update(cooperative=True)`
uses it and skips expired work before GPU inference. Parameters remain
unchanged at every yield; failed updates preserve actor exploration RNG
consumption. Multi-step events stop yielding before their first mutation.

`RunStore(..., checkpoint_policy="journal-v1")` is opt-in; default legacy
behavior stays unchanged. It retains append-only events and current/previous
full states plus explicit milestones. Journal resume must select the same
policy. Only superseded state payloads in incomplete runs are pruned after
durable CURRENT publication. Never prune completed data. The v2 provenance
unit includes a checksummed source archive and recovery notes.

Phase 0 acceptance passed, and the user subsequently authorized Phase 1 only,
followed by a resource check-in. Phase 1 diagnostics are finished on
2026-11-09, **but readiness gates failed**. The original Phase 1 suite passed
361 tests; the final Fix 1 regression suite passes **442 tests**. No Phase 2--5 learning or physical motor operations
were started. Do not start them automatically. All Phase 1 processes and
coding agents have exited; the GPU is free.

The measured whole-study ranges are **38.9--55.7 h** nominal (six pairs,
2,400 new transitions/arm), or **19.0--28.0 h** at the smaller permitted size
(four pairs, 1,200/arm). Neither is safely admitted under 20 hours. These
conditional engineering forecasts include evaluation/sleep/checkpoint I/O;
teacher rescue or more optimizer steps can increase them.

Report: [plan19_results.ipynb](plan19_results.ipynb), pre-rendered from artifacts.

`mathematical_overview.ipynb` must remain unchanged. Initial SHA-256:
`eae6e00ce327334cca56755714d1965f21e0ff1dc4e8d3d14487eaa2b7ec8487`.

The worktree was clean when this Phase 1 turn began. Current uncommitted
changes are the Phase 1 implementation, exact model optimizations, tests,
notebook and notes. Do not revert unrelated later user changes.

## Phase 1 Findings And Next Decision

- Main immutable campaign:
  `cache/numerical_experiment/picar/phase1/resource-v2`. Its `orchestration`
  directory is complete; separate `units/` retain nine CUDA probes, scene
  audit, role/control checks and two scope forecasts. Re-running this completed
  campaign verifies/skips it; changed diagnostics require new units/versions.
  Main campaign execution was 364 s, plus earlier probes and engineering/tests.
- Memory shortlist only: top-L=1, hidden 64, LTM/STM ranks 4/1, context 8,
  replay batch 1, one score draw and one FD probe, 160x120 input. Peak reserved
  7.11 GiB, headroom 3.85 GiB. Top-2, batch-4 and context-16 exhausted VRAM;
  top-4/batch-8 were skipped. This does not establish student competence.
- Cold inference .790 s, control fit 1.714 s, FD fit 1.980 s, full-context
  eviction Fisher .866 s, frozen roles ~.17 s each. One learner checkpoint
  is 8.22 MB; a durable transaction measured .056 s. Draw counts 2/4 and
  two FD probes were measured, not selected for efficacy.
- Exact opt-in frozen-prefix CPU memoization (two entries/256 MB bound)
  reuses only frozen computations within events; all trainable suffix and
  FD-endpoint gradients remain live. Probes clear caches before every event
  and use distinct new/replay inputs. Frozen role extraction now avoids
  computing discarded earlier RGB rows while preserving the final row's
  entire recorded text/action context. Equivalence and invalidation tests
  pass; initial uncached `resource-v1` remains retained.
- Privileged scripted controller passed 10/10 endpoint/mirrored layouts and
  camera/action mapping checks. Its synchronized clips were visually checked.
  It is never a source of unreported primary teacher demonstrations.
- Frozen Qwen: 0/2 A and 0/2 B teacher rollouts succeeded (all collided).
  Completion potential ranked collisions above stopped success. These small
  diagnostics identify an inadequate current role path, not a precise estimate
  of Qwen's general capability. Bootstrap must not claim retention of an
  unlearned skill. Next development needs bounded role/prompt/observation
  repairs before substantive learning, as allowed by the plan.
- Real-time worker reached 20 simulated seconds/4,800 physics ticks while
  two ~2.1 s updates ran. At a 1.25 s control period, 6/17 non-startup intervals
  used safe fallback (35.3%). Worker wall time was 22.68 s. This is not admission
  for continuous one-update-per-acquisition operation; improve/profile the
  scheduling envelope without pausing physics or fabricating policy labels.
- Storage: raw training records/frames project to 13.5 / 4.7 GB nominal/small,
  but every-full-snapshot retention projects to 1.55 TB / 393 GB for fresh
  training alone. A bounded checkpoint/event-journal policy and explicit
  archive root are needed before large work. Do not silently use the drive
  or delete anything under an existing COMPLETED marker. Current Phase 1
  artifacts occupy about 95 MB.
- No physical measurements supplied. No sim-to-real validation claimed.

Probes use model initialization seed 191101, simulated profile history seed
190101 and named learner streams from `resolved(recipe).seeds(0)`; source and
model-file checksums are in immutable unit provenance. Role rollouts use
seeds 4/5 in both endpoint domains; the live worker uses 191107.

The next conversation should settle task readiness repairs and the acceptable
compute envelope, not automatically launch a 39--56 h run. The smoke FD
coefficient remains uncalibrated for scientific use. Full production-stage
orchestration still belongs to later work.

## Delegation

| Slice | Requested model/effort | Agent | State |
|---|---|---|---|
| 0A/B and bounded numerical integration review | `gpt-6-astra`, `xhigh` | Kierkegaard | Complete; closed |
| 0C model/language wiring and 0F reporting | `gpt-6.1-sol`, `xhigh` | Hubble | Complete; closed |
| 0D/E robot, storage, independent worker and control | `gpt-6.1-sol`, `xhigh` | Goodall | Complete; closed |
| Configuration, learner, acceptance, CLI and handoff | Coordinator | Main thread | Accepted |

Worker token/credit usage is not exposed by the current tool response and is
therefore unknown. Do not infer usage from output length.

## Environment Notes

- Use the user's existing `~/.venv/bin/python`; do not upgrade the model stack.
- GPU: RTX 4070, 12 GB. PyTorch 2.10.0+cu128 sees CUDA outside the sandbox;
  sandbox-only `is_available=False` is not a driver failure.
- Qwen defaults to a pinned download retained in the project's ignored
  `cache/numerical_experiment/picar/models/`, independent of working directory.
  `--model-path` is an optional explicit reuse override; `--offline` forbids
  downloads. The default Hub route is unit-tested with a mocked download.
  Actual GPU acceptance used explicitly supplied existing weights and their
  verified file checksums, without downloading a duplicate copy.
- Installed PyBullet 3.2.7, Gymnasium 1.4.0, imageio 2.38.1 and
  imageio-ffmpeg 0.8.1. PyBullet's local source build used two compiler workers;
  physics code was unchanged. Torch/Transformers/bitsandbytes were not upgraded.
  `pip check` was clean after installation. Full versions are in run manifests.
- Phase 0 artifacts belong under `cache/numerical_experiment/picar/`. No
  private external-drive path should enter source or tracked configs.

## Next-Phase Checklist

1. Read `plan19.md` Phase 0 and `NUMERICAL_CONTRACT.md`.
2. Phase 1 authorization has been used; await the requested check-in before
   later learning. Its resource shortlist fits but task/deadline gates failed.
3. Use `preflight --cuda` after node changes. Context-8/batch-1 is profiled;
   context-8/batch-4 exhausted VRAM and is not an admitted recipe.
4. Establish physical mapping, scripted feasibility, teacher/evaluator skill,
   inference period, fallback rates, context and label eligibility before
   binding the real-time controller to scientific acquisition.
5. Calibrate FD strength by gradient ratios and trajectories, not the smoke
   default. Match retention in development before sealing fresh recipes.
6. Enforce cumulative campaign time/storage accounting in the stage scheduler,
   in addition to the implemented per-run quota and free-space admission.
   Pending/context bytes count; replay/sleep do not create new evidence.

## Acceptance Artifacts

Paths below are relative to `cache/numerical_experiment/picar/phase0/`:

- `acceptance-v3`: final immutable bundle. 280 tests passed;
  paired bootstrap/control/FD smoke and CUDA check passed. Total invocation
  was 52.52 s, including tests, loading and artifact work. Its summary is
  authoritative; child timing is subtracted from parent accounting to avoid
  double-counting in the report.
- `acceptance-v1` and `acceptance-v2`: earlier bundles retained. The final
  revision also executes notebook cells from the notebook's own directory.
- `qwen-acceptance-v1`: retained first diagnostic. Forward/update/Fisher worked,
  but reduced-precision top-block arithmetic did not support stable FD.
- `qwen-acceptance-v2`: corrected check. Across half/base/double epsilon,
  penalty max/min was 1.0472; gradient-norm ratio 1.0398; gradient cosines
  exceeded .9999. Both banks received gradients. Reserved memory was 6.715 GiB;
  inference .618 s, one update .517 s, eviction Fisher .179 s. The final bundle
  independently repeated the corrected check against its source snapshot.
- `visual-acceptance-v1`: synchronized fixed-seed ego/top-down video and PNGs,
  visually inspected. The top-down stream is never a learner input.

Qwen probes use one 64x48 image/history step, top-L=1, hidden size 16, and
processor limits 56x56--112x112. They do not admit the full production workload.
The CPU smoke uses accelerated physics and a fake teacher/zero potential.
These are software results, not robot competence or sample-efficiency results.

## Corrections Before Science

1. FP32 adapted Qwen suffix, rotary embeddings and final norm; frozen lower
   blocks remain BF16 and packed weights remain quantized. Small-output KL
   arithmetic uses FP64 to avoid cancellation near equality.
2. Each condition deep-copies bootstrap optimizer state. Fresh replica RNGs
   are distinct from bootstrap streams and paired between treatments; resumed
   streams retain their consumed state.
3. Zero-based record indices become observation counts for replay ages, giving
   the newest item age zero. Retired predecessors are masked in replay context.
4. Physics restore does not invent frame IDs. Completed artifacts also reject
   new child runs or frame stores beneath them.
5. Control mixtures accept float32 normalization roundoff but reject invalid
   distributions. No implicit steering-triggered forward motion remains.
6. Relative artifact paths resolve from the project, not the notebook's
   working directory. The resource inspector is named `preflight.py` to avoid
   shadowing Python's standard `profile` module during kernel startup.

Tests cover numerical identities, both-endpoint/both-bank gradients, frozen
roles, independent physics under blocked updates, delayed labels, exactly-once
retirement, and forced halts around action/label/optimizer/retirement commits.
No interrupted episode gets a fabricated zero return. Startup/missed-deadline
safe-neutral intervals are tagged, not fabricated Gaussian action labels.

## Entry Points And Scope

- Numerical contract: `NUMERICAL_CONTRACT.md`, `src/continual/picar_math.py`.
- Models and one-time recorded teacher KL: `models.py`, `teacher.py`.
- Likelihood/optimizer/FD/EWC integration: `learner.py`.
- Shared backend, independent clocked physics, physical client: `src/robotics/`.
- Maintained lightweight onboard service with fake-driver tests: `demo/picar/`.
- Real-time control/update ownership and bounded queues: `control.py`, `runtime.py`.
- Transactional artifacts/replay: `storage.py`, `schemas.py`.
- Acceptance trajectory, CLI and profiler: `engine.py`, `run.py`, `acceptance.py`,
  `preflight.py`, `qwen_acceptance.py`.
- Artifact-only statistics/notebook/video: `analysis.py`, `report.py`, `preview.py`.

The smoke runner deliberately rejects production configurations. Its short
deadlines, fake roles and accelerated physics must not become a research
recipe. `ControlSession` supplies the independent real-time acquisition and
update machinery for later stage runners; full scientific acquisition,
eligibility, calibration and study orchestration remain Phase 1 onward work.
Do not treat `configs/plan19.json` as a selected or resource-admitted recipe.

## Commands

Run from the repository root. Fresh-clone installation is in README; no other
checkout is required. Use new output names for changed code/configurations.

```bash
~/.venv/bin/python -m numerical_experiment.picar.run status \
  --output cache/numerical_experiment/picar/phase0

~/.venv/bin/python -m numerical_experiment.picar.run report \
  --output cache/numerical_experiment/picar/phase0

~/.venv/bin/python -m numerical_experiment.picar.preflight --cuda
```

The README acceptance command supports `--resume`. `run smoke` additionally
supports `--max-events` for recovery checks. `run stop --output <run-directory>`
requests a checkpoint-boundary stop; explicit smoke resume clears that request.
Reporting never unpickles checkpoints, trains, downloads, or repairs artifacts.
Fake-service tests bind localhost only and may need socket permission outside
a restrictive sandbox. No hardware adapter has been actuated or calibrated.
