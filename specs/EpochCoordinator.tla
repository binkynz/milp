-------------------------- MODULE EpochCoordinator --------------------------
(*
 * Formal model of the unified SolveDriver, ProgressPauses opening LP burst,
 * waves::run_waves water-filled root dispatch with lone-worker retry,
 * parallel tree-epoch budget truncation (barrier/settle.rs), and
 * epoch-synchronized parallel branch-and-cut coordination.
 *
 * Models:
 * 1. Opening LP ProgressPauses at fixed work marks [1_024, 2_048, 4_096]
 *    extending iff the certified bound rose or the prior mark was None,
 *    never reading remaining global budget.
 * 2. waves::run_waves canonical wave dispatch using next_wave_stop_caps and
 *    water_fill_stop_caps, stop-affected LP outcome classification
 *    (Cause::Budget / Cause::Numerical vs settled / Cause::Cancelled),
 *    strictly monotonic unique solve IDs per wave, stopping at the first
 *    stopped worker (dropping later outputs), ignoring stops on zero-planned
 *    idle workers, and lone-worker retry when cap /= actual_rem and
 *    (stopped \/ spent > actual_rem).
 * 3. barrier/settle.rs parallel tree-epoch truncation: worker 1 counts whole,
 *    later workers are cut when spent > left (left == 0 produces nothing;
 *    cut worker keeps only incumbents with found_sub_ticks <= left and reopens
 *    its owned node with Proven closure).
 * 4. W logical workers (1..W) running from BeforeLpGate through Node 0 into
 *    BranchAndCut with canonical barrier commit, restarts, and TreeMemoryLimit.
 *
 * Key properties:
 * - GlobalLowerBoundConservation, IncumbentMonotone, NoLostOpenNodes,
 *   BeforeLpGateInvariant, RootTailOffZerosFlags, DeterministicBarrierCommit,
 *   EventuallyTerminates.
 * - WavePrefixEquivalence: workers unaffected by the tighter limit settle
 *   identically under rem and 2*rem; barrier truncation preserves all earlier
 *   incumbents with identical stamps.
 * - NoPostStopSettlement: no worker after the first stopped active worker is
 *   ever settled; wave solve IDs are strictly monotonic and unique.
 * - LoneRetryTerminates: a lone retry runs with cap == actual_rem so it can
 *   never re-trigger retry on the same worker (bounded by wave length).
 * - PauseDecisionPrefixIndependent: ProgressPauses decisions depend only on
 *   bound history and spent work at fixed marks, never on remaining budget.
 *)

EXTENDS Integers, Naturals, Sequences, FiniteSets, TLC

CONSTANTS
    W,              \* Number of logical workers (1..3, e.g. 2)
    MaxEpochs,      \* Maximum epoch horizon (e.g. 3)
    MaxNodes,       \* Maximum node IDs in bounded horizon (e.g. 5)
    MaxRestarts,    \* Maximum formulation restart generations (e.g. 1)
    MemLimit,       \* Distributed tree memory limit M (e.g. 3)
    MaxBound        \* Maximum discrete bound value (e.g. 2)

VARIABLES
    coordPhase,              \* "Pauses" | "Waves" | "Search" | "Done"
    pauseState,              \* Opening LP ProgressPauses verification state
    waveState,               \* waves::run_waves dispatch/retry verification state
    status,                  \* "Running" | "Done" (tree coordinator status)
    stopReason,              \* "None" | "Completed" | "MemoryLimit" | "EpochLimit"
    driverStage,             \* "BeforeLp" | "Node0" | "BranchAndCut"
    rootCutStall,            \* 0..MaxRootStall consecutive low-gain root rounds
    rootFlagsZeroed,         \* BOOLEAN: root cut/heur flags cleared on B&C entry
    epoch,                   \* 1..MaxEpochs
    formulationGen,          \* 0..MaxRestarts
    globalLb,                \* 0..MaxBound
    globalIncumbent,         \* 0..(MaxBound + 1), where MaxBound + 1 = NoIncumbent
    committedMem,            \* 0..(MaxNodes + W * 2)
    nodes,                   \* Seq(NodeRecord), indexed by 1..Len(nodes)
    frontier,                \* SUBSET (1..MaxNodes) of open node IDs in NodeStore
    workerPhase,             \* [1..W -> {"Ready", "Working", "AtBarrier"}]
    workerTask,              \* [1..W -> TaskOrNone]
    workerOut,               \* [1..W -> WorkerDelta]
    arrivalOrder             \* Seq(1..W) recording intra-epoch barrier arrival order

vars == <<
    coordPhase, pauseState, waveState,
    status, stopReason, driverStage, rootCutStall, rootFlagsZeroed,
    epoch, formulationGen, globalLb, globalIncumbent, committedMem, nodes,
    frontier, workerPhase, workerTask, workerOut, arrivalOrder
>>

Workers == 1..W
NoIncumbent == MaxBound + 1
NoLimit == -1
NoBound == -1
MaxRootStall == 1
DriverStages == {"BeforeLp", "Node0", "BranchAndCut"}
TaskKinds == {"BeforeLp", "ParRoot", "NodeLp", "StrongBranching", "Cglp", "SubMip"}
NodeStates == {
    "Frontier", "Active", "Paused", "BufferedReturn",
    "BufferedBranch", "Branched", "Fathomed", "Subsumed"
}
LpOutcomes == {"Settled", "Cancelled", "Budget", "Numerical"}
PauseMarks == <<1024, 2048, 4096>>
PauseLimit1 == 2048
PauseLimit2 == 4096

NoneTask == [
    kind   |-> "None",
    nodeId |-> 0,
    lb     |-> 0,
    gen    |-> 0,
    paused |-> FALSE
]

EmptyOut == [
    incumbent |-> NoIncumbent,
    returned  |-> 0,
    spawned   |-> <<>>,
    branched  |-> 0,
    addedMem  |-> 0
]

-----------------------------------------------------------------------------
(* General helper operators *)

Min(a, b) == IF a <= b THEN a ELSE b
Max(a, b) == IF a >= b THEN a ELSE b

RECURSIVE SumSeq(_)
SumSeq(s) == IF Len(s) = 0 THEN 0 ELSE s[1] + SumSeq(Tail(s))

-----------------------------------------------------------------------------
(* worker_budget: water_fill_stop_caps, next_wave_stop_caps, stop-affected LP *)

RECURSIVE ActiveIndicesRec(_, _)
ActiveIndicesRec(caps, idx) ==
    IF idx > Len(caps) THEN <<>>
    ELSE IF caps[idx] > 0
         THEN <<idx>> \o ActiveIndicesRec(caps, idx + 1)
         ELSE ActiveIndicesRec(caps, idx + 1)

ActiveIndices(caps) == ActiveIndicesRec(caps, 1)

RECURSIVE SpreadSurplus(_, _, _, _, _)
SpreadSurplus(alloc, active, rank, base, extra) ==
    IF rank > Len(active) THEN alloc
    ELSE LET idx == active[rank]
             bonus == IF rank <= extra THEN 1 ELSE 0
         IN SpreadSurplus([alloc EXCEPT ![idx] = @ + base + bonus],
                          active, rank + 1, base, extra)

RECURSIVE TightWaterFill(_, _, _)
TightWaterFill(caps, active, rem) ==
    IF Len(active) = 0 \/ rem = 0
    THEN [i \in 1..Len(caps) |-> 0]
    ELSE LET k == Len(active)
             share == rem \div k
             settled == {rank \in 1..k : caps[active[rank]] <= share}
         IN IF settled = {}
            THEN LET base == rem \div k
                     extra == rem % k
                 IN [i \in 1..Len(caps) |->
                        IF \E r \in 1..k : active[r] = i
                        THEN LET r == CHOOSE r \in 1..k : active[r] = i
                             IN Min(caps[i], base + (IF r <= extra THEN 1 ELSE 0))
                        ELSE 0]
            ELSE LET spentHere == SumSeq([r \in 1..k |->
                                    IF caps[active[r]] <= share
                                    THEN caps[active[r]] ELSE 0])
                     nextActive == SelectSeq(active, LAMBDA idx : caps[idx] > share)
                     sub == TightWaterFill(caps, nextActive, rem - spentHere)
                 IN [i \in 1..Len(caps) |->
                        IF \E r \in 1..k : active[r] = i /\ caps[i] <= share
                        THEN caps[i]
                        ELSE sub[i]]

WaterFillStopCaps(planned, globalRem) ==
    IF globalRem = NoLimit
    THEN [i \in 1..Len(planned) |-> NoLimit]
    ELSE IF Len(planned) = 0 \/ globalRem = 0
    THEN [i \in 1..Len(planned) |-> 0]
    ELSE LET active == ActiveIndices(planned)
             totalPlanned == SumSeq(planned)
         IN IF Len(active) = 0
            THEN [i \in 1..Len(planned) |-> 0]
            ELSE IF totalPlanned <= globalRem
            THEN LET surplus == globalRem - totalPlanned
                     k == Len(active)
                     base == surplus \div k
                     extra == surplus % k
                 IN SpreadSurplus(planned, active, 1, base, extra)
            ELSE TightWaterFill(planned, active, globalRem)

RECURSIVE FittingCountRec(_, _, _, _)
FittingCountRec(planned, rem, idx, acc) ==
    IF idx > Len(planned) THEN idx - 1
    ELSE LET nextAcc == acc + planned[idx]
         IN IF rem = NoLimit \/ nextAcc <= rem
            THEN FittingCountRec(planned, rem, idx + 1, nextAcc)
            ELSE idx - 1

NextWaveStopCaps(planned, globalRem) ==
    IF Len(planned) = 0 THEN <<>>
    ELSE LET fitting == Max(1, FittingCountRec(planned, globalRem, 1, 0))
             wave == SubSeq(planned, 1, fitting)
         IN WaterFillStopCaps(wave, globalRem)

LpOutcomeMayBeStopAffected(outcome) ==
    outcome \in {"Budget", "Numerical"}

FrameStoppedByStopCap(plannedCap, stopCap, frameExpired, outcome) ==
    IF stopCap = NoLimit THEN FALSE
    ELSE stopCap < plannedCap /\ frameExpired /\ LpOutcomeMayBeStopAffected(outcome)

-----------------------------------------------------------------------------
(* ProgressPauses (par_root/opening/pauses.rs) *)

PauseResumeSubTicks(pausedAt, bound, spent) ==
    LET rising ==
            IF Len(pausedAt) = 0 THEN TRUE
            ELSE LET prev == pausedAt[Len(pausedAt)]
                 IN IF prev = NoBound THEN TRUE
                    ELSE IF bound = NoBound THEN FALSE
                    ELSE bound > prev
        nextIdx == Len(pausedAt) + 2
    IN IF nextIdx > Len(PauseMarks)
       THEN NoLimit
       ELSE LET left == Max(0, PauseMarks[nextIdx] - spent)
            IN IF rising /\ left > 0 THEN left ELSE NoLimit

ASSUME
    (* Exhaustively verify all four rising cases, final mark, and overrun. *)
    /\ PauseResumeSubTicks(<<>>, 0, 1024) = 1024
    /\ PauseResumeSubTicks(<<>>, NoBound, 1024) = 1024
    /\ PauseResumeSubTicks(<<NoBound>>, 0, 2048) = 2048
    /\ PauseResumeSubTicks(<<NoBound>>, NoBound, 2048) = 2048
    /\ PauseResumeSubTicks(<<0>>, 1, 2048) = 2048
    /\ PauseResumeSubTicks(<<1>>, 1, 2048) = NoLimit
    /\ PauseResumeSubTicks(<<0>>, NoBound, 2048) = NoLimit
    /\ PauseResumeSubTicks(<<0, 1>>, 2, 4096) = NoLimit
    /\ PauseResumeSubTicks(<<>>, 0, 2048) = NoLimit

EmptyPause == [
    stage     |-> "Done",
    step      |-> 0,
    hist1     |-> <<>>,
    hist2     |-> <<>>,
    active1   |-> FALSE,
    active2   |-> FALSE,
    nextCap1  |-> NoLimit,
    nextCap2  |-> NoLimit,
    rem1      |-> 0,
    rem2      |-> 0
]

InitPause == [
    stage     |-> "Running",
    step      |-> 0,
    hist1     |-> <<>>,
    hist2     |-> <<>>,
    active1   |-> TRUE,
    active2   |-> TRUE,
    nextCap1  |-> PauseMarks[1],
    nextCap2  |-> PauseMarks[1],
    rem1      |-> PauseLimit1,
    rem2      |-> PauseLimit2
]

StepPause ==
    /\ coordPhase = "Pauses"
    /\ pauseState.stage = "Running"
    /\ \E b \in {NoBound, 0, 1} :
        LET markIdx == pauseState.step + 1
            spent == PauseMarks[markIdx]
            prevSpent == IF markIdx = 1 THEN 0 ELSE PauseMarks[markIdx - 1]
            delta == spent - prevSpent
            nextRem1 == IF pauseState.active1 THEN Max(0, pauseState.rem1 - delta) ELSE 0
            nextRem2 == IF pauseState.active2 THEN Max(0, pauseState.rem2 - delta) ELSE 0
            (* Each run evaluates PauseResumeSubTicks independently from its own history. *)
            cap1 == IF pauseState.active1
                    THEN PauseResumeSubTicks(pauseState.hist1, b, spent)
                    ELSE NoLimit
            cap2 == IF pauseState.active2
                    THEN PauseResumeSubTicks(pauseState.hist2, b, spent)
                    ELSE NoLimit
            newHist1 == IF pauseState.active1 THEN Append(pauseState.hist1, b) ELSE pauseState.hist1
            newHist2 == IF pauseState.active2 THEN Append(pauseState.hist2, b) ELSE pauseState.hist2
            nextActive1 == pauseState.active1 /\ cap1 /= NoLimit /\ nextRem1 > 0 /\ markIdx < Len(PauseMarks)
            nextActive2 == pauseState.active2 /\ cap2 /= NoLimit /\ nextRem2 > 0 /\ markIdx < Len(PauseMarks)
            done == ~nextActive1 /\ ~nextActive2
        IN /\ (pauseState.active1 /\ pauseState.active2) => (cap1 = cap2)
           /\ IF done
              THEN /\ coordPhase' = "Waves"
                   /\ pauseState' = EmptyPause
                   /\ UNCHANGED <<waveState, status, stopReason, driverStage,
                                  rootCutStall, rootFlagsZeroed, epoch,
                                  formulationGen, globalLb, globalIncumbent,
                                  committedMem, nodes, frontier, workerPhase,
                                  workerTask, workerOut, arrivalOrder>>
              ELSE /\ pauseState' = [
                       stage    |-> "Running",
                       step     |-> markIdx,
                       hist1    |-> newHist1,
                       hist2    |-> newHist2,
                       active1  |-> nextActive1,
                       active2  |-> nextActive2,
                       nextCap1 |-> cap1,
                       nextCap2 |-> cap2,
                       rem1     |-> nextRem1,
                       rem2     |-> nextRem2
                      ]
                   /\ UNCHANGED <<coordPhase, waveState, status, stopReason,
                                  driverStage, rootCutStall, rootFlagsZeroed,
                                  epoch, formulationGen, globalLb, globalIncumbent,
                                  committedMem, nodes, frontier, workerPhase,
                                  workerTask, workerOut, arrivalOrder>>

-----------------------------------------------------------------------------
(* waves::run_waves dispatch, canonical settlement, and lone-worker retry *)

(* Pure wave execution oracle used to check WavePrefixEquivalence against 2*rem. *)
RunWorkerSim(plannedCap, stopCap, lpOutcome) ==
    IF plannedCap = 0
    THEN (* Empty frame expires at once and may report a raw stop (suppressed by waves.rs). *)
         [spent |-> 0, stopped |-> (lpOutcome \in {"Budget", "Numerical"} \/ stopCap = 0)]
    ELSE IF lpOutcome = "Settled"
    THEN (* Completes naturally at 1 unit (<= stopCap if >= 1), unaffected by stop cap. *)
         LET spent == IF stopCap = NoLimit THEN 1 ELSE Min(1, stopCap)
         IN [spent |-> spent, stopped |-> FALSE]
    ELSE LET spent == IF stopCap = NoLimit THEN plannedCap ELSE Min(plannedCap, stopCap)
             expired == stopCap /= NoLimit /\ spent = stopCap /\ stopCap < plannedCap
             rawStopped == FrameStoppedByStopCap(plannedCap, stopCap, expired, lpOutcome)
         IN [spent |-> spent, stopped |-> rawStopped]

RECURSIVE RunWavesPureRec(_, _, _, _, _, _, _, _, _)
RunWavesPureRec(planned, settleExtra, lpOutcome, settled, rem, retryLone, waveCaps, slot, acc) ==
    IF lpOutcome = "Cancelled" THEN acc
    ELSE IF slot = 0
    THEN IF settled >= Len(planned) THEN acc
         ELSE LET first == settled + 1
                  caps == IF retryLone
                          THEN <<rem>>
                          ELSE NextWaveStopCaps(SubSeq(planned, first, Len(planned)), rem)
              IN RunWavesPureRec(planned, settleExtra, lpOutcome,
                                 settled, rem, FALSE, caps, 1, acc)
    ELSE IF slot > Len(waveCaps)
    THEN RunWavesPureRec(planned, settleExtra, lpOutcome,
                         settled, rem, FALSE, <<>>, 0, acc)
    ELSE LET wid == settled + 1
             cap == waveCaps[slot]
             plan == planned[wid]
             res == RunWorkerSim(plan, cap, lpOutcome)
             stopped == res.stopped /\ plan /= 0
         IN IF rem /= NoLimit /\ cap /= NoLimit /\ cap /= rem
               /\ (stopped \/ res.spent > rem)
            THEN RunWavesPureRec(planned, settleExtra, lpOutcome,
                                 settled, rem, TRUE, <<>>, 0, acc)
            ELSE LET extra == IF wid = 1 THEN settleExtra ELSE 0
                     newRem == IF rem = NoLimit THEN NoLimit
                               ELSE Max(0, rem - (res.spent + extra))
                     entry == [wid |-> wid, spent |-> res.spent, stopped |-> stopped]
                     acc1 == Append(acc, entry)
                 IN IF stopped \/ newRem = 0
                    THEN acc1
                    ELSE RunWavesPureRec(planned, settleExtra, lpOutcome,
                                         settled + 1, newRem, FALSE, waveCaps, slot + 1, acc1)

RunWavesPure(planned, rem, settleExtra, lpOutcome) ==
    RunWavesPureRec(planned, settleExtra, lpOutcome, 0, rem, FALSE, <<>>, 0, <<>>)

ASSUME
    (* Zero-planned worker reporting a raw stop neither triggers retry nor ends the batch. *)
    RunWavesPure(<<0, 2>>, 4, 0, "Budget") =
        <<[wid |-> 1, spent |-> 0, stopped |-> FALSE],
          [wid |-> 2, spent |-> 2, stopped |-> FALSE]>>

EmptyWave == [
    stage               |-> "Idle",
    planned             |-> <<>>,
    settleExtra         |-> 0,
    lpOutcome           |-> "Settled",
    initRem             |-> 0,
    rem                 |-> 0,
    settled             |-> 0,
    settledSpent        |-> 0,
    retryLone           |-> FALSE,
    lastDispatchedRetry |-> FALSE,
    retryCount          |-> 0,
    retried             |-> {},
    waveFirst           |-> 1,
    waveCaps            |-> <<>>,
    waveSlot            |-> 1,
    lastCap             |-> NoLimit,
    stoppedAt           |-> 0,
    settledIds          |-> {},
    settledOut          |-> <<>>,
    solveId             |-> 0,
    dispatchCount       |-> 0,
    seenSolveIds        |-> {}
]

WaveConfigs ==
    {
        [planned |-> <<2, 2>>, rem |-> 2, extra |-> 0],
        [planned |-> <<2, 2>>, rem |-> 3, extra |-> 0],
        [planned |-> <<2, 2>>, rem |-> 4, extra |-> 1],
        [planned |-> <<0, 2>>, rem |-> 4, extra |-> 0]
    }

StartWaveBatch ==
    /\ coordPhase = "Waves"
    /\ waveState.stage = "Idle"
    /\ \E cfg \in WaveConfigs, out \in LpOutcomes :
        waveState' = [EmptyWave EXCEPT
            !.stage     = "Dispatch",
            !.planned   = cfg.planned,
            !.settleExtra = cfg.extra,
            !.lpOutcome = out,
            !.initRem   = cfg.rem,
            !.rem       = cfg.rem
        ]
    /\ UNCHANGED <<coordPhase, pauseState, status, stopReason, driverStage,
                   rootCutStall, rootFlagsZeroed, epoch, formulationGen,
                   globalLb, globalIncumbent, committedMem, nodes, frontier,
                   workerPhase, workerTask, workerOut, arrivalOrder>>

WaveDispatch ==
    /\ coordPhase = "Waves"
    /\ waveState.stage = "Dispatch"
    /\ LET first == waveState.settled + 1
           nextCaps == IF waveState.retryLone
                       THEN <<waveState.rem>>
                       ELSE NextWaveStopCaps(
                                SubSeq(waveState.planned, first, Len(waveState.planned)),
                                waveState.rem)
           nextId == waveState.solveId + 1
           (* Cancelled execute_epoch yields empty outputs and ends the batch (waves.rs). *)
           cancelled == waveState.lpOutcome = "Cancelled"
       IN waveState' = [waveState EXCEPT
            !.stage               = IF cancelled THEN "Done" ELSE "Settle",
            !.lastDispatchedRetry = waveState.retryLone,
            !.retryLone           = FALSE,
            !.waveFirst           = first,
            !.waveCaps            = IF cancelled THEN <<>> ELSE nextCaps,
            !.waveSlot            = 1,
            !.solveId             = nextId,
            !.dispatchCount       = @ + 1,
            !.seenSolveIds        = @ \cup {nextId}
          ]
    /\ UNCHANGED <<coordPhase, pauseState, status, stopReason, driverStage,
                   rootCutStall, rootFlagsZeroed, epoch, formulationGen,
                   globalLb, globalIncumbent, committedMem, nodes, frontier,
                   workerPhase, workerTask, workerOut, arrivalOrder>>

WaveSettleOne ==
    /\ coordPhase = "Waves"
    /\ waveState.stage = "Settle"
    /\ waveState.waveSlot <= Len(waveState.waveCaps)
    /\ LET wid == waveState.settled + 1
           cap == waveState.waveCaps[waveState.waveSlot]
           plan == waveState.planned[wid]
           res == RunWorkerSim(plan, cap, waveState.lpOutcome)
           (* Zero-planned worker never counts as stopped (waves.rs). *)
           stopped == res.stopped /\ plan /= 0
           needsRetry ==
               /\ waveState.rem /= NoLimit
               /\ cap /= NoLimit
               /\ cap /= waveState.rem
               /\ (stopped \/ res.spent > waveState.rem)
       IN IF needsRetry
          THEN (* Drop this worker and all later workers in the wave; retry alone. *)
               waveState' = [waveState EXCEPT
                   !.stage      = "Dispatch",
                   !.retryLone  = TRUE,
                   !.retryCount = @ + 1,
                   !.retried    = @ \cup {wid},
                   !.lastCap    = cap
               ]
          ELSE LET extra == IF wid = 1 THEN waveState.settleExtra ELSE 0
                   newRem == IF waveState.rem = NoLimit THEN NoLimit
                             ELSE Max(0, waveState.rem - (res.spent + extra))
                   entry == [wid |-> wid, spent |-> res.spent, stopped |-> stopped]
                   newOut == Append(waveState.settledOut, entry)
                   newStoppedAt == IF stopped /\ waveState.stoppedAt = 0
                                   THEN wid ELSE waveState.stoppedAt
                   newSettled == waveState.settled + 1
                   newIds == waveState.settledIds \cup {wid}
                   batchDone == stopped \/ newRem = 0 \/ newSettled >= Len(waveState.planned)
                   nextStage == IF batchDone THEN "Done"
                                ELSE IF waveState.waveSlot >= Len(waveState.waveCaps)
                                THEN "Dispatch"
                                ELSE "Settle"
               IN waveState' = [waveState EXCEPT
                    !.stage        = nextStage,
                    !.rem          = newRem,
                    !.settled      = newSettled,
                    !.settledSpent = @ + res.spent + extra,
                    !.lastCap      = cap,
                    !.stoppedAt    = newStoppedAt,
                    !.settledIds   = newIds,
                    !.settledOut   = newOut,
                    !.waveSlot     = @ + 1
                  ]
    /\ UNCHANGED <<coordPhase, pauseState, status, stopReason, driverStage,
                   rootCutStall, rootFlagsZeroed, epoch, formulationGen,
                   globalLb, globalIncumbent, committedMem, nodes, frontier,
                   workerPhase, workerTask, workerOut, arrivalOrder>>

FinishWavePhase ==
    /\ coordPhase = "Waves"
    /\ waveState.stage = "Done"
    /\ coordPhase' = "Search"
    /\ waveState' = EmptyWave
    /\ UNCHANGED <<pauseState, status, stopReason, driverStage, rootCutStall,
                   rootFlagsZeroed, epoch, formulationGen, globalLb,
                   globalIncumbent, committedMem, nodes, frontier,
                   workerPhase, workerTask, workerOut, arrivalOrder>>

-----------------------------------------------------------------------------
(* barrier/settle.rs: parallel tree-epoch budget truncation *)

RECURSIVE SettleEpochRec(_, _, _, _, _)
SettleEpochRec(results, limit, idx, ahead, acc) ==
    IF idx > Len(results) THEN acc
    ELSE LET r == results[idx]
             left == Max(0, limit - ahead)
         IN IF ahead = 0 \/ r.spent <= left
            THEN (* Worker counts whole and preserves its own closure. *)
                 LET entry == [
                        wid      |-> r.wid,
                        charged  |-> r.spent,
                        keptIncs |-> r.incs,
                        reopened |-> FALSE,
                        closure  |-> r.closure
                     ]
                 IN SettleEpochRec(results, limit, idx + 1, ahead + r.spent,
                                   Append(acc, entry))
            ELSE (* Cut worker: left == 0 produces nothing; keeps found <= left; reopens node. *)
                 LET kept == IF left = 0 THEN <<>>
                             ELSE SelectSeq(r.incs, LAMBDA f : f <= left)
                     entry == [
                        wid      |-> r.wid,
                        charged  |-> left,
                        keptIncs |-> kept,
                        reopened |-> TRUE,
                        closure  |-> "Proven"
                     ]
                 IN SettleEpochRec(results, limit, idx + 1, limit,
                                   Append(acc, entry))

SettleWithinLimit(results, limit) ==
    IF limit = NoLimit
    THEN [i \in 1..Len(results) |-> [
            wid      |-> results[i].wid,
            charged  |-> results[i].spent,
            keptIncs |-> results[i].incs,
            reopened |-> FALSE,
            closure  |-> results[i].closure
         ]]
    ELSE SettleEpochRec(results, limit, 1, 0, <<>>)

SampleTreeEpochResults ==
    <<
        [wid |-> 1, spent |-> 2, incs |-> <<0, 1, 2>>, closure |-> "Proven"],
        [wid |-> 2, spent |-> 2, incs |-> <<0, 1, 2>>, closure |-> "Unproved"],
        [wid |-> 3, spent |-> 2, incs |-> <<0, 1, 2>>, closure |-> "Unproved"]
    >>

SettleTruncationValid ==
    \A lim \in 1..5 :
        LET s1 == SettleWithinLimit(SampleTreeEpochResults, lim)
            s2 == SettleWithinLimit(SampleTreeEpochResults, 2 * lim)
        IN /\ \A i \in 1..Len(s1) :
                /\ (s1[i].charged = 0 /\ s1[i].reopened) => s1[i].keptIncs = <<>>
                /\ s1[i].reopened => s1[i].closure = "Proven"
                /\ (~s1[i].reopened) =>
                    /\ ~s2[i].reopened
                    /\ s1[i].keptIncs = s2[i].keptIncs
                    /\ s1[i].closure = SampleTreeEpochResults[i].closure
                /\ \A j \in 1..Len(s1[i].keptIncs) :
                    /\ s1[i].keptIncs[j] <= s1[i].charged
                    /\ j <= Len(s2[i].keptIncs)
                    /\ s1[i].keptIncs[j] = s2[i].keptIncs[j]

-----------------------------------------------------------------------------
(* Tree coordinator helper operators *)

NodeOwningKind(k) == k \in {"NodeLp", "StrongBranching", "Cglp"}

TaskOwnsNode(t, nid) ==
    /\ t.kind /= "None"
    /\ NodeOwningKind(t.kind)
    /\ t.nodeId = nid

PickBestNode(nds, fset) ==
    CHOOSE id \in fset :
        \A other \in fset :
            \/ nds[id].lb < nds[other].lb
            \/ (nds[id].lb = nds[other].lb /\ id <= other)

SumOutMem(outFn) ==
    (IF W >= 1 THEN outFn[1].addedMem ELSE 0)
    + (IF W >= 2 THEN outFn[2].addedMem ELSE 0)
    + (IF W >= 3 THEN outFn[3].addedMem ELSE 0)

BestOutIncumbent(outFn) ==
    LET i1 == IF W >= 1 THEN outFn[1].incumbent ELSE NoIncumbent
        i2 == IF W >= 2 THEN outFn[2].incumbent ELSE NoIncumbent
        i3 == IF W >= 3 THEN outFn[3].incumbent ELSE NoIncumbent
    IN Min(i1, Min(i2, i3))

MinSet(S, fallback) ==
    IF S = {} THEN fallback
    ELSE CHOOSE x \in S : \A y \in S : x <= y

SpawnedForWorker(w, newInc, newGen, outFn) ==
    IF w > W \/ outFn[w].branched = 0 THEN <<>>
    ELSE LET c1 == outFn[w].spawned[1]
             c2 == outFn[w].spawned[2]
         IN (IF c1 < newInc THEN <<[lb |-> c1, gen |-> newGen]>> ELSE <<>>)
            \o (IF c2 < newInc THEN <<[lb |-> c2, gen |-> newGen]>> ELSE <<>>)

AllSpawnedSpecs(newInc, newGen, outFn) ==
    SpawnedForWorker(1, newInc, newGen, outFn)
    \o SpawnedForWorker(2, newInc, newGen, outFn)
    \o SpawnedForWorker(3, newInc, newGen, outFn)

RECURSIVE FoldInc(_, _, _, _)
FoldInc(outFn, order, idx, cur) ==
    IF idx > Len(order) THEN cur
    ELSE FoldInc(outFn, order, idx + 1, Min(cur, outFn[order[idx]].incumbent))

RECURSIVE FoldMem(_, _, _, _)
FoldMem(outFn, order, idx, cur) ==
    IF idx > Len(order) THEN cur
    ELSE FoldMem(outFn, order, idx + 1, cur + outFn[order[idx]].addedMem)

RECURSIVE FoldSpawnedSpecs(_, _, _, _, _)
FoldSpawnedSpecs(newInc, newGen, outFn, order, idx) ==
    IF idx > Len(order) THEN <<>>
    ELSE SpawnedForWorker(order[idx], newInc, newGen, outFn)
         \o FoldSpawnedSpecs(newInc, newGen, outFn, order, idx + 1)

CountBoundInSpecs(specs, b) ==
    Cardinality({i \in 1..Len(specs) : specs[i].lb = b})

CanonicalBarrierOutcome(inp) ==
    LET newInc == Min(inp.globalIncumbent, BestOutIncumbent(inp.workerOut))
        newMem == inp.committedMem + SumOutMem(inp.workerOut)
        specs == AllSpawnedSpecs(newInc, inp.formulationGen, inp.workerOut)
        baseLen == Len(inp.nodes)
        room == MaxNodes - baseLen
        keptCount == Min(Len(specs), room)
        spawnIds == {baseLen + j : j \in 1..keptCount}
        retSurvived == {inp.workerOut[w].returned : w \in
                            {k \in Workers :
                                /\ inp.workerOut[k].returned > 0
                                /\ inp.nodes[inp.workerOut[k].returned].lb < newInc}}
        keptPausedWorkers == {w \in Workers :
                                /\ inp.workerTask[w].kind /= "None"
                                /\ inp.workerTask[w].paused
                                /\ (~NodeOwningKind(inp.workerTask[w].kind) \/
                                    inp.workerTask[w].lb < newInc)}
        prunedPausedNodes == {inp.workerTask[w].nodeId : w \in
                                {k \in Workers :
                                    /\ inp.workerTask[k].kind /= "None"
                                    /\ inp.workerTask[k].paused
                                    /\ NodeOwningKind(inp.workerTask[k].kind)
                                    /\ inp.workerTask[k].lb >= newInc}}
        retFathomed == {inp.workerOut[w].returned : w \in
                            {k \in Workers :
                                /\ inp.workerOut[k].returned > 0
                                /\ inp.nodes[inp.workerOut[k].returned].lb >= newInc}}
        branchedParents == {inp.workerOut[w].branched : w \in
                                {k \in Workers : inp.workerOut[k].branched > 0}}
        keptFrontBase == {i \in inp.frontier : inp.nodes[i].lb < newInc} \cup retSurvived
        keptFront == keptFrontBase \cup spawnIds
        fathomedSet == {i \in inp.frontier : inp.nodes[i].lb >= newInc}
                       \cup retFathomed
                       \cup prunedPausedNodes
        anyOpen == keptFront /= {} \/
                   (\E w \in keptPausedWorkers : NodeOwningKind(inp.workerTask[w].kind))
        minOpen == Min(
                    MinSet({inp.nodes[i].lb : i \in keptFrontBase} \cup
                           {specs[j].lb : j \in 1..keptCount}, NoIncumbent),
                    MinSet({inp.workerTask[w].lb : w \in
                                {k \in keptPausedWorkers : NodeOwningKind(inp.workerTask[k].kind)}},
                           NoIncumbent))
        newLb ==
            IF anyOpen
            THEN Max(inp.globalLb, minOpen)
            ELSE IF newInc <= MaxBound THEN newInc ELSE MaxBound
        stop ==
            IF ~anyOpen THEN "Completed"
            ELSE IF newMem >= MemLimit THEN "MemoryLimit"
            ELSE IF inp.epoch = MaxEpochs THEN "EpochLimit"
            ELSE "None"
        nextGen ==
            IF stop = "None" /\ inp.restartMode /= "None"
            THEN inp.formulationGen + 1
            ELSE inp.formulationGen
        pausedNodeIds == {inp.workerTask[w].nodeId : w \in
                            {k \in keptPausedWorkers : NodeOwningKind(inp.workerTask[k].kind)}}
        subsumedSet ==
            IF stop = "None" /\ inp.restartMode = "RestartRoot"
            THEN keptFrontBase \cup pausedNodeIds
            ELSE {}
        updatedBase == [i \in 1..baseLen |->
            IF i \in subsumedSet
            THEN [inp.nodes[i] EXCEPT !.state = "Subsumed", !.owner = 0]
            ELSE IF i \in fathomedSet
            THEN [inp.nodes[i] EXCEPT !.state = "Fathomed", !.owner = 0]
            ELSE IF i \in branchedParents
            THEN [inp.nodes[i] EXCEPT !.state = "Branched", !.owner = 0]
            ELSE IF i \in retSurvived
            THEN [inp.nodes[i] EXCEPT !.state = "Frontier", !.owner = 0, !.gen = nextGen]
            ELSE IF stop = "None" /\ inp.restartMode = "CleanFrontier" /\ i \in (keptFrontBase \cup pausedNodeIds)
            THEN [inp.nodes[i] EXCEPT !.state = "Frontier", !.owner = 0, !.gen = nextGen]
            ELSE inp.nodes[i]]
        spawnRecs == [j \in 1..keptCount |-> [
            id    |-> baseLen + j,
            lb    |-> specs[j].lb,
            gen   |-> nextGen,
            state |-> IF stop = "None" /\ inp.restartMode = "RestartRoot"
                      THEN "Subsumed"
                      ELSE "Frontier",
            owner |-> 0
        ]]
        allNodes0 == updatedBase \o spawnRecs
        hasBranched == branchedParents /= {} \/ Len(allNodes0) > 1
        nextStage ==
            IF inp.restartMode = "RestartRoot" /\ stop = "None" THEN "Node0"
            ELSE IF hasBranched \/ inp.driverStage = "BranchAndCut" THEN "BranchAndCut"
            ELSE IF inp.driverStage = "BeforeLp" THEN "Node0"
            ELSE IF newLb > inp.globalLb THEN "Node0"
            ELSE IF inp.rootCutStall < MaxRootStall THEN "Node0"
            ELSE "BranchAndCut"
        nextStall ==
            IF inp.restartMode = "RestartRoot" /\ stop = "None" THEN 0
            ELSE IF nextStage /= "Node0" THEN inp.rootCutStall
            ELSE IF inp.driverStage = "BeforeLp" THEN 0
            ELSE IF newLb > inp.globalLb THEN 0
            ELSE inp.rootCutStall + 1
        nextFlagsZeroed == (nextStage = "BranchAndCut")
        retainPaused(w) ==
            /\ w \in keptPausedWorkers
            /\ (NodeOwningKind(inp.workerTask[w].kind) \/
                (inp.workerTask[w].kind = "ParRoot" => nextStage = "Node0"))
    IN IF stop /= "None"
       THEN [
            status          |-> "Done",
            stopReason      |-> stop,
            driverStage     |-> nextStage,
            rootCutStall    |-> nextStall,
            rootFlagsZeroed |-> nextFlagsZeroed,
            epoch           |-> inp.epoch,
            formulationGen  |-> inp.formulationGen,
            globalLb        |-> newLb,
            globalInc       |-> newInc,
            committedMem    |-> newMem,
            nodes           |-> allNodes0,
            frontier        |-> keptFront,
            tasks           |-> [w \in Workers |->
                                    IF retainPaused(w) THEN inp.workerTask[w] ELSE NoneTask]
       ]
       ELSE IF inp.restartMode = "None"
       THEN [
            status          |-> "Running",
            stopReason      |-> "None",
            driverStage     |-> nextStage,
            rootCutStall    |-> nextStall,
            rootFlagsZeroed |-> nextFlagsZeroed,
            epoch           |-> inp.epoch + 1,
            formulationGen  |-> inp.formulationGen,
            globalLb        |-> newLb,
            globalInc       |-> newInc,
            committedMem    |-> newMem,
            nodes           |-> allNodes0,
            frontier        |-> keptFront,
            tasks           |-> [w \in Workers |->
                                    IF retainPaused(w) THEN inp.workerTask[w] ELSE NoneTask]
       ]
       ELSE IF inp.restartMode = "CleanFrontier"
       THEN [
            status          |-> "Running",
            stopReason      |-> "None",
            driverStage     |-> nextStage,
            rootCutStall    |-> nextStall,
            rootFlagsZeroed |-> nextFlagsZeroed,
            epoch           |-> inp.epoch + 1,
            formulationGen  |-> nextGen,
            globalLb        |-> newLb,
            globalInc       |-> newInc,
            committedMem    |-> newMem,
            nodes           |-> allNodes0,
            frontier        |-> keptFront \cup pausedNodeIds,
            tasks           |-> [w \in Workers |-> NoneTask]
       ]
       ELSE LET newRootId == baseLen + keptCount + 1
                newRoot == [id |-> newRootId, lb |-> newLb, gen |-> nextGen,
                            state |-> "Frontier", owner |-> 0]
            IN [
                status          |-> "Running",
                stopReason      |-> "None",
                driverStage     |-> "Node0",
                rootCutStall    |-> 0,
                rootFlagsZeroed |-> FALSE,
                epoch           |-> inp.epoch + 1,
                formulationGen  |-> nextGen,
                globalLb        |-> newLb,
                globalInc       |-> newInc,
                committedMem    |-> 1,
                nodes           |-> Append(allNodes0, newRoot),
                frontier        |-> {newRootId},
                tasks           |-> [w \in Workers |-> NoneTask]
            ]

-----------------------------------------------------------------------------
(* Type invariant and initial state *)

WorkerOutOK(out) ==
    /\ out.incumbent \in 0..NoIncumbent
    /\ out.returned \in 0..MaxNodes
    /\ Len(out.spawned) <= 2
    /\ \A i \in 1..Len(out.spawned) : out.spawned[i] \in 0..MaxBound
    /\ out.branched \in 0..MaxNodes
    /\ out.addedMem \in 0..2

TypeOK ==
    /\ coordPhase \in {"Pauses", "Waves", "Search", "Done"}
    /\ pauseState.stage \in {"Running", "Done"}
    /\ Len(pauseState.hist1) <= Len(PauseMarks)
    /\ Len(pauseState.hist2) <= Len(PauseMarks)
    /\ waveState.stage \in {"Idle", "Dispatch", "Settle", "Done"}
    /\ waveState.lpOutcome \in LpOutcomes
    /\ waveState.retryLone \in BOOLEAN
    /\ waveState.stoppedAt \in 0..Len(waveState.planned)
    /\ waveState.dispatchCount = Cardinality(waveState.seenSolveIds)
    /\ status \in {"Running", "Done"}
    /\ stopReason \in {"None", "Completed", "MemoryLimit", "EpochLimit"}
    /\ driverStage \in DriverStages
    /\ rootCutStall \in 0..MaxRootStall
    /\ rootFlagsZeroed \in BOOLEAN
    /\ epoch \in 1..MaxEpochs
    /\ formulationGen \in 0..MaxRestarts
    /\ globalLb \in 0..MaxBound
    /\ globalIncumbent \in 0..NoIncumbent
    /\ committedMem \in 0..(MaxNodes + W * 2)
    /\ Len(nodes) \in 1..MaxNodes
    /\ \A i \in 1..Len(nodes) :
        /\ nodes[i].id \in 1..MaxNodes
        /\ nodes[i].lb \in 0..MaxBound
        /\ nodes[i].gen \in 0..MaxRestarts
        /\ nodes[i].state \in NodeStates
        /\ nodes[i].owner \in 0..W
    /\ frontier \subseteq 1..Len(nodes)
    /\ workerPhase \in [Workers -> {"Ready", "Working", "AtBarrier"}]
    /\ \A w \in Workers :
        /\ workerTask[w].kind \in TaskKinds \cup {"None"}
        /\ workerTask[w].nodeId \in 0..MaxNodes
        /\ workerTask[w].lb \in 0..MaxBound
        /\ workerTask[w].gen \in 0..MaxRestarts
        /\ workerTask[w].paused \in BOOLEAN
    /\ \A w \in Workers : WorkerOutOK(workerOut[w])
    /\ Len(arrivalOrder) <= W
    /\ \A i \in 1..Len(arrivalOrder) : arrivalOrder[i] \in Workers

Init ==
    /\ coordPhase      = "Pauses"
    /\ pauseState      = InitPause
    /\ waveState       = EmptyWave
    /\ \E carried \in BOOLEAN :
        /\ driverStage     = IF carried THEN "Node0" ELSE "BeforeLp"
        /\ globalIncumbent = IF carried THEN MaxBound ELSE NoIncumbent
    /\ status          = "Running"
    /\ stopReason      = "None"
    /\ rootCutStall    = 0
    /\ rootFlagsZeroed = FALSE
    /\ epoch           = 1
    /\ formulationGen  = 0
    /\ globalLb        = 0
    /\ committedMem    = 1
    /\ nodes           = <<[id |-> 1, lb |-> 0, gen |-> 0, state |-> "Frontier", owner |-> 0]>>
    /\ frontier        = {1}
    /\ workerPhase     = [w \in Workers |-> "Ready"]
    /\ workerTask      = [w \in Workers |-> NoneTask]
    /\ workerOut       = [w \in Workers |-> EmptyOut]
    /\ arrivalOrder    = <<>>

-----------------------------------------------------------------------------
(* Intra-epoch worker transitions (Search phase) *)

ClaimFrontierNode(w) ==
    /\ coordPhase = "Search"
    /\ status = "Running"
    /\ workerPhase[w] = "Ready"
    /\ workerTask[w].kind = "None"
    /\ frontier /= {}
    /\ LET nid == PickBestNode(nodes, frontier)
           kinds == IF driverStage = "BeforeLp"
                    THEN {"NodeLp"}
                    ELSE {"NodeLp", "StrongBranching", "Cglp"}
       IN \E k \in kinds :
            /\ frontier'    = frontier \ {nid}
            /\ nodes'       = [nodes EXCEPT ![nid] = [@ EXCEPT !.state = "Active", !.owner = w]]
            /\ workerPhase' = [workerPhase EXCEPT ![w] = "Working"]
            /\ workerTask'  = [workerTask EXCEPT ![w] = [
                                    kind   |-> k,
                                    nodeId |-> nid,
                                    lb     |-> nodes[nid].lb,
                                    gen    |-> formulationGen,
                                    paused |-> FALSE]]
    /\ UNCHANGED <<coordPhase, pauseState, waveState, status, stopReason,
                   driverStage, rootCutStall, rootFlagsZeroed, epoch,
                   formulationGen, globalLb, globalIncumbent, committedMem,
                   workerOut, arrivalOrder>>

StartAuxTask(w) ==
    /\ coordPhase = "Search"
    /\ status = "Running"
    /\ workerPhase[w] = "Ready"
    /\ workerTask[w].kind = "None"
    /\ LET allowed ==
            IF driverStage = "BeforeLp" THEN {"BeforeLp"}
            ELSE IF driverStage = "Node0" /\ ~rootFlagsZeroed THEN {"ParRoot", "SubMip"}
            ELSE {"SubMip"}
       IN \E k \in allowed :
            /\ workerPhase' = [workerPhase EXCEPT ![w] = "Working"]
            /\ workerTask'  = [workerTask EXCEPT ![w] = [
                                    kind   |-> k,
                                    nodeId |-> 0,
                                    lb     |-> globalLb,
                                    gen    |-> formulationGen,
                                    paused |-> FALSE]]
    /\ UNCHANGED <<coordPhase, pauseState, waveState, status, stopReason,
                   driverStage, rootCutStall, rootFlagsZeroed, epoch,
                   formulationGen, globalLb, globalIncumbent, committedMem,
                   nodes, frontier, workerOut, arrivalOrder>>

ResumePausedTask(w) ==
    /\ coordPhase = "Search"
    /\ status = "Running"
    /\ workerPhase[w] = "Ready"
    /\ workerTask[w].kind /= "None"
    /\ workerTask[w].paused
    /\ workerPhase' = [workerPhase EXCEPT ![w] = "Working"]
    /\ workerTask'  = [workerTask EXCEPT ![w] = [@ EXCEPT !.paused = FALSE]]
    /\ nodes'       = IF NodeOwningKind(workerTask[w].kind)
                      THEN [nodes EXCEPT ![workerTask[w].nodeId] =
                                [@ EXCEPT !.state = "Active"]]
                      ELSE nodes
    /\ UNCHANGED <<coordPhase, pauseState, waveState, status, stopReason,
                   driverStage, rootCutStall, rootFlagsZeroed, epoch,
                   formulationGen, globalLb, globalIncumbent, committedMem,
                   frontier, workerOut, arrivalOrder>>

WorkerIdle(w) ==
    /\ coordPhase = "Search"
    /\ status = "Running"
    /\ workerPhase[w] = "Ready"
    /\ workerTask[w].kind = "None"
    /\ workerPhase'  = [workerPhase EXCEPT ![w] = "AtBarrier"]
    /\ arrivalOrder' = Append(arrivalOrder, w)
    /\ UNCHANGED <<coordPhase, pauseState, waveState, status, stopReason,
                   driverStage, rootCutStall, rootFlagsZeroed, epoch,
                   formulationGen, globalLb, globalIncumbent, committedMem,
                   nodes, frontier, workerTask, workerOut>>

YieldTask(w) ==
    /\ coordPhase = "Search"
    /\ status = "Running"
    /\ workerPhase[w] = "Working"
    /\ workerTask[w].kind /= "None"
    /\ workerTask[w].kind /= "BeforeLp"
    /\ workerPhase'  = [workerPhase EXCEPT ![w] = "AtBarrier"]
    /\ workerTask'   = [workerTask EXCEPT ![w] = [@ EXCEPT !.paused = TRUE]]
    /\ arrivalOrder' = Append(arrivalOrder, w)
    /\ nodes'        = IF NodeOwningKind(workerTask[w].kind)
                       THEN [nodes EXCEPT ![workerTask[w].nodeId] =
                                [@ EXCEPT !.state = "Paused"]]
                       ELSE nodes
    /\ UNCHANGED <<coordPhase, pauseState, waveState, status, stopReason,
                   driverStage, rootCutStall, rootFlagsZeroed, epoch,
                   formulationGen, globalLb, globalIncumbent, committedMem,
                   frontier, workerOut>>

ReturnOrTightenNodeTask(w) ==
    /\ coordPhase = "Search"
    /\ status = "Running"
    /\ workerPhase[w] = "Working"
    /\ NodeOwningKind(workerTask[w].kind)
    /\ LET t == workerTask[w]
           nid == t.nodeId
       IN \E newLb \in t.lb..MaxBound :
            /\ nodes'        = [nodes EXCEPT ![nid] =
                                [@ EXCEPT !.lb = newLb, !.state = "BufferedReturn"]]
            /\ workerTask'   = [workerTask EXCEPT ![w] = NoneTask]
            /\ workerOut'    = [workerOut EXCEPT ![w] = [@ EXCEPT !.returned = nid]]
            /\ workerPhase'  = [workerPhase EXCEPT ![w] = "AtBarrier"]
            /\ arrivalOrder' = Append(arrivalOrder, w)
    /\ UNCHANGED <<coordPhase, pauseState, waveState, status, stopReason,
                   driverStage, rootCutStall, rootFlagsZeroed, epoch,
                   formulationGen, globalLb, globalIncumbent, committedMem,
                   frontier>>

FathomNodeTask(w) ==
    /\ coordPhase = "Search"
    /\ status = "Running"
    /\ workerPhase[w] = "Working"
    /\ NodeOwningKind(workerTask[w].kind)
    /\ LET nid == workerTask[w].nodeId
       IN /\ nodes'        = [nodes EXCEPT ![nid] = [@ EXCEPT !.state = "Fathomed", !.owner = 0]]
          /\ workerTask'   = [workerTask EXCEPT ![w] = NoneTask]
          /\ workerPhase'  = [workerPhase EXCEPT ![w] = "AtBarrier"]
          /\ arrivalOrder' = Append(arrivalOrder, w)
    /\ UNCHANGED <<coordPhase, pauseState, waveState, status, stopReason,
                   driverStage, rootCutStall, rootFlagsZeroed, epoch,
                   formulationGen, globalLb, globalIncumbent, committedMem,
                   frontier, workerOut>>

FinishWithIncumbent(w) ==
    /\ coordPhase = "Search"
    /\ status = "Running"
    /\ workerPhase[w] = "Working"
    /\ workerTask[w].kind \in {"BeforeLp", "ParRoot", "NodeLp", "SubMip"}
    /\ LET t == workerTask[w]
           minCand == Max(globalLb, t.lb)
       IN \E cand \in minCand..MaxBound :
            /\ cand < globalIncumbent
            /\ workerOut' = [workerOut EXCEPT ![w] =
                                [@ EXCEPT !.incumbent = Min(@, cand)]]
            /\ workerTask'   = [workerTask EXCEPT ![w] = NoneTask]
            /\ workerPhase'  = [workerPhase EXCEPT ![w] = "AtBarrier"]
            /\ arrivalOrder' = Append(arrivalOrder, w)
            /\ nodes'        = IF t.kind = "NodeLp"
                               THEN [nodes EXCEPT ![t.nodeId] =
                                        [@ EXCEPT !.state = "Fathomed", !.owner = 0]]
                               ELSE nodes
    /\ UNCHANGED <<coordPhase, pauseState, waveState, status, stopReason,
                   driverStage, rootCutStall, rootFlagsZeroed, epoch,
                   formulationGen, globalLb, globalIncumbent, committedMem,
                   frontier>>

FinishAuxNoIncumbent(w) ==
    /\ coordPhase = "Search"
    /\ status = "Running"
    /\ workerPhase[w] = "Working"
    /\ workerTask[w].kind \in {"BeforeLp", "ParRoot", "SubMip"}
    /\ workerTask'   = [workerTask EXCEPT ![w] = NoneTask]
    /\ workerPhase'  = [workerPhase EXCEPT ![w] = "AtBarrier"]
    /\ arrivalOrder' = Append(arrivalOrder, w)
    /\ UNCHANGED <<coordPhase, pauseState, waveState, status, stopReason,
                   driverStage, rootCutStall, rootFlagsZeroed, epoch,
                   formulationGen, globalLb, globalIncumbent, committedMem,
                   nodes, frontier, workerOut>>

BranchNodeTask(w) ==
    /\ coordPhase = "Search"
    /\ status = "Running"
    /\ workerPhase[w] = "Working"
    /\ workerTask[w].kind \in {"NodeLp", "StrongBranching"}
    /\ committedMem + workerOut[w].addedMem < MemLimit
    /\ Len(nodes) + SumOutMem(workerOut) + 2 <= MaxNodes
    /\ LET t == workerTask[w]
           nid == t.nodeId
       IN \E lb1, lb2 \in t.lb..MaxBound :
            /\ nodes'        = [nodes EXCEPT ![nid] = [@ EXCEPT !.state = "BufferedBranch"]]
            /\ workerTask'   = [workerTask EXCEPT ![w] = NoneTask]
            /\ workerOut'    = [workerOut EXCEPT ![w] = [
                                    @ EXCEPT !.spawned  = <<lb1, lb2>>,
                                             !.branched = nid,
                                             !.addedMem = @ + 2]]
            /\ workerPhase'  = [workerPhase EXCEPT ![w] = "AtBarrier"]
            /\ arrivalOrder' = Append(arrivalOrder, w)
    /\ UNCHANGED <<coordPhase, pauseState, waveState, status, stopReason,
                   driverStage, rootCutStall, rootFlagsZeroed, epoch,
                   formulationGen, globalLb, globalIncumbent, committedMem,
                   frontier>>

PauseOnLocalMemoryLimit(w) ==
    /\ coordPhase = "Search"
    /\ status = "Running"
    /\ workerPhase[w] = "Working"
    /\ workerTask[w].kind \in {"NodeLp", "StrongBranching"}
    /\ committedMem + workerOut[w].addedMem >= MemLimit
    /\ YieldTask(w)

-----------------------------------------------------------------------------
(* Epoch barrier commit and fixed-coordinate restart re-presolve *)

AvailableRestartModes ==
    LET totalSpawned == SumOutMem(workerOut)
        canRootRestart ==
            /\ formulationGen < MaxRestarts
            /\ Len(nodes) + totalSpawned + 1 <= MaxNodes
        canCleanRestart == formulationGen < MaxRestarts
    IN {"None"}
       \cup (IF canCleanRestart THEN {"CleanFrontier"} ELSE {})
       \cup (IF canRootRestart THEN {"RestartRoot"} ELSE {})

EpochBarrier ==
    /\ coordPhase = "Search"
    /\ status = "Running"
    /\ \A w \in Workers : workerPhase[w] = "AtBarrier"
    /\ \E rMode \in AvailableRestartModes :
        LET inp == [
                driverStage     |-> driverStage,
                rootCutStall    |-> rootCutStall,
                rootFlagsZeroed |-> rootFlagsZeroed,
                epoch           |-> epoch,
                formulationGen  |-> formulationGen,
                globalLb        |-> globalLb,
                globalIncumbent |-> globalIncumbent,
                committedMem    |-> committedMem,
                nodes           |-> nodes,
                frontier        |-> frontier,
                workerTask      |-> workerTask,
                workerOut       |-> workerOut,
                restartMode     |-> rMode
            ]
            out == CanonicalBarrierOutcome(inp)
        IN /\ status'                  = out.status
           /\ coordPhase'              = IF out.status = "Done" THEN "Done" ELSE "Search"
           /\ stopReason'              = out.stopReason
           /\ driverStage'             = out.driverStage
           /\ rootCutStall'            = out.rootCutStall
           /\ rootFlagsZeroed'         = out.rootFlagsZeroed
           /\ epoch'                   = out.epoch
           /\ formulationGen'          = out.formulationGen
           /\ globalLb'                = out.globalLb
           /\ globalIncumbent'         = out.globalInc
           /\ committedMem'            = out.committedMem
           /\ nodes'                   = out.nodes
           /\ frontier'                = out.frontier
           /\ workerTask'              = out.tasks
           /\ workerPhase'             = [w \in Workers |-> "Ready"]
           /\ workerOut'               = [w \in Workers |-> EmptyOut]
           /\ arrivalOrder'            = <<>>
           /\ UNCHANGED <<pauseState, waveState>>

DoneStutter ==
    /\ coordPhase = "Done"
    /\ status = "Done"
    /\ UNCHANGED vars

Next ==
    \/ StepPause
    \/ StartWaveBatch
    \/ WaveDispatch
    \/ WaveSettleOne
    \/ FinishWavePhase
    \/ (\E w \in Workers :
            \/ ClaimFrontierNode(w)
            \/ StartAuxTask(w)
            \/ ResumePausedTask(w)
            \/ WorkerIdle(w)
            \/ YieldTask(w)
            \/ ReturnOrTightenNodeTask(w)
            \/ FathomNodeTask(w)
            \/ FinishWithIncumbent(w)
            \/ FinishAuxNoIncumbent(w)
            \/ BranchNodeTask(w)
            \/ PauseOnLocalMemoryLimit(w))
    \/ EpochBarrier
    \/ DoneStutter

Spec == Init /\ [][Next]_vars /\ WF_vars(Next)

-----------------------------------------------------------------------------
(* Safety invariants and temporal properties *)

GlobalLowerBoundConservation ==
    /\ \A i \in frontier : globalLb <= nodes[i].lb
    /\ \A w \in Workers :
        /\ (workerTask[w].kind /= "None" /\ NodeOwningKind(workerTask[w].kind)) =>
            globalLb <= workerTask[w].lb
        /\ (workerOut[w].returned > 0) =>
            globalLb <= nodes[workerOut[w].returned].lb
        /\ (workerOut[w].branched > 0) =>
            globalLb <= Min(workerOut[w].spawned[1], workerOut[w].spawned[2])
    /\ (globalIncumbent <= MaxBound) => (globalLb <= globalIncumbent)

IncumbentMonotone ==
    [][globalIncumbent' <= globalIncumbent]_vars

NoLostOpenNodes ==
    /\ \A i \in frontier : nodes[i].state = "Frontier"
    /\ \A i \in 1..Len(nodes) :
        LET n == nodes[i]
        IN CASE n.state = "Frontier" ->
                    /\ n.owner = 0
                    /\ i \in frontier
             [] n.state = "Active" ->
                    /\ n.owner \in Workers
                    /\ i \notin frontier
                    /\ TaskOwnsNode(workerTask[n.owner], i)
                    /\ ~workerTask[n.owner].paused
                    /\ \A w \in Workers : w /= n.owner => ~TaskOwnsNode(workerTask[w], i)
             [] n.state = "Paused" ->
                    /\ n.owner \in Workers
                    /\ i \notin frontier
                    /\ TaskOwnsNode(workerTask[n.owner], i)
                    /\ workerTask[n.owner].paused
                    /\ \A w \in Workers : w /= n.owner => ~TaskOwnsNode(workerTask[w], i)
             [] n.state = "BufferedReturn" ->
                    /\ n.owner \in Workers
                    /\ i \notin frontier
                    /\ workerOut[n.owner].returned = i
                    /\ \A w \in Workers : w /= n.owner => workerOut[w].returned /= i
             [] n.state = "BufferedBranch" ->
                    /\ n.owner \in Workers
                    /\ i \notin frontier
                    /\ workerOut[n.owner].branched = i
                    /\ \A w \in Workers : w /= n.owner => workerOut[w].branched /= i
             [] n.state = "Branched" ->
                    /\ n.owner = 0
                    /\ i \notin frontier
             [] n.state = "Fathomed" ->
                    /\ n.owner = 0
                    /\ i \notin frontier
             [] n.state = "Subsumed" ->
                    /\ n.owner = 0
                    /\ i \notin frontier
                    /\ \E r \in 1..Len(nodes) : nodes[r].gen > n.gen

BeforeLpGateInvariant ==
    (driverStage = "BeforeLp") =>
        /\ globalIncumbent = NoIncumbent
        /\ Len(nodes) = 1
        /\ ~rootFlagsZeroed

RootTailOffZerosFlags ==
    /\ (driverStage = "BranchAndCut") <=> rootFlagsZeroed
    /\ (driverStage = "BranchAndCut") =>
        \A w \in Workers : workerTask[w].kind \notin {"BeforeLp", "ParRoot"}

DeterministicBarrierCommit ==
    /\ Len(arrivalOrder) = Cardinality({w \in Workers : workerPhase[w] = "AtBarrier"})
    /\ \A i \in 1..Len(arrivalOrder) :
        /\ workerPhase[arrivalOrder[i]] = "AtBarrier"
        /\ \A j \in 1..Len(arrivalOrder) : (i /= j) => (arrivalOrder[i] /= arrivalOrder[j])
    /\ (coordPhase = "Search" /\ status = "Running"
        /\ \A w \in Workers : workerPhase[w] = "AtBarrier") =>
        \A rMode \in AvailableRestartModes :
            LET inp == [
                    driverStage     |-> driverStage,
                    rootCutStall    |-> rootCutStall,
                    rootFlagsZeroed |-> rootFlagsZeroed,
                    epoch           |-> epoch,
                    formulationGen  |-> formulationGen,
                    globalLb        |-> globalLb,
                    globalIncumbent |-> globalIncumbent,
                    committedMem    |-> committedMem,
                    nodes           |-> nodes,
                    frontier        |-> frontier,
                    workerTask      |-> workerTask,
                    workerOut       |-> workerOut,
                    restartMode     |-> rMode
                ]
                canon == CanonicalBarrierOutcome(inp)
                foldInc == FoldInc(workerOut, arrivalOrder, 1, globalIncumbent)
                foldMem == committedMem + FoldMem(workerOut, arrivalOrder, 1, 0)
                foldSpecs == FoldSpawnedSpecs(
                                foldInc, formulationGen, workerOut, arrivalOrder, 1)
                canonSpecs == AllSpawnedSpecs(canon.globalInc, formulationGen, workerOut)
            IN /\ foldInc = canon.globalInc
               /\ (canon.stopReason = "None" /\ rMode = "RestartRoot"
                   => canon.committedMem = 1)
               /\ (~(canon.stopReason = "None" /\ rMode = "RestartRoot")
                   => foldMem = canon.committedMem)
               /\ Len(foldSpecs) = Len(canonSpecs)
               /\ \A b \in 0..MaxBound :
                    CountBoundInSpecs(foldSpecs, b) = CountBoundInSpecs(canonSpecs, b)

(*
 * WavePrefixEquivalence: in waves::run_waves, every worker settled without
 * hitting a stop cap agrees identically with running under 2*rem; in
 * barrier/settle.rs, tree-epoch truncation preserves every earlier incumbent
 * with identical stamps and produces nothing when left == 0.
 *)
WavePrefixEquivalence ==
    /\ (coordPhase = "Waves" /\ waveState.stage = "Done") =>
        LET doubleOut == RunWavesPure(waveState.planned, 2 * waveState.initRem,
                                      waveState.settleExtra, waveState.lpOutcome)
            s1 == waveState.settledOut
        IN /\ \A i \in 1..Len(s1) :
                ~s1[i].stopped =>
                    /\ i <= Len(doubleOut)
                    /\ s1[i] = doubleOut[i]
           /\ s1 = RunWavesPure(waveState.planned, waveState.initRem,
                                waveState.settleExtra, waveState.lpOutcome)
    /\ (coordPhase = "Search") => SettleTruncationValid

(*
 * NoPostStopSettlement: no worker after the first stopped active worker is
 * ever settled, and dispatched wave solve IDs are strictly monotonic/unique.
 *)
NoPostStopSettlement ==
    /\ (coordPhase = "Waves" /\ waveState.stoppedAt > 0) =>
        \A wid \in waveState.settledIds : wid <= waveState.stoppedAt
    /\ (coordPhase = "Waves") =>
        /\ waveState.dispatchCount = Cardinality(waveState.seenSolveIds)
        /\ \A id \in waveState.seenSolveIds : id <= waveState.solveId

(*
 * LoneRetryTerminates: a lone retry is only triggered when cap /= actual_rem,
 * dispatches with exact cap == actual_rem, never overspends initRem, and
 * bounds retryCount and dispatchCount strictly so repeat retries cannot occur.
 *)
LoneRetryTerminates ==
    (coordPhase = "Waves") =>
        /\ waveState.settledSpent <= waveState.initRem
        /\ \A i \in 1..Len(waveState.settledOut) :
                waveState.settledOut[i].spent <= waveState.initRem
        /\ (waveState.lastDispatchedRetry /\ waveState.stage = "Settle") =>
                /\ Len(waveState.waveCaps) = 1
                /\ waveState.waveCaps[1] = waveState.rem
        /\ (waveState.retryLone =>
                /\ waveState.rem /= NoLimit
                /\ waveState.settled < Len(waveState.planned)
                /\ (waveState.settled + 1) \in waveState.retried
                /\ waveState.lastCap /= waveState.rem)
        /\ (waveState.retryLone /\ waveState.stage = "Dispatch") =>
                waveState.settled < Len(waveState.planned)
        /\ waveState.retryCount = Cardinality(waveState.retried)
        /\ waveState.retryCount <= Len(waveState.planned)
        /\ waveState.dispatchCount <= Len(waveState.planned) + waveState.retryCount

(*
 * PauseDecisionPrefixIndependent: separate runs under PauseLimit1 and
 * PauseLimit2 maintain independent histories and caps, continuing each run
 * only while its rem > 0, and agree identically at every mark both reach.
 *)
PauseDecisionPrefixIndependent ==
    (coordPhase = "Pauses" /\ pauseState.stage = "Running") =>
        /\ ((pauseState.active1 /\ pauseState.active2) =>
                /\ pauseState.hist1 = pauseState.hist2
                /\ pauseState.nextCap1 = pauseState.nextCap2)
        /\ ((pauseState.active1 /\ Len(pauseState.hist1) > 0) =>
                pauseState.nextCap1 = PauseResumeSubTicks(
                    SubSeq(pauseState.hist1, 1, Len(pauseState.hist1) - 1),
                    pauseState.hist1[Len(pauseState.hist1)],
                    PauseMarks[Len(pauseState.hist1)]))
        /\ ((pauseState.active2 /\ Len(pauseState.hist2) > 0) =>
                pauseState.nextCap2 = PauseResumeSubTicks(
                    SubSeq(pauseState.hist2, 1, Len(pauseState.hist2) - 1),
                    pauseState.hist2[Len(pauseState.hist2)],
                    PauseMarks[Len(pauseState.hist2)]))

EventuallyTerminates ==
    <>(coordPhase = "Done" /\ status = "Done")

=============================================================================
