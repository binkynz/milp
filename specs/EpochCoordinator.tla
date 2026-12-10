-------------------------- MODULE EpochCoordinator --------------------------
(*
 * Formal model of the unified SolveDriver and epoch-synchronized parallel
 * branch-and-cut coordination.
 *
 * Models W logical workers (1..W) running inside one unified event loop from
 * BeforeLpGate through Node 0 (ParRoot + CutLoopController with scale-aware
 * tail-off and root-flag zeroing) into BranchAndCut tree search:
 * - Carried incumbents bypass BeforeLp constructive sweeps directly into Node 0.
 * - Workers share a canonical frontier (NodeStore), executing chunked tasks
 *   (BeforeLp, ParRoot, NodeLp, StrongBranching, Cglp, SubMip) with barrier
 *   yield/pause and next-epoch resume, restart re-presolve, deterministic
 *   canonical incumbent/bound commit at the epoch barrier, and distributed
 *   TreeMemoryLimit enforcement.
 *
 * Key properties:
 * - GlobalLowerBoundConservation: the published global dual lower bound is
 *   never greater than the minimum lower bound over all live frontier nodes,
 *   active/paused worker node tasks, and pre-barrier worker buffers.
 * - IncumbentMonotone: the committed global incumbent never worsens and is
 *   preserved when TreeMemoryLimit triggers barrier termination.
 * - NoLostOpenNodes: every live unpruned node remains accounted for in the
 *   frontier, an active worker task, a paused worker task, a pre-barrier
 *   worker buffer, or a subsuming restarted root.
 * - DeterministicBarrierCommit: barrier commit outcomes depend solely on
 *   canonical worker-ID order (1..W), never on intra-epoch arrival order.
 * - BeforeLpGateInvariant: carried incumbents never enter BeforeLp sweeps.
 * - RootTailOffZerosFlags: transitioning to BranchAndCut zeroes root flags
 *   cleanly and prevents stale root tasks from lingering in tree search.
 * - EventuallyTerminates: under fairness, every bounded run terminates cleanly.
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
    status,                  \* "Running" | "Done"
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
    status, stopReason, driverStage, rootCutStall, rootFlagsZeroed,
    epoch, formulationGen, globalLb, globalIncumbent, committedMem, nodes,
    frontier, workerPhase, workerTask, workerOut, arrivalOrder
>>

Workers == 1..W
NoIncumbent == MaxBound + 1
MaxRootStall == 1
DriverStages == {"BeforeLp", "Node0", "BranchAndCut"}
TaskKinds == {"BeforeLp", "ParRoot", "NodeLp", "StrongBranching", "Cglp", "SubMip"}
NodeStates == {
    "Frontier", "Active", "Paused", "BufferedReturn",
    "BufferedBranch", "Branched", "Fathomed", "Subsumed"
}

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
(* Helper operators *)

Min(a, b) == IF a <= b THEN a ELSE b
Max(a, b) == IF a >= b THEN a ELSE b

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

(* Canonical child-node records for worker w's surviving spawned children. *)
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

(* Pure canonical barrier reduction depending ONLY on worker-ID order 1..W. *)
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
       ELSE (* RestartRoot: subsumed frontier/paused nodes are discarded, leaving only newRoot. *)
            LET newRootId == baseLen + keptCount + 1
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
(* Intra-epoch worker transitions *)

(* Claim an open frontier node as NodeLp (in BeforeLp race) or any node task. *)
ClaimFrontierNode(w) ==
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
    /\ UNCHANGED <<status, stopReason, driverStage, rootCutStall, rootFlagsZeroed,
                   epoch, formulationGen, globalLb, globalIncumbent,
                   committedMem, workerOut, arrivalOrder>>

(* Start a stage-appropriate auxiliary task (BeforeLp, ParRoot, or SubMip). *)
StartAuxTask(w) ==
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
    /\ UNCHANGED <<status, stopReason, driverStage, rootCutStall, rootFlagsZeroed,
                   epoch, formulationGen, globalLb, globalIncumbent,
                   committedMem, nodes, frontier, workerOut, arrivalOrder>>

(* Resume a task that yielded/paused at the previous epoch barrier. *)
ResumePausedTask(w) ==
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
    /\ UNCHANGED <<status, stopReason, driverStage, rootCutStall, rootFlagsZeroed,
                   epoch, formulationGen, globalLb, globalIncumbent,
                   committedMem, frontier, workerOut, arrivalOrder>>

(* Worker stays idle in this epoch when no task is queued for it. *)
WorkerIdle(w) ==
    /\ status = "Running"
    /\ workerPhase[w] = "Ready"
    /\ workerTask[w].kind = "None"
    /\ workerPhase'  = [workerPhase EXCEPT ![w] = "AtBarrier"]
    /\ arrivalOrder' = Append(arrivalOrder, w)
    /\ UNCHANGED <<status, stopReason, driverStage, rootCutStall, rootFlagsZeroed,
                   epoch, formulationGen, globalLb, globalIncumbent,
                   committedMem, nodes, frontier, workerTask, workerOut>>

(* Yield/pause active task at the epoch barrier to resume next epoch. *)
YieldTask(w) ==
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
    /\ UNCHANGED <<status, stopReason, driverStage, rootCutStall, rootFlagsZeroed,
                   epoch, formulationGen, globalLb, globalIncumbent,
                   committedMem, frontier, workerOut>>

(* Tighten lower bound of an active node-owning task and return it via workerOut. *)
ReturnOrTightenNodeTask(w) ==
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
    /\ UNCHANGED <<status, stopReason, driverStage, rootCutStall, rootFlagsZeroed,
                   epoch, formulationGen, globalLb, globalIncumbent,
                   committedMem, frontier>>

(* Fathom an active node-owning task (infeasible or dominated by incumbent). *)
FathomNodeTask(w) ==
    /\ status = "Running"
    /\ workerPhase[w] = "Working"
    /\ NodeOwningKind(workerTask[w].kind)
    /\ LET nid == workerTask[w].nodeId
       IN /\ nodes'        = [nodes EXCEPT ![nid] = [@ EXCEPT !.state = "Fathomed", !.owner = 0]]
          /\ workerTask'   = [workerTask EXCEPT ![w] = NoneTask]
          /\ workerPhase'  = [workerPhase EXCEPT ![w] = "AtBarrier"]
          /\ arrivalOrder' = Append(arrivalOrder, w)
    /\ UNCHANGED <<status, stopReason, driverStage, rootCutStall, rootFlagsZeroed,
                   epoch, formulationGen, globalLb, globalIncumbent,
                   committedMem, frontier, workerOut>>

(* Find an integer feasible solution in NodeLp or auxiliary task, publishing to workerOut. *)
FinishWithIncumbent(w) ==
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
    /\ UNCHANGED <<status, stopReason, driverStage, rootCutStall, rootFlagsZeroed,
                   epoch, formulationGen, globalLb, globalIncumbent,
                   committedMem, frontier>>

(* Finish an auxiliary task (BeforeLp, ParRoot, SubMip) without finding an incumbent. *)
FinishAuxNoIncumbent(w) ==
    /\ status = "Running"
    /\ workerPhase[w] = "Working"
    /\ workerTask[w].kind \in {"BeforeLp", "ParRoot", "SubMip"}
    /\ workerTask'   = [workerTask EXCEPT ![w] = NoneTask]
    /\ workerPhase'  = [workerPhase EXCEPT ![w] = "AtBarrier"]
    /\ arrivalOrder' = Append(arrivalOrder, w)
    /\ UNCHANGED <<status, stopReason, driverStage, rootCutStall, rootFlagsZeroed,
                   epoch, formulationGen, globalLb, globalIncumbent,
                   committedMem, nodes, frontier, workerOut>>

(*
 * Branch a NodeLp or StrongBranching task into two child nodes.
 * Respects distributed TreeMemoryLimit locally: only spawns children while
 * committedMem + workerOut[w].addedMem < MemLimit and within MaxNodes horizon.
 *)
BranchNodeTask(w) ==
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
    /\ UNCHANGED <<status, stopReason, driverStage, rootCutStall, rootFlagsZeroed,
                   epoch, formulationGen, globalLb, globalIncumbent,
                   committedMem, frontier>>

(*
 * When local view of global tree memory >= MemLimit, worker pauses adding nodes
 * locally by yielding its task cleanly to the barrier.
 *)
PauseOnLocalMemoryLimit(w) ==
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

DoneStutter ==
    /\ status = "Done"
    /\ UNCHANGED vars

Next ==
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

(*
 * GlobalLowerBoundConservation: published global dual lower bound is ALWAYS
 * <= minimum over live frontier nodes, active/paused worker subtrees, and
 * pre-barrier worker buffers, and <= committed global incumbent.
 *)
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

(*
 * IncumbentMonotone: committed global incumbent is non-increasing (strictly
 * non-worsening) across all transitions, including TreeMemoryLimit abort and
 * fixed-coordinate restarts.
 *)
IncumbentMonotone ==
    [][globalIncumbent' <= globalIncumbent]_vars

(*
 * NoLostOpenNodes: every live unpruned node remains accounted for in exactly
 * one of frontier, active worker task, paused worker task, pre-barrier buffer,
 * valid branching, valid fathoming, or subsumption by a newer restarted root.
 *)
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

(*
 * BeforeLpGateInvariant: carried incumbents bypass BeforeLp constructive
 * sweeps directly to Node 0, and BeforeLp never runs after branching begins.
 *)
BeforeLpGateInvariant ==
    (driverStage = "BeforeLp") =>
        /\ globalIncumbent = NoIncumbent
        /\ Len(nodes) = 1
        /\ ~rootFlagsZeroed

(*
 * RootTailOffZerosFlags: entering BranchAndCut zeroes root cut/heur flags
 * cleanly so no ParRoot task lingers or dispatches once in tree search.
 *)
RootTailOffZerosFlags ==
    /\ (driverStage = "BranchAndCut") <=> rootFlagsZeroed
    /\ (driverStage = "BranchAndCut") =>
        \A w \in Workers : workerTask[w].kind \notin {"BeforeLp", "ParRoot"}

(*
 * DeterministicBarrierCommit: arrivalOrder tracks a duplicate-free permutation
 * of AtBarrier workers, and at every barrier the pure canonical reduction in
 * worker-ID order (1..W) agrees on incumbent, memory delta, and spawned child
 * bound multiset with folding in the recorded arrivalOrder.
 *)
DeterministicBarrierCommit ==
    /\ Len(arrivalOrder) = Cardinality({w \in Workers : workerPhase[w] = "AtBarrier"})
    /\ \A i \in 1..Len(arrivalOrder) :
        /\ workerPhase[arrivalOrder[i]] = "AtBarrier"
        /\ \A j \in 1..Len(arrivalOrder) : (i /= j) => (arrivalOrder[i] /= arrivalOrder[j])
    /\ (status = "Running" /\ \A w \in Workers : workerPhase[w] = "AtBarrier") =>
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
 * EventuallyTerminates: under fairness, every execution reaches Done cleanly.
 *)
EventuallyTerminates ==
    <>(status = "Done")

=============================================================================
