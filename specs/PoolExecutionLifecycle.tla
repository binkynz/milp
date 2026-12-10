----------------------- MODULE PoolExecutionLifecycle -----------------------
(*
 * Formal model of the concurrent v3 solver execution pool and unified
 * SolveDriver lifecycle across BeforeLpRace, ParRoot, BranchAndCut, and
 * persistent multi-level LexWorkingClone continuation.
 *
 * Models M = 2 concurrent solves sharing P = 2 persistent OS pool threads,
 * with W = 4 logical workers per solve (W > P + 1):
 * - WorkerId(0) executes inline on the caller's thread and performs barrier
 *   work-helping on unclaimed tasks from its own solve's canonical ascending
 *   queue (never touching another solve's queue).
 * - Logical workers 1..(W - 1) are enqueued in canonical ascending ID order
 *   into SolveId-partitioned queues and dispatched across the P pool threads
 *   in fair round-robin order.
 * - Carried incumbents (including across persistent LexWorkingClone level
 *   transitions) bypass the BeforeLpRace constructive ring via BeforeLpGate
 *   and enter ParRoot / TreeSearch directly without tearing down borrows.
 * - An asynchronous CancelToken can cancel an active solve without affecting
 *   other solves.
 * - A mid-epoch worker panic is caught via catch_unwind, poisoning only that
 *   solve's barrier while keeping all OS pool threads alive.
 * - Solve completion waits for complete drain of queued and in-flight tasks
 *   before releasing borrowed problem/clone state and returning.
 *)

EXTENDS Integers, Naturals, Sequences, TLC

CONSTANTS
    M,          \* Number of concurrent solves (e.g. 2)
    P,          \* Number of persistent OS pool threads (e.g. 2)
    W,          \* Logical workers per solve: 0..(W - 1) (e.g. 4, W > P + 1)
    MaxEpochs   \* Maximum deterministic epochs per solve (e.g. 2)

VARIABLES
    solveState,         \* [1..M -> {"Ready", "Running", "Done"}]
    driverStage,        \* [1..M -> {"Idle", "BeforeLpRace", "ParRoot", "TreeSearch", "Done"}]
    entryHasIncumbent,  \* [1..M -> BOOLEAN] (carried incumbent at solve/level entry)
    borrowAlive,        \* [1..M -> BOOLEAN]
    epoch,              \* [1..M -> 0..MaxEpochs]
    queues,             \* [1..M -> Seq(1..(W - 1))]
    inFlight,           \* [1..M -> 0..P]
    workerState,        \* [1..M -> [0..(W - 1) -> WorkerStatus]]
    cancelled,          \* [1..M -> BOOLEAN]
    poisoned,           \* [1..M -> BOOLEAN]
    panicOccurred,      \* [1..M -> BOOLEAN]
    threadAlive,        \* [1..P -> BOOLEAN]
    threadTask,         \* [1..P -> TaskOrNone]
    rrCursor            \* 1..M fair round-robin cursor across SolveIds

vars == <<
    solveState, driverStage, entryHasIncumbent, borrowAlive, epoch, queues,
    inFlight, workerState, cancelled, poisoned, panicOccurred,
    threadAlive, threadTask, rrCursor
>>

Solves == 1..M
Threads == 1..P
Workers == 0..(W - 1)
PoolWorkers == 1..(W - 1)

None == [kind |-> "None"]

DriverStages == {"Idle", "BeforeLpRace", "ParRoot", "TreeSearch", "Done"}

WorkerStatus == {
    "Idle", "Pending", "Queued", "RunningOnPool",
    "AtBarrier", "Aborted", "Panicked", "Done"
}

TaskType == [kind : {"Task"}, solve : Solves, worker : PoolWorkers]

-----------------------------------------------------------------------------
(* Helper operators *)

RECURSIVE InitPoolQueue(_)
InitPoolQueue(k) ==
    IF k < 1 THEN <<>> ELSE Append(InitPoolQueue(k - 1), k)

EpochQueue == InitPoolQueue(W - 1)

NextSolve(s) == (s % M) + 1

(* Fair round-robin scan starting at cursor across 1..M *)
RECURSIVE PickSolveFrom(_, _)
PickSolveFrom(cursor, remaining) ==
    IF remaining = 0 THEN 0
    ELSE IF Len(queues[cursor]) > 0 THEN cursor
    ELSE PickSolveFrom(NextSolve(cursor), remaining - 1)

PickFairSolve == PickSolveFrom(rrCursor, M)

NextDriverStage(curStage, carriedInc) ==
    IF curStage = "BeforeLpRace" THEN "ParRoot"
    ELSE IF curStage = "ParRoot" THEN "TreeSearch"
    ELSE IF carriedInc THEN "ParRoot"
    ELSE "TreeSearch"

-----------------------------------------------------------------------------
(* Type invariant and initial state *)

TypeOK ==
    /\ solveState \in [Solves -> {"Ready", "Running", "Done"}]
    /\ driverStage \in [Solves -> DriverStages]
    /\ entryHasIncumbent \in [Solves -> BOOLEAN]
    /\ borrowAlive \in [Solves -> BOOLEAN]
    /\ epoch \in [Solves -> 0..MaxEpochs]
    /\ \A s \in Solves :
        /\ Len(queues[s]) <= W - 1
        /\ \A i \in 1..Len(queues[s]) : queues[s][i] \in PoolWorkers
    /\ inFlight \in [Solves -> 0..P]
    /\ \A s \in Solves : workerState[s] \in [Workers -> WorkerStatus]
    /\ cancelled \in [Solves -> BOOLEAN]
    /\ poisoned \in [Solves -> BOOLEAN]
    /\ panicOccurred \in [Solves -> BOOLEAN]
    /\ threadAlive \in [Threads -> BOOLEAN]
    /\ \A t \in Threads :
        threadTask[t] = None \/ threadTask[t] \in TaskType
    /\ rrCursor \in Solves

Init ==
    /\ solveState        = [s \in Solves |-> "Ready"]
    /\ driverStage       = [s \in Solves |-> "Idle"]
    /\ entryHasIncumbent = [s \in Solves |-> FALSE]
    /\ borrowAlive       = [s \in Solves |-> FALSE]
    /\ epoch             = [s \in Solves |-> 0]
    /\ queues            = [s \in Solves |-> <<>>]
    /\ inFlight          = [s \in Solves |-> 0]
    /\ workerState       = [s \in Solves |-> [w \in Workers |-> "Idle"]]
    /\ cancelled         = [s \in Solves |-> FALSE]
    /\ poisoned          = [s \in Solves |-> FALSE]
    /\ panicOccurred     = [s \in Solves |-> FALSE]
    /\ threadAlive       = [t \in Threads |-> TRUE]
    /\ threadTask        = [t \in Threads |-> None]
    /\ rrCursor          = 1

-----------------------------------------------------------------------------
(* Solve lifecycle and inline WorkerId(0) actions *)

(*
 * Start solve s in unified SolveDriver: carried incumbent bypasses
 * BeforeLpRace straight into ParRoot; otherwise opens BeforeLpRace ring.
 *)
StartSolve(s) ==
    /\ solveState[s] = "Ready"
    /\ \E carried \in BOOLEAN :
        /\ solveState'        = [solveState EXCEPT ![s] = "Running"]
        /\ entryHasIncumbent' = [entryHasIncumbent EXCEPT ![s] = carried]
        /\ driverStage'       = [driverStage EXCEPT ![s] =
                                    IF carried THEN "ParRoot" ELSE "BeforeLpRace"]
        /\ borrowAlive'       = [borrowAlive EXCEPT ![s] = TRUE]
        /\ epoch'             = [epoch EXCEPT ![s] = 1]
        /\ queues'            = [queues EXCEPT ![s] = EpochQueue]
        /\ workerState'       = [workerState EXCEPT ![s] =
            [w \in Workers |-> IF w = 0 THEN "Pending" ELSE "Queued"]]
    /\ UNCHANGED <<inFlight, cancelled, poisoned, panicOccurred,
                   threadAlive, threadTask, rrCursor>>

(* Asynchronous CancelToken fires independently for solve s *)
CancelSolve(s) ==
    /\ solveState[s] = "Running"
    /\ ~cancelled[s]
    /\ cancelled' = [cancelled EXCEPT ![s] = TRUE]
    /\ UNCHANGED <<solveState, driverStage, entryHasIncumbent, borrowAlive,
                   epoch, queues, inFlight, workerState, poisoned,
                   panicOccurred, threadAlive, threadTask, rrCursor>>

(* WorkerId(0) runs its inline portion of the current epoch *)
InlineRun(s) ==
    /\ solveState[s] = "Running"
    /\ workerState[s][0] = "Pending"
    /\ IF cancelled[s] \/ poisoned[s]
       THEN /\ workerState' = [workerState EXCEPT ![s][0] = "Aborted"]
            /\ UNCHANGED <<poisoned, panicOccurred>>
       ELSE \/ /\ workerState' = [workerState EXCEPT ![s][0] = "AtBarrier"]
               /\ UNCHANGED <<poisoned, panicOccurred>>
            \/ /\ workerState'   = [workerState EXCEPT ![s][0] = "Panicked"]
               /\ poisoned'      = [poisoned EXCEPT ![s] = TRUE]
               /\ panicOccurred' = [panicOccurred EXCEPT ![s] = TRUE]
    /\ UNCHANGED <<solveState, driverStage, entryHasIncumbent, borrowAlive,
                   epoch, queues, inFlight, cancelled, threadAlive,
                   threadTask, rrCursor>>

(*
 * WorkerId(0) at the barrier helps drain or execute unclaimed tasks from
 * its OWN solve's canonical ascending queue (queues[s]).
 *)
InlineHelp(s) ==
    /\ solveState[s] = "Running"
    /\ workerState[s][0] \in {"AtBarrier", "Aborted", "Panicked"}
    /\ Len(queues[s]) > 0
    /\ LET w == Head(queues[s])
       IN /\ queues' = [queues EXCEPT ![s] = Tail(@)]
          /\ IF cancelled[s] \/ poisoned[s]
             THEN /\ workerState' = [workerState EXCEPT ![s][w] = "Aborted"]
                  /\ UNCHANGED <<poisoned, panicOccurred>>
             ELSE \/ /\ workerState' = [workerState EXCEPT ![s][w] = "AtBarrier"]
                     /\ UNCHANGED <<poisoned, panicOccurred>>
                  \/ /\ workerState'   = [workerState EXCEPT ![s][w] = "Panicked"]
                     /\ poisoned'      = [poisoned EXCEPT ![s] = TRUE]
                     /\ panicOccurred' = [panicOccurred EXCEPT ![s] = TRUE]
    /\ UNCHANGED <<solveState, driverStage, entryHasIncumbent, borrowAlive,
                   epoch, inFlight, cancelled, threadAlive, threadTask, rrCursor>>

-----------------------------------------------------------------------------
(* Persistent OS pool thread actions *)

ThreadClaimTask(t) ==
    /\ threadAlive[t]
    /\ threadTask[t] = None
    /\ LET s == PickFairSolve
       IN /\ s \in Solves
          /\ Len(queues[s]) > 0
          /\ LET w == Head(queues[s])
             IN /\ queues'      = [queues EXCEPT ![s] = Tail(@)]
                /\ threadTask'  = [threadTask EXCEPT ![t] =
                    [kind |-> "Task", solve |-> s, worker |-> w]]
                /\ workerState' = [workerState EXCEPT ![s][w] = "RunningOnPool"]
                /\ inFlight'    = [inFlight EXCEPT ![s] = @ + 1]
                /\ rrCursor'    = NextSolve(s)
    /\ UNCHANGED <<solveState, driverStage, entryHasIncumbent, borrowAlive,
                   epoch, cancelled, poisoned, panicOccurred, threadAlive>>

(*
 * Pool thread executes task inside catch_unwind: even on worker panic,
 * the pool thread stays alive, returns to idle, and poisons ONLY solve s.
 *)
ThreadFinishTask(t) ==
    /\ threadAlive[t]
    /\ threadTask[t] /= None
    /\ LET task == threadTask[t]
           s    == task.solve
           w    == task.worker
       IN /\ threadTask' = [threadTask EXCEPT ![t] = None]
          /\ inFlight'   = [inFlight EXCEPT ![s] = @ - 1]
          /\ IF cancelled[s] \/ poisoned[s]
             THEN /\ workerState' = [workerState EXCEPT ![s][w] = "Aborted"]
                  /\ UNCHANGED <<poisoned, panicOccurred>>
             ELSE \/ /\ workerState' = [workerState EXCEPT ![s][w] = "AtBarrier"]
                     /\ UNCHANGED <<poisoned, panicOccurred>>
                  \/ /\ workerState'   = [workerState EXCEPT ![s][w] = "Panicked"]
                     /\ poisoned'      = [poisoned EXCEPT ![s] = TRUE]
                     /\ panicOccurred' = [panicOccurred EXCEPT ![s] = TRUE]
    /\ UNCHANGED <<solveState, driverStage, entryHasIncumbent, borrowAlive,
                   epoch, queues, cancelled, threadAlive, rrCursor>>

-----------------------------------------------------------------------------
(* Epoch barrier synchronization, stage advance, and full-drain completion *)

BarrierAdvanceOrFinish(s) ==
    /\ solveState[s] = "Running"
    /\ workerState[s][0] \in {"AtBarrier", "Aborted", "Panicked"}
    /\ Len(queues[s]) = 0
    /\ inFlight[s] = 0
    /\ IF poisoned[s] \/ cancelled[s] \/ epoch[s] = MaxEpochs
       THEN /\ solveState'  = [solveState EXCEPT ![s] = "Done"]
            /\ driverStage' = [driverStage EXCEPT ![s] = "Done"]
            /\ borrowAlive' = [borrowAlive EXCEPT ![s] = FALSE]
            /\ workerState' = [workerState EXCEPT ![s] =
                [w \in Workers |-> "Done"]]
            /\ UNCHANGED <<epoch, queues, entryHasIncumbent>>
       ELSE /\ epoch'       = [epoch EXCEPT ![s] = @ + 1]
            /\ driverStage' = [driverStage EXCEPT ![s] =
                NextDriverStage(driverStage[s], entryHasIncumbent[s])]
            /\ queues'      = [queues EXCEPT ![s] = EpochQueue]
            /\ workerState' = [workerState EXCEPT ![s] =
                [w \in Workers |-> IF w = 0 THEN "Pending" ELSE "Queued"]]
            /\ UNCHANGED <<solveState, borrowAlive, entryHasIncumbent>>
    /\ UNCHANGED <<inFlight, cancelled, poisoned, panicOccurred,
                   threadAlive, threadTask, rrCursor>>

DoneStutter ==
    /\ \A s \in Solves : solveState[s] = "Done"
    /\ UNCHANGED vars

Next ==
    \/ (\E s \in Solves :
            \/ StartSolve(s)
            \/ CancelSolve(s)
            \/ InlineRun(s)
            \/ InlineHelp(s)
            \/ BarrierAdvanceOrFinish(s))
    \/ (\E t \in Threads :
            \/ ThreadClaimTask(t)
            \/ ThreadFinishTask(t))
    \/ DoneStutter

Spec == Init /\ [][Next]_vars /\ WF_vars(Next)

-----------------------------------------------------------------------------
(* Safety invariants and liveness property *)

PoolThreadsAlive ==
    \A t \in Threads : threadAlive[t]

NoCrossSolvePoison ==
    \A s \in Solves : poisoned[s] => panicOccurred[s]

NoOrphanWorkersOnReturn ==
    \A s \in Solves :
        (solveState[s] = "Done") =>
            /\ driverStage[s] = "Done"
            /\ Len(queues[s]) = 0
            /\ inFlight[s] = 0
            /\ \A t \in Threads :
                threadTask[t] = None \/ threadTask[t].solve /= s
            /\ \A w \in Workers : workerState[s][w] = "Done"

ZeroDanglingBorrows ==
    \A s \in Solves :
        ( \/ solveState[s] = "Running"
          \/ Len(queues[s]) > 0
          \/ inFlight[s] > 0
          \/ (\E t \in Threads : threadTask[t] /= None /\ threadTask[t].solve = s)
        ) => borrowAlive[s]

CanonicalQueueOrder ==
    \A s \in Solves :
        \A i \in 1..(Len(queues[s]) - 1) : queues[s][i] < queues[s][i + 1]

BeforeLpGateRespected ==
    \A s \in Solves :
        entryHasIncumbent[s] => (driverStage[s] /= "BeforeLpRace")

AllSolvesEventuallyFinish ==
    <>(\A s \in Solves : solveState[s] = "Done")

=============================================================================
