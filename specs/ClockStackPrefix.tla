------------------------- MODULE ClockStackPrefix -------------------------
(*
 * Formal model of multi-worker monotonic work clocks, nested ClockFrame
 * stacks, deterministic epoch barriers, and strict prefix invariance across
 * root work limits L vs 2*L.
 *
 * Key properties:
 * - Each worker w in 1..W maintains a monotonic work counter spent[w].
 * - Nested ClockFrame caps depend strictly on spent[w] and frame depth
 *   (plus inherited parent frame cap), never on (root_limit - spent).
 * - Within each epoch, workers execute in deterministic slot order 1..W and
 *   synchronize at an epoch barrier where total_spent is committed.
 * - Root work limits L and 2*L are enforced without perturbing any decision
 *   whose start and completion both occur strictly before total_spent >= L.
 *)

EXTENDS Integers, Naturals, Sequences, TLC

CONSTANTS
    WorkerCounts,   \* Set of worker counts to check, e.g. {1, 2, 3}
    BaseLimits,     \* Set of base root limits L to check, e.g. {1, 2, 4}
    MaxDepth        \* Maximum ClockFrame nesting depth, e.g. 3

VARIABLES
    W,              \* Active worker count for this trace (1..3)
    L,              \* Base root work limit for this trace
    run1,           \* Execution state under root limit L
    run2            \* Execution state under root limit 2 * L

vars == <<W, L, run1, run2>>

-----------------------------------------------------------------------------
(* Helper operators *)

Min(a, b) == IF a <= b THEN a ELSE b

RECURSIVE SumSpent(_, _)
SumSpent(spentFn, n) ==
    IF n = 0 THEN 0 ELSE spentFn[n] + SumSpent(spentFn, n - 1)

TotalSpent(run) == SumSpent(run.spent, W)

(* Frame budget depends strictly on nesting depth, never on root limit. *)
FrameBudget(depth) == (MaxDepth + 1) - depth

ComputeCap(run, w, depth) ==
    LET ownCap == run.spent[w] + FrameBudget(depth)
    IN IF Len(run.stack[w]) = 0
       THEN ownCap
       ELSE Min(run.stack[w][Len(run.stack[w])].cap, ownCap)

FrameExpired(run, w) ==
    /\ Len(run.stack[w]) > 0
    /\ run.spent[w] >= run.stack[w][Len(run.stack[w])].cap

RECURSIVE PopExpiredRec(_, _, _, _)
PopExpiredRec(st, comp, newSpent, newTotal) ==
    IF Len(st) = 0
    THEN [stack |-> st, completed |-> comp]
    ELSE LET len == Len(st)
             top == st[len]
         IN IF newSpent >= top.cap
            THEN LET dec == [
                        depth      |-> top.depth,
                        start      |-> top.start,
                        cap        |-> top.cap,
                        startTotal |-> top.startTotal,
                        endTotal   |-> newTotal
                     ]
                 IN PopExpiredRec(
                        SubSeq(st, 1, len - 1),
                        Append(comp, dec),
                        newSpent,
                        newTotal)
            ELSE [stack |-> st, completed |-> comp]

StrictPrefix(completed, limit) ==
    SelectSeq(completed, LAMBDA d : d.startTotal < limit /\ d.endTotal < limit)

-----------------------------------------------------------------------------
(* Type definitions and initial states *)

FrameType ==
    [start : Nat, cap : Nat, depth : 1..MaxDepth, startTotal : Nat]

DecisionType ==
    [depth : 1..MaxDepth, start : Nat, cap : Nat,
     startTotal : Nat, endTotal : Nat]

RunTypeOK(run) ==
    /\ DOMAIN run.spent = 1..W
    /\ \A w \in 1..W : run.spent[w] \in Nat
    /\ DOMAIN run.stack = 1..W
    /\ \A w \in 1..W :
        /\ Len(run.stack[w]) <= MaxDepth
        /\ \A i \in 1..Len(run.stack[w]) : run.stack[w][i] \in FrameType
    /\ run.turn \in 1..(W + 1)
    /\ run.epochWorked \in BOOLEAN
    /\ run.barrierTotal \in Nat
    /\ run.halted \in BOOLEAN
    /\ DOMAIN run.completed = 1..W
    /\ \A w \in 1..W :
        \A i \in 1..Len(run.completed[w]) : run.completed[w][i] \in DecisionType

TypeOK ==
    /\ W \in WorkerCounts
    /\ L \in BaseLimits
    /\ RunTypeOK(run1)
    /\ RunTypeOK(run2)

InitRun(numWorkers) ==
    [
        spent        |-> [w \in 1..numWorkers |-> 0],
        stack        |-> [w \in 1..numWorkers |-> <<>>],
        turn         |-> 1,
        epochWorked  |-> FALSE,
        barrierTotal |-> 0,
        halted       |-> FALSE,
        completed    |-> [w \in 1..numWorkers |-> <<>>]
    ]

Init ==
    /\ W \in WorkerCounts
    /\ L \in BaseLimits
    /\ run1 = InitRun(W)
    /\ run2 = InitRun(W)

-----------------------------------------------------------------------------
(* Single-run transition functions *)

(* Push a nested ClockFrame and execute one work unit inside it. *)
CanPushAndWork(run, w) ==
    /\ ~run.halted
    /\ run.turn = w
    /\ Len(run.stack[w]) < MaxDepth
    /\ ~FrameExpired(run, w)

ApplyPushAndWork(run, w) ==
    LET newDepth == Len(run.stack[w]) + 1
        frame == [
            start      |-> run.spent[w],
            cap        |-> ComputeCap(run, w, newDepth),
            depth      |-> newDepth,
            startTotal |-> TotalSpent(run)
        ]
        pushed   == Append(run.stack[w], frame)
        newSpent == run.spent[w] + 1
        newTotal == TotalSpent(run) + 1
        settled  == PopExpiredRec(pushed, run.completed[w], newSpent, newTotal)
    IN [run EXCEPT
        !.spent[w]     = newSpent,
        !.turn         = w + 1,
        !.epochWorked  = TRUE,
        !.stack[w]     = settled.stack,
        !.completed[w] = settled.completed]

(* Execute one work unit inside the current innermost ClockFrame. *)
CanWorkInFrame(run, w) ==
    /\ ~run.halted
    /\ run.turn = w
    /\ Len(run.stack[w]) > 0
    /\ ~FrameExpired(run, w)

ApplyWorkInFrame(run, w) ==
    LET newSpent == run.spent[w] + 1
        newTotal == TotalSpent(run) + 1
        settled  == PopExpiredRec(run.stack[w], run.completed[w], newSpent, newTotal)
    IN [run EXCEPT
        !.spent[w]     = newSpent,
        !.turn         = w + 1,
        !.epochWorked  = TRUE,
        !.stack[w]     = settled.stack,
        !.completed[w] = settled.completed]

(* Execute one work unit in the top frame and complete/pop it early. *)
CanWorkAndPop(run, w) ==
    /\ ~run.halted
    /\ run.turn = w
    /\ Len(run.stack[w]) > 0
    /\ ~FrameExpired(run, w)

ApplyWorkAndPop(run, w) ==
    LET newSpent == run.spent[w] + 1
        newTotal == TotalSpent(run) + 1
        len      == Len(run.stack[w])
        top      == run.stack[w][len]
        dec      == [
            depth      |-> top.depth,
            start      |-> top.start,
            cap        |-> top.cap,
            startTotal |-> top.startTotal,
            endTotal   |-> newTotal
        ]
        popped   == SubSeq(run.stack[w], 1, len - 1)
        comp1    == Append(run.completed[w], dec)
        settled  == PopExpiredRec(popped, comp1, newSpent, newTotal)
    IN [run EXCEPT
        !.spent[w]     = newSpent,
        !.turn         = w + 1,
        !.epochWorked  = TRUE,
        !.stack[w]     = settled.stack,
        !.completed[w] = settled.completed]

(* Worker w skips work in this epoch, provided another worker makes progress. *)
CanIdleSlot(run, w) ==
    /\ ~run.halted
    /\ run.turn = w
    /\ (w < W \/ run.epochWorked)

ApplyIdleSlot(run, w) ==
    [run EXCEPT !.turn = w + 1]

CanEpochBarrier(run) ==
    /\ ~run.halted
    /\ run.turn = W + 1
    /\ run.epochWorked

ApplyEpochBarrier(run, limit) ==
    LET total == TotalSpent(run)
    IN IF total >= limit
       THEN [run EXCEPT
                !.barrierTotal = total,
                !.turn         = 1,
                !.epochWorked  = FALSE,
                !.halted       = TRUE]
       ELSE [run EXCEPT
                !.barrierTotal = total,
                !.turn         = 1,
                !.epochWorked  = FALSE]

-----------------------------------------------------------------------------
(* Coupled twin-run Next relation *)

StepBothWorker ==
    /\ ~run1.halted
    /\ ~run2.halted
    /\ LET w == run1.turn
       IN /\ w \in 1..W
          /\ \/ (CanPushAndWork(run1, w) /\ CanPushAndWork(run2, w)
                 /\ run1' = ApplyPushAndWork(run1, w)
                 /\ run2' = ApplyPushAndWork(run2, w))
             \/ (CanWorkInFrame(run1, w) /\ CanWorkInFrame(run2, w)
                 /\ run1' = ApplyWorkInFrame(run1, w)
                 /\ run2' = ApplyWorkInFrame(run2, w))
             \/ (CanWorkAndPop(run1, w) /\ CanWorkAndPop(run2, w)
                 /\ run1' = ApplyWorkAndPop(run1, w)
                 /\ run2' = ApplyWorkAndPop(run2, w))
             \/ (CanIdleSlot(run1, w) /\ CanIdleSlot(run2, w)
                 /\ run1' = ApplyIdleSlot(run1, w)
                 /\ run2' = ApplyIdleSlot(run2, w))
    /\ UNCHANGED <<W, L>>

StepBothBarrier ==
    /\ CanEpochBarrier(run1)
    /\ CanEpochBarrier(run2)
    /\ run1' = ApplyEpochBarrier(run1, L)
    /\ run2' = ApplyEpochBarrier(run2, 2 * L)
    /\ UNCHANGED <<W, L>>

TrimPostLimit(run) ==
    [run EXCEPT !.completed = [w \in 1..W |-> StrictPrefix(@[w], L)]]

StepRun2Only ==
    /\ run1.halted
    /\ ~run2.halted
    /\ UNCHANGED <<W, L, run1>>
    /\ ( \/ (LET w == run2.turn
             IN /\ w \in 1..W
                /\ \/ (CanPushAndWork(run2, w)
                       /\ run2' = TrimPostLimit(ApplyPushAndWork(run2, w)))
                   \/ (CanWorkInFrame(run2, w)
                       /\ run2' = TrimPostLimit(ApplyWorkInFrame(run2, w)))
                   \/ (CanWorkAndPop(run2, w)
                       /\ run2' = TrimPostLimit(ApplyWorkAndPop(run2, w)))
                   \/ (CanIdleSlot(run2, w)
                       /\ run2' = TrimPostLimit(ApplyIdleSlot(run2, w))))
         \/ (CanEpochBarrier(run2)
             /\ run2' = TrimPostLimit(ApplyEpochBarrier(run2, 2 * L))) )

DoneStutter ==
    /\ run1.halted
    /\ run2.halted
    /\ UNCHANGED vars

Next ==
    \/ StepBothWorker
    \/ StepBothBarrier
    \/ StepRun2Only
    \/ DoneStutter

Spec == Init /\ [][Next]_vars

-----------------------------------------------------------------------------
(* Invariants and temporal properties *)

StackDepthBounded ==
    /\ \A w \in 1..W : Len(run1.stack[w]) <= MaxDepth
    /\ \A w \in 1..W : Len(run2.stack[w]) <= MaxDepth

RunFrameMonotone(run) ==
    \A w \in 1..W :
        LET s == run.stack[w]
        IN \A i \in 1..Len(s) :
            /\ s[i].depth = i
            /\ s[i].start <= run.spent[w]
            /\ s[i].start < s[i].cap
            /\ run.spent[w] < s[i].cap
            /\ (i < Len(s) =>
                /\ s[i].start <= s[i + 1].start
                /\ s[i + 1].cap <= s[i].cap)

FrameMonotone ==
    /\ RunFrameMonotone(run1)
    /\ RunFrameMonotone(run2)

(*
 * Every completed decision whose start and completion occurred strictly
 * before total_spent >= L must appear identically in both the L run and
 * the 2*L run.
 *)
PrefixInvariance ==
    \A w \in 1..W :
        StrictPrefix(run1.completed[w], L) = StrictPrefix(run2.completed[w], L)

SpentMonotone ==
    [][\A w \in 1..W :
        /\ run1'.spent[w] >= run1.spent[w]
        /\ run2'.spent[w] >= run2.spent[w]]_vars

=============================================================================
