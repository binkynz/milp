------------------------- MODULE ViprTreeStitching -------------------------
(*
 * Formal model of parallel worker-local VIPR proof fragment recording,
 * canonical epoch-barrier tree stitching into a shared immutable ProofDag,
 * CutPool eviction independence, cross-worker disjunction (uns) stitching,
 * gridded integer-objective CutoffRef discharge, and two-pass iterative
 * Enter/Exit DFS topological line emission.
 *
 * Models two logical workers (1..W, W = 2) across bounded epochs (1..MaxEpochs)
 * over a search tree (nodes 1..MaxNodes, where 1 is root and 2, 3 are child
 * branches) using coupled twin runs (runA, runB) with distinct intra-epoch
 * worker arrival schedules (<<1, 2>> vs <<2, 1>>) and independent CutPool
 * cache evictions.
 *
 * Key properties:
 * - AcyclicAndAncestorOwned: every local and committed proof step references
 *   only problem axioms, prior-epoch committed global lemmas, ancestor branch
 *   assumptions, active gridded CutoffRef assumptions, or strictly earlier
 *   same-worker steps, with zero cycles and zero sibling or foreign-worker refs.
 * - ClosedLeavesExactCertified: intermediate SteeringOnly/Direct LP probes on
 *   open nodes never pollute ProofDag or close nodes; every closed/fathomed
 *   leaf (including WorkLimit partial closures) holds an exact verified
 *   SafeBound, Farkas, or Unsplit certificate step.
 * - CutPoolEvictionIndependent: evicting cuts from CutPool never invalidates
 *   or alters any ProofStepId reference in ProofDag, worker fragments, tree
 *   nodes, or emitted lines.
 * - LineRefsStrictlyEarlier: two-pass iterative Enter/Exit DFS emits lines in
 *   strict topological order with every dependency line < currentLine.
 * - FinalAssumptionsEmpty: the root emitted claim discharges all branch and
 *   gridded CutoffRef assumptions across Optimal, Infeasible, and WorkLimit.
 * - CanonicalStitchDeterminism: the stitched ProofDag and emitted topological
 *   line sequence depend strictly on canonical WorkerId order (1..W) and tree
 *   structure, verified across distinct intra-epoch worker arrival schedules.
 *)

EXTENDS Integers, Naturals, Sequences, FiniteSets, TLC

CONSTANTS
    W,              \* Number of logical workers (2)
    MaxEpochs,      \* Maximum epoch horizon (e.g. 3)
    MaxNodes        \* Maximum search-tree nodes (3: root 1, children 2 & 3)

VARIABLES
    runA,           \* Run executing intra-epoch worker schedule <<1, 2>>
    runB,           \* Run executing intra-epoch worker schedule <<2, 1>>
    epochActs,      \* <<act1, act2>> selected for the current epoch
    slotPhase       \* "Idle" | "Slot1Done" (mid-epoch arrival asymmetry)

vars == <<runA, runB, epochActs, slotPhase>>

Workers == 1..W
NumAxioms == 2
MaxDagSteps == 24

StepKinds == {
    "Axiom", "GlobalLemma", "BranchAsm", "CutoffAsm",
    "CutoffAboveAsm", "Linear", "Rounded", "Unsplit"
}

CertSources == {
    "Axiom", "Lemma", "Assumption", "SafeBound", "Farkas", "Unsplit"
}

SteeringPolicies == {"SteeringOnly", "Direct"}

RunPhases == {
    "EpochWork", "BarrierReady", "PostBarrier",
    "TerminalReady", "Emitting", "Emitted"
}

StopReasons == {"None", "Optimal", "Infeasible", "WorkLimit"}
NodeStates == {"Uncreated", "Open", "Branched", "Closed"}
ClaimKinds == {"None", "Absurd", "Bound"}
DfsMarks == {"Unvisited", "Visiting", "Visited"}

-----------------------------------------------------------------------------
(* Helper operators *)

IsAncestor(a, b) ==
    (a = b) \/ (a = 1 /\ b \in 1..MaxNodes)

RefGlobal(gId) == [kind |-> "Global", id |-> gId]
RefLocal(idx)  == [kind |-> "Local", idx |-> idx]

MkLocalStep(kind, nodeId, deps, isCut, isClaim, claimKind, certSource) ==
    [
        kind       |-> kind,
        nodeId     |-> nodeId,
        deps       |-> deps,
        isCut      |-> isCut,
        isClaim    |-> isClaim,
        claimKind  |-> claimKind,
        certSource |-> certSource
    ]

EmptyNode == [
    state       |-> "Uncreated",
    asmStep     |-> 0,
    leftChild   |-> 0,
    rightChild  |-> 0,
    claimKind   |-> "None",
    claimStep   |-> 0,
    closedEpoch |-> 0,
    closedBy    |-> 0
]

RootNode == [EmptyNode EXCEPT !.state = "Open"]

InitialAxioms == <<
    [id |-> 1, kind |-> "Axiom", certSource |-> "Axiom", epoch |-> 0, worker |-> 0,
     nodeId |-> 0, deps |-> <<>>, assumptions |-> {}],
    [id |-> 2, kind |-> "Axiom", certSource |-> "Axiom", epoch |-> 0, worker |-> 0,
     nodeId |-> 0, deps |-> <<>>, assumptions |-> {}]
>>

InitRun == [
    epoch            |-> 1,
    phase            |-> "EpochWork",
    stopReason       |-> "None",
    proofDag         |-> InitialAxioms,
    committedLen     |-> NumAxioms,
    localFrag        |-> [w \in Workers |-> <<>>],
    workerDone       |-> [w \in Workers |-> FALSE],
    arrivalOrder     |-> <<>>,
    lastArrival      |-> <<>>,
    nodeTree         |-> [n \in 1..MaxNodes |-> IF n = 1 THEN RootNode ELSE EmptyNode],
    cutoffStep       |-> 0,
    cutoffGridded    |-> FALSE,
    steeringObserved |-> FALSE,
    cutPool          |-> {},
    evictedCuts      |-> {},
    finalRoot        |-> 0,
    dfsStack         |-> <<>>,
    dfsMarks         |-> <<>>,
    dfsLineOf        |-> <<>>,
    postorder        |-> <<>>,
    emitted          |-> <<>>,
    emitError        |-> FALSE
]

RECURSIVE LastGlobalLemmaRec(_, _)
LastGlobalLemmaRec(dag, idx) ==
    IF idx < 1 THEN 0
    ELSE IF dag[idx].kind = "GlobalLemma" THEN idx
    ELSE LastGlobalLemmaRec(dag, idx - 1)

LastGlobalLemma(dag) == LastGlobalLemmaRec(dag, Len(dag))

-----------------------------------------------------------------------------
(* Worker-local fragment construction *)

BuildLocalFrag(run, act) ==
    LET prevLemma == LastGlobalLemma(run.proofDag)
        secondGlobal == IF prevLemma > 0 THEN prevLemma ELSE 2
    IN CASE act.tag = "Idle" -> <<>>
         [] act.tag = "SteerProbe" -> <<>>
         [] act.tag = "DeriveLemma" ->
                <<MkLocalStep(
                    "GlobalLemma", 0,
                    <<RefGlobal(1), RefGlobal(secondGlobal)>>,
                    TRUE, FALSE, "None", "Lemma")>>
         [] act.tag = "EnableCutoff" ->
                <<MkLocalStep("CutoffAsm", 0, <<>>, FALSE, FALSE, "None", "Assumption")>>
         [] act.tag = "BranchRoot" ->
                <<
                    MkLocalStep("BranchAsm", 2, <<>>, FALSE, FALSE, "None", "Assumption"),
                    MkLocalStep("BranchAsm", 3, <<>>, FALSE, FALSE, "None", "Assumption")
                >>
         [] act.tag = "CloseNode" ->
                LET nid == act.nid
                    asmId == run.nodeTree[nid].asmStep
                    baseRef == IF asmId > 0 THEN RefGlobal(asmId) ELSE RefGlobal(1)
                    cutRef == IF act.useCutoff /\ run.cutoffStep > 0
                              THEN <<RefGlobal(run.cutoffStep)>>
                              ELSE <<>>
                    lemmaRef == IF prevLemma > 0
                                THEN RefGlobal(prevLemma)
                                ELSE RefGlobal(2)
                    leafCert == IF act.claimKind = "Absurd"
                                THEN "Farkas"
                                ELSE "SafeBound"
                IN IF act.twoStep
                   THEN <<
                            MkLocalStep(
                                "Rounded", nid,
                                <<baseRef, lemmaRef>>,
                                TRUE, FALSE, "None", "SafeBound"),
                            MkLocalStep(
                                "Linear", nid,
                                <<RefLocal(1)>> \o cutRef,
                                FALSE, TRUE, act.claimKind, leafCert)
                        >>
                   ELSE <<
                            MkLocalStep(
                                "Linear", nid,
                                <<baseRef, lemmaRef>> \o cutRef,
                                FALSE, TRUE, act.claimKind, leafCert)
                        >>

ApplyWorkerAction(run, w, act) ==
    LET frag == BuildLocalFrag(run, act)
    IN [run EXCEPT
            !.localFrag[w]     = frag,
            !.workerDone[w]    = TRUE,
            !.arrivalOrder     = Append(@, w),
            !.steeringObserved = @ \/ (act.tag = "SteerProbe")]

ValidWorkerActions(run, w) ==
    LET openNodes == {n \in 1..MaxNodes : run.nodeTree[n].state = "Open"}
        closeActs == UNION {
            {[tag       |-> "CloseNode",
              nid       |-> n,
              claimKind |-> ck,
              useCutoff |-> uc,
              twoStep   |-> ts] :
             ck \in {"Absurd", "Bound"},
             uc \in (IF n = 2 /\ run.cutoffStep > 0
                     THEN {FALSE, TRUE}
                     ELSE IF run.cutoffStep > 0 THEN {TRUE} ELSE {FALSE}),
             ts \in (IF n = 1 THEN {FALSE} ELSE BOOLEAN)} :
            n \in openNodes
        }
        steerActs ==
            IF openNodes /= {} /\ ~run.steeringObserved
            THEN {[tag |-> "SteerProbe", policy |-> p] : p \in SteeringPolicies}
            ELSE {}
        lemmaActs ==
            IF run.epoch < MaxEpochs /\ LastGlobalLemma(run.proofDag) = 0
            THEN {[tag |-> "DeriveLemma"]}
            ELSE {}
        cutoffActs ==
            IF run.cutoffStep = 0 /\ run.epoch < MaxEpochs
            THEN {[tag |-> "EnableCutoff"]}
            ELSE {}
        branchActs ==
            IF run.nodeTree[1].state = "Open" /\ run.epoch = 1
            THEN {[tag |-> "BranchRoot"]}
            ELSE {}
    IN {[tag |-> "Idle"]} \cup steerActs \cup lemmaActs \cup cutoffActs \cup branchActs \cup closeActs

CompatiblePair(act1, act2) ==
    /\ ~((act1.tag \in {"Idle", "SteerProbe"}) /\ (act2.tag \in {"Idle", "SteerProbe"}))
    /\ ~(act1.tag = "BranchRoot" /\ act2.tag = "BranchRoot")
    /\ ~(act1.tag = "EnableCutoff" /\ act2.tag = "EnableCutoff")
    /\ (act1.tag = "BranchRoot" =>
            (act2.tag /= "CloseNode" /\ act2.tag /= "BranchRoot"))
    /\ (act2.tag = "BranchRoot" =>
            (act1.tag /= "CloseNode" /\ act1.tag /= "BranchRoot"))
    /\ (act1.tag = "CloseNode" /\ act2.tag = "CloseNode" =>
            act1.nid /= act2.nid)

-----------------------------------------------------------------------------
(* Canonical epoch-barrier stitching in WorkerId order 1..W *)

RECURSIVE AppendFragRec(_, _, _, _, _, _)
AppendFragRec(dag, frag, idx, wBase, w, ep) ==
    IF idx > Len(frag) THEN dag
    ELSE LET st == frag[idx]
             gid == Len(dag) + 1
             deps == [j \in 1..Len(st.deps) |->
                         IF st.deps[j].kind = "Global" THEN st.deps[j].id
                         ELSE wBase + st.deps[j].idx]
             asms == IF st.kind \in {"BranchAsm", "CutoffAsm", "CutoffAboveAsm"}
                     THEN {gid}
                     ELSE IF st.kind \in {"Axiom", "GlobalLemma"}
                     THEN {}
                     ELSE UNION {dag[deps[j]].assumptions : j \in 1..Len(deps)}
             node == [
                 id          |-> gid,
                 kind        |-> st.kind,
                 certSource  |-> st.certSource,
                 epoch       |-> ep,
                 worker      |-> w,
                 nodeId      |-> st.nodeId,
                 deps        |-> deps,
                 assumptions |-> asms
             ]
         IN AppendFragRec(Append(dag, node), frag, idx + 1, wBase, w, ep)

RECURSIVE UpdateTreeFromFragRec(_, _, _, _, _, _)
UpdateTreeFromFragRec(tree, frag, idx, wBase, w, ep) ==
    IF idx > Len(frag) THEN tree
    ELSE LET st == frag[idx]
             gid == wBase + idx
             tree1 ==
                 IF st.kind = "BranchAsm" THEN
                     LET t0 == [tree EXCEPT ![1] =
                                    [@ EXCEPT !.state = "Branched",
                                              !.leftChild = 2,
                                              !.rightChild = 3]]
                     IN [t0 EXCEPT ![st.nodeId] =
                            [@ EXCEPT !.state = "Open", !.asmStep = gid]]
                 ELSE IF st.isClaim THEN
                     [tree EXCEPT ![st.nodeId] =
                         [@ EXCEPT !.state = "Closed",
                                   !.claimKind = st.claimKind,
                                   !.claimStep = gid,
                                   !.closedEpoch = ep,
                                   !.closedBy = w]]
                 ELSE tree
         IN UpdateTreeFromFragRec(tree1, frag, idx + 1, wBase, w, ep)

RECURSIVE CutoffFromFragRec(_, _, _, _)
CutoffFromFragRec(curCutoff, frag, idx, wBase) ==
    IF idx > Len(frag) THEN curCutoff
    ELSE LET gid == wBase + idx
             next == IF frag[idx].kind = "CutoffAsm" THEN gid ELSE curCutoff
         IN CutoffFromFragRec(next, frag, idx + 1, wBase)

RECURSIVE CutsFromFragRec(_, _, _, _)
CutsFromFragRec(curPool, frag, idx, wBase) ==
    IF idx > Len(frag) THEN curPool
    ELSE LET gid == wBase + idx
             next == IF frag[idx].isCut THEN curPool \cup {gid} ELSE curPool
         IN CutsFromFragRec(next, frag, idx + 1, wBase)

AppendUnsplit(dag, ep, nodeId, d1, a1, d2, a2) ==
    LET gid == Len(dag) + 1
        asms == (dag[d1].assumptions \ {a1}) \cup (dag[d2].assumptions \ {a2})
        node == [
            id          |-> gid,
            kind        |-> "Unsplit",
            certSource  |-> "Unsplit",
            epoch       |-> ep,
            worker      |-> 0,
            nodeId      |-> nodeId,
            deps        |-> <<d1, a1, d2, a2>>,
            assumptions |-> asms
        ]
    IN Append(dag, node)

CanonicalBarrierStitch(run) ==
    LET ep == run.epoch
        base1 == Len(run.proofDag)
        frag1 == run.localFrag[1]
        dag1 == AppendFragRec(run.proofDag, frag1, 1, base1, 1, ep)
        tree1 == UpdateTreeFromFragRec(run.nodeTree, frag1, 1, base1, 1, ep)
        cut1 == CutoffFromFragRec(run.cutoffStep, frag1, 1, base1)
        pool1 == CutsFromFragRec(run.cutPool, frag1, 1, base1)

        base2 == Len(dag1)
        frag2 == run.localFrag[2]
        dag2 == AppendFragRec(dag1, frag2, 1, base2, 2, ep)
        tree2 == UpdateTreeFromFragRec(tree1, frag2, 1, base2, 2, ep)
        cut2 == CutoffFromFragRec(cut1, frag2, 1, base2)
        pool2 == CutsFromFragRec(pool1, frag2, 1, base2)

        canUnsplitRoot ==
            /\ tree2[1].state = "Branched"
            /\ tree2[2].state = "Closed"
            /\ tree2[3].state = "Closed"

        dag3 ==
            IF canUnsplitRoot
            THEN AppendUnsplit(
                    dag2, ep, 1,
                    tree2[2].claimStep, tree2[2].asmStep,
                    tree2[3].claimStep, tree2[3].asmStep)
            ELSE dag2

        rootClaim ==
            IF tree2[2].claimKind = "Absurd" /\ tree2[3].claimKind = "Absurd"
            THEN "Absurd"
            ELSE "Bound"

        tree3 ==
            IF canUnsplitRoot
            THEN [tree2 EXCEPT ![1] =
                    [@ EXCEPT !.state = "Closed",
                              !.claimKind = rootClaim,
                              !.claimStep = Len(dag3),
                              !.closedEpoch = ep,
                              !.closedBy = 0]]
            ELSE tree2

        doneReason ==
            IF tree3[1].state = "Closed"
            THEN IF tree3[1].claimKind = "Absurd" /\ cut2 = 0
                 THEN "Infeasible"
                 ELSE "Optimal"
            ELSE IF ep = MaxEpochs THEN "WorkLimit"
            ELSE "None"
    IN [run EXCEPT
            !.phase         = "PostBarrier",
            !.stopReason    = doneReason,
            !.proofDag      = dag3,
            !.committedLen  = Len(dag3),
            !.localFrag     = [w \in Workers |-> <<>>],
            !.workerDone    = [w \in Workers |-> FALSE],
            !.lastArrival   = run.arrivalOrder,
            !.arrivalOrder  = <<>>,
            !.nodeTree      = tree3,
            !.cutoffStep    = cut2,
            !.cutoffGridded = (cut2 > 0),
            !.cutPool       = pool2]

-----------------------------------------------------------------------------
(* Terminal completion (Optimal / Infeasible / WorkLimit) & CutoffRef discharge *)

CloseOpenNodePartial(dag, tree, nid, ep, cutStep) ==
    IF tree[nid].state /= "Open"
    THEN [dag |-> dag, tree |-> tree]
    ELSE LET gid == Len(dag) + 1
             asmId == tree[nid].asmStep
             baseDeps == IF asmId > 0 THEN <<asmId, 1>> ELSE <<1>>
             deps == IF cutStep > 0 THEN Append(baseDeps, cutStep) ELSE baseDeps
             asms == UNION {dag[deps[j]].assumptions : j \in 1..Len(deps)}
             node == [
                 id          |-> gid,
                 kind        |-> "Linear",
                 certSource  |-> "SafeBound",
                 epoch       |-> ep,
                 worker      |-> 0,
                 nodeId      |-> nid,
                 deps        |-> deps,
                 assumptions |-> asms
             ]
         IN [
             dag  |-> Append(dag, node),
             tree |-> [tree EXCEPT ![nid] =
                         [@ EXCEPT !.state = "Closed",
                                   !.claimKind = "Bound",
                                   !.claimStep = gid,
                                   !.closedEpoch = ep,
                                   !.closedBy = 0]]
         ]

DischargeCutoffOnDag(dag, rootStep, ep, cutStep) ==
    IF cutStep = 0
    THEN [dag |-> dag, finalRoot |-> rootStep]
    ELSE LET aboveId == Len(dag) + 1
             aboveNode == [
                 id          |-> aboveId,
                 kind        |-> "CutoffAboveAsm",
                 certSource  |-> "Assumption",
                 epoch       |-> ep,
                 worker      |-> 0,
                 nodeId      |-> 0,
                 deps        |-> <<>>,
                 assumptions |-> {aboveId}
             ]
             dag1 == Append(dag, aboveNode)
             dag2 == AppendUnsplit(dag1, ep, 1, rootStep, cutStep, aboveId, aboveId)
         IN [dag |-> dag2, finalRoot |-> Len(dag2)]

ApplyFinalizeTerminal(run, forcedWorkLimit) ==
    LET ep == run.epoch
        r0 == CloseOpenNodePartial(run.proofDag, run.nodeTree, 2, ep, run.cutoffStep)
        r1 == CloseOpenNodePartial(r0.dag, r0.tree, 3, ep, run.cutoffStep)
        r2 == CloseOpenNodePartial(r1.dag, r1.tree, 1, ep, run.cutoffStep)
        canUnsplit ==
            /\ r2.tree[1].state = "Branched"
            /\ r2.tree[2].state = "Closed"
            /\ r2.tree[3].state = "Closed"
        dagAfterTree ==
            IF canUnsplit
            THEN AppendUnsplit(
                    r2.dag, ep, 1,
                    r2.tree[2].claimStep, r2.tree[2].asmStep,
                    r2.tree[3].claimStep, r2.tree[3].asmStep)
            ELSE r2.dag
        rootClaim ==
            IF canUnsplit THEN
                (IF r2.tree[2].claimKind = "Absurd" /\ r2.tree[3].claimKind = "Absurd"
                 THEN "Absurd" ELSE "Bound")
            ELSE r2.tree[1].claimKind
        treeAfterTree ==
            IF canUnsplit
            THEN [r2.tree EXCEPT ![1] =
                    [@ EXCEPT !.state = "Closed",
                              !.claimKind = rootClaim,
                              !.claimStep = Len(dagAfterTree),
                              !.closedEpoch = ep,
                              !.closedBy = 0]]
            ELSE r2.tree
        rootStep == treeAfterTree[1].claimStep
        discharged == DischargeCutoffOnDag(dagAfterTree, rootStep, ep, run.cutoffStep)
        finalStop ==
            IF forcedWorkLimit THEN "WorkLimit"
            ELSE run.stopReason
    IN [run EXCEPT
            !.phase        = "TerminalReady",
            !.stopReason   = finalStop,
            !.proofDag     = discharged.dag,
            !.committedLen = Len(discharged.dag),
            !.nodeTree     = treeAfterTree,
            !.finalRoot    = discharged.finalRoot]

-----------------------------------------------------------------------------
(* Two-pass iterative Enter/Exit DFS emission *)

MinSet(S) ==
    CHOOSE x \in S : \A y \in S : x <= y

RECURSIVE DfsPass1Rec(_, _, _, _, _)
DfsPass1Rec(dag, stack, marks, lineOf, postorder) ==
    IF Len(stack) = 0 THEN
        [marks     |-> marks,
         lineOf    |-> lineOf,
         postorder |-> postorder,
         emitError |-> FALSE]
    ELSE LET frame == Head(stack)
             rest  == Tail(stack)
             id    == frame.id
             n     == Len(dag)
         IN IF id \notin 1..n THEN
                [marks     |-> marks,
                 lineOf    |-> lineOf,
                 postorder |-> postorder,
                 emitError |-> TRUE]
            ELSE IF frame.op = "Enter" THEN
                IF marks[id] = "Visited" THEN
                    DfsPass1Rec(dag, rest, marks, lineOf, postorder)
                ELSE IF marks[id] = "Visiting" THEN
                    [marks     |-> marks,
                     lineOf    |-> lineOf,
                     postorder |-> postorder,
                     emitError |-> TRUE]
                ELSE IF dag[id].kind = "Axiom" THEN
                    DfsPass1Rec(
                        dag, rest,
                        [marks EXCEPT ![id] = "Visited"],
                        [lineOf EXCEPT ![id] = id],
                        postorder)
                ELSE
                    LET deps == dag[id].deps
                        enterChildren == [j \in 1..Len(deps) |-> [op |-> "Enter", id |-> deps[j]]]
                        exitSelf == <<[op |-> "Exit", id |-> id]>>
                    IN DfsPass1Rec(
                        dag,
                        enterChildren \o exitSelf \o rest,
                        [marks EXCEPT ![id] = "Visiting"],
                        lineOf,
                        postorder)
            ELSE (* frame.op = "Exit" *)
                IF marks[id] = "Visiting" THEN
                    LET newPost == Append(postorder, id)
                        lineNum == NumAxioms + Len(newPost)
                    IN DfsPass1Rec(
                        dag,
                        rest,
                        [marks EXCEPT ![id] = "Visited"],
                        [lineOf EXCEPT ![id] = lineNum],
                        newPost)
                ELSE
                    DfsPass1Rec(dag, rest, marks, lineOf, postorder)

EmitPass1Run(run) ==
    LET n == Len(run.proofDag)
        res == DfsPass1Rec(
                   run.proofDag,
                   <<[op |-> "Enter", id |-> run.finalRoot]>>,
                   [i \in 1..n |-> "Unvisited"],
                   [i \in 1..n |-> 0],
                   <<>>)
    IN [run EXCEPT
            !.phase     = "Emitting",
            !.dfsStack  = <<>>,
            !.dfsMarks  = res.marks,
            !.dfsLineOf = res.lineOf,
            !.postorder = res.postorder,
            !.emitted   = <<>>,
            !.emitError = res.emitError]

FinishEmitPass2Run(run) ==
    LET em == [k \in 1..Len(run.postorder) |->
                  LET sid  == run.postorder[k]
                      node == run.proofDag[sid]
                  IN [
                      stepId      |-> sid,
                      line        |-> run.dfsLineOf[sid],
                      kind        |-> node.kind,
                      depLines    |-> [j \in 1..Len(node.deps) |->
                                          run.dfsLineOf[node.deps[j]]],
                      assumptions |-> node.assumptions
                  ]]
    IN [run EXCEPT
            !.phase   = "Emitted",
            !.emitted = em]

-----------------------------------------------------------------------------
(* Type invariant and initial state *)

RefType ==
    [kind : {"Global"}, id : 1..MaxDagSteps]
    \cup [kind : {"Local"}, idx : 1..4]

LocalStepOK(st) ==
    /\ st.kind \in {"GlobalLemma", "BranchAsm", "CutoffAsm", "Linear", "Rounded"}
    /\ st.certSource \in CertSources
    /\ st.nodeId \in 0..MaxNodes
    /\ Len(st.deps) <= 3
    /\ \A j \in 1..Len(st.deps) : st.deps[j] \in RefType
    /\ st.isCut \in BOOLEAN
    /\ st.isClaim \in BOOLEAN
    /\ st.claimKind \in ClaimKinds

NodeRecOK(nr) ==
    /\ nr.state \in NodeStates
    /\ nr.asmStep \in 0..MaxDagSteps
    /\ nr.leftChild \in 0..MaxNodes
    /\ nr.rightChild \in 0..MaxNodes
    /\ nr.claimKind \in ClaimKinds
    /\ nr.claimStep \in 0..MaxDagSteps
    /\ nr.closedEpoch \in 0..MaxEpochs
    /\ nr.closedBy \in 0..W

RunTypeOK(run) ==
    /\ run.epoch \in 1..MaxEpochs
    /\ run.phase \in RunPhases
    /\ run.stopReason \in StopReasons
    /\ Len(run.proofDag) \in NumAxioms..MaxDagSteps
    /\ \A i \in 1..Len(run.proofDag) :
        LET n == run.proofDag[i]
        IN /\ n.id = i
           /\ n.kind \in StepKinds
           /\ n.certSource \in CertSources
           /\ n.epoch \in 0..MaxEpochs
           /\ n.worker \in 0..W
           /\ n.nodeId \in 0..MaxNodes
           /\ Len(n.deps) <= 4
           /\ \A j \in 1..Len(n.deps) : n.deps[j] \in 1..MaxDagSteps
           /\ n.assumptions \subseteq (1..Len(run.proofDag))
    /\ run.committedLen \in NumAxioms..Len(run.proofDag)
    /\ \A w \in Workers :
        /\ Len(run.localFrag[w]) <= 2
        /\ \A k \in 1..Len(run.localFrag[w]) : LocalStepOK(run.localFrag[w][k])
    /\ run.workerDone \in [Workers -> BOOLEAN]
    /\ Len(run.arrivalOrder) <= W
    /\ \A i \in 1..Len(run.arrivalOrder) : run.arrivalOrder[i] \in Workers
    /\ Len(run.lastArrival) <= W
    /\ \A i \in 1..Len(run.lastArrival) : run.lastArrival[i] \in Workers
    /\ \A n \in 1..MaxNodes : NodeRecOK(run.nodeTree[n])
    /\ run.cutoffStep \in 0..Len(run.proofDag)
    /\ run.cutoffGridded \in BOOLEAN
    /\ run.steeringObserved \in BOOLEAN
    /\ run.cutPool \subseteq (1..Len(run.proofDag))
    /\ run.evictedCuts \subseteq (1..Len(run.proofDag))
    /\ run.finalRoot \in 0..Len(run.proofDag)
    /\ \A i \in 1..Len(run.dfsStack) :
        /\ run.dfsStack[i].op \in {"Enter", "Exit"}
        /\ run.dfsStack[i].id \in 1..MaxDagSteps
    /\ (run.phase \in {"Emitting", "Emitted"}) =>
        /\ DOMAIN run.dfsMarks = 1..Len(run.proofDag)
        /\ \A i \in 1..Len(run.proofDag) : run.dfsMarks[i] \in DfsMarks
        /\ DOMAIN run.dfsLineOf = 1..Len(run.proofDag)
        /\ \A i \in 1..Len(run.proofDag) : run.dfsLineOf[i] \in 0..MaxDagSteps
    /\ (run.phase \notin {"Emitting", "Emitted"}) =>
        /\ run.dfsMarks = <<>>
        /\ run.dfsLineOf = <<>>
    /\ Len(run.postorder) <= Len(run.proofDag)
    /\ \A i \in 1..Len(run.postorder) : run.postorder[i] \in 1..Len(run.proofDag)
    /\ Len(run.emitted) <= Len(run.proofDag)
    /\ \A k \in 1..Len(run.emitted) :
        /\ run.emitted[k].stepId \in 1..Len(run.proofDag)
        /\ run.emitted[k].line \in 1..MaxDagSteps
        /\ run.emitted[k].kind \in StepKinds
        /\ Len(run.emitted[k].depLines) <= 4
        /\ \A j \in 1..Len(run.emitted[k].depLines) :
            run.emitted[k].depLines[j] \in 0..MaxDagSteps
        /\ run.emitted[k].assumptions \subseteq (1..Len(run.proofDag))
    /\ run.emitError \in BOOLEAN

TypeOK ==
    /\ RunTypeOK(runA)
    /\ RunTypeOK(runB)
    /\ slotPhase \in {"Idle", "Slot1Done"}

Init ==
    /\ runA      = InitRun
    /\ runB      = InitRun
    /\ epochActs = <<[tag |-> "Idle"], [tag |-> "Idle"]>>
    /\ slotPhase = "Idle"

-----------------------------------------------------------------------------
(* Next-state relation *)

(* Slot 1 of epoch: runA runs Worker 1 first, while runB runs Worker 2 first. *)
EpochSlot1 ==
    /\ runA.phase = "EpochWork"
    /\ runB.phase = "EpochWork"
    /\ slotPhase = "Idle"
    /\ \E act1 \in ValidWorkerActions(runA, 1), act2 \in ValidWorkerActions(runB, 2) :
        /\ CompatiblePair(act1, act2)
        /\ runA'      = ApplyWorkerAction(runA, 1, act1)
        /\ runB'      = ApplyWorkerAction(runB, 2, act2)
        /\ epochActs' = <<act1, act2>>
        /\ slotPhase' = "Slot1Done"

(* Slot 2 of epoch: runA runs Worker 2 second, while runB runs Worker 1 second. *)
EpochSlot2 ==
    /\ runA.phase = "EpochWork"
    /\ runB.phase = "EpochWork"
    /\ slotPhase = "Slot1Done"
    /\ runA'      = [ApplyWorkerAction(runA, 2, epochActs[2]) EXCEPT !.phase = "BarrierReady"]
    /\ runB'      = [ApplyWorkerAction(runB, 1, epochActs[1]) EXCEPT !.phase = "BarrierReady"]
    /\ slotPhase' = "Idle"
    /\ UNCHANGED epochActs

(* Both runs stitch worker fragments in canonical WorkerId order 1..W. *)
BarrierStitch ==
    /\ runA.phase = "BarrierReady"
    /\ runB.phase = "BarrierReady"
    /\ runA' = CanonicalBarrierStitch(runA)
    /\ runB' = CanonicalBarrierStitch(runB)
    /\ UNCHANGED <<epochActs, slotPhase>>

(* Explicit CutPool cache eviction on runA or runB independently. *)
EvictCutPoolA ==
    /\ runA.phase = "PostBarrier"
    /\ runA.cutPool /= {}
    /\ LET cid == MinSet(runA.cutPool)
       IN runA' = [runA EXCEPT
                      !.cutPool = @ \ {cid},
                      !.evictedCuts = @ \cup {cid}]
    /\ UNCHANGED <<runB, epochActs, slotPhase>>

EvictCutPoolB ==
    /\ runB.phase = "PostBarrier"
    /\ runB.cutPool /= {}
    /\ LET cid == MinSet(runB.cutPool)
       IN runB' = [runB EXCEPT
                      !.cutPool = @ \ {cid},
                      !.evictedCuts = @ \cup {cid}]
    /\ UNCHANGED <<runA, epochActs, slotPhase>>

(* Advance to the next epoch when work remains and epoch < MaxEpochs. *)
AdvanceEpoch ==
    /\ runA.phase = "PostBarrier"
    /\ runB.phase = "PostBarrier"
    /\ runA.stopReason = "None"
    /\ runA.epoch < MaxEpochs
    /\ runA' = [runA EXCEPT !.epoch = @ + 1, !.phase = "EpochWork"]
    /\ runB' = [runB EXCEPT !.epoch = @ + 1, !.phase = "EpochWork"]
    /\ UNCHANGED <<epochActs, slotPhase>>

(* Finalize terminal proof (Optimal/Infeasible/WorkLimit) or trigger WorkLimit early. *)
FinalizeTerminal ==
    /\ runA.phase = "PostBarrier"
    /\ runB.phase = "PostBarrier"
    /\ \/ (runA.stopReason /= "None"
           /\ runA' = ApplyFinalizeTerminal(runA, FALSE)
           /\ runB' = ApplyFinalizeTerminal(runB, FALSE))
       \/ (runA.stopReason = "None"
           /\ runA' = ApplyFinalizeTerminal(runA, TRUE)
           /\ runB' = ApplyFinalizeTerminal(runB, TRUE))
    /\ UNCHANGED <<epochActs, slotPhase>>

EmitPass1 ==
    /\ runA.phase = "TerminalReady"
    /\ runB.phase = "TerminalReady"
    /\ runA' = EmitPass1Run(runA)
    /\ runB' = EmitPass1Run(runB)
    /\ UNCHANGED <<epochActs, slotPhase>>

EmitPass2 ==
    /\ runA.phase = "Emitting"
    /\ runB.phase = "Emitting"
    /\ ~runA.emitError
    /\ ~runB.emitError
    /\ runA' = FinishEmitPass2Run(runA)
    /\ runB' = FinishEmitPass2Run(runB)
    /\ UNCHANGED <<epochActs, slotPhase>>

DoneStutter ==
    /\ runA.phase = "Emitted"
    /\ runB.phase = "Emitted"
    /\ UNCHANGED vars

Next ==
    \/ EpochSlot1
    \/ EpochSlot2
    \/ BarrierStitch
    \/ EvictCutPoolA
    \/ EvictCutPoolB
    \/ AdvanceEpoch
    \/ FinalizeTerminal
    \/ EmitPass1
    \/ EmitPass2
    \/ DoneStutter

Spec == Init /\ [][Next]_vars

-----------------------------------------------------------------------------
(* Safety invariants *)

LocalRefValid(run, w, localIdx, step, ref) ==
    IF ref.kind = "Local" THEN
        /\ ref.idx \in 1..(localIdx - 1)
        /\ LET target == run.localFrag[w][ref.idx]
           IN /\ (step.kind = "GlobalLemma" =>
                    target.kind = "GlobalLemma" /\ target.nodeId = 0)
              /\ (step.nodeId > 0 =>
                    target.nodeId = 0 \/ target.nodeId = step.nodeId)
    ELSE
        /\ ref.id \in 1..run.committedLen
        /\ LET g == run.proofDag[ref.id]
           IN IF step.kind = "GlobalLemma" THEN
                  g.kind \in {"Axiom", "GlobalLemma"} /\ g.epoch < run.epoch
              ELSE
                  \/ g.kind = "Axiom"
                  \/ (g.kind = "GlobalLemma" /\ g.epoch < run.epoch)
                  \/ (g.kind = "BranchAsm" /\ IsAncestor(g.nodeId, step.nodeId))
                  \/ (g.kind = "CutoffAsm" /\ step.nodeId > 0)

RunAcyclicAndAncestorOwned(run) ==
    /\ \A w \in Workers :
        \A i \in 1..Len(run.localFrag[w]) :
            LET st == run.localFrag[w][i]
            IN \A j \in 1..Len(st.deps) : LocalRefValid(run, w, i, st, st.deps[j])
    /\ \A id \in 1..Len(run.proofDag) :
        LET st == run.proofDag[id]
        IN /\ \A j \in 1..Len(st.deps) : st.deps[j] \in 1..(id - 1)
           /\ (st.kind = "GlobalLemma" =>
                /\ st.assumptions = {}
                /\ \A j \in 1..Len(st.deps) :
                    /\ run.proofDag[st.deps[j]].kind \in {"Axiom", "GlobalLemma"}
                    /\ run.proofDag[st.deps[j]].assumptions = {})
           /\ (st.kind \in {"Linear", "Rounded"} =>
                \A j \in 1..Len(st.deps) :
                    LET d == run.proofDag[st.deps[j]]
                    IN \/ d.kind = "Axiom"
                       \/ (d.kind = "GlobalLemma" /\ d.epoch <= st.epoch)
                       \/ (d.kind = "BranchAsm" /\ IsAncestor(d.nodeId, st.nodeId))
                       \/ (d.kind = "CutoffAsm" /\ st.nodeId > 0)
                       \/ (d.epoch = st.epoch /\ d.worker = st.worker
                           /\ (d.nodeId = 0 \/ d.nodeId = st.nodeId)))
           /\ (st.kind = "Unsplit" =>
                /\ Len(st.deps) = 4
                /\ LET d1 == st.deps[1]
                       a1 == st.deps[2]
                       d2 == st.deps[3]
                       a2 == st.deps[4]
                   IN /\ run.proofDag[a1].kind \in {"BranchAsm", "CutoffAsm"}
                      /\ run.proofDag[a2].kind \in {"BranchAsm", "CutoffAboveAsm"}
                      /\ st.assumptions =
                           (run.proofDag[d1].assumptions \ {a1})
                           \cup (run.proofDag[d2].assumptions \ {a2}))

AcyclicAndAncestorOwned ==
    /\ RunAcyclicAndAncestorOwned(runA)
    /\ RunAcyclicAndAncestorOwned(runB)

RunCutPoolEvictionIndependent(run) ==
    /\ \A cid \in run.evictedCuts :
        /\ cid \in 1..Len(run.proofDag)
        /\ cid \notin run.cutPool
        /\ run.proofDag[cid].kind \in {"GlobalLemma", "Linear", "Rounded"}
    /\ \A w \in Workers :
        \A i \in 1..Len(run.localFrag[w]) :
            \A j \in 1..Len(run.localFrag[w][i].deps) :
                LET r == run.localFrag[w][i].deps[j]
                IN (r.kind = "Global") => (r.id \in 1..Len(run.proofDag))
    /\ \A id \in 1..Len(run.proofDag) :
        \A j \in 1..Len(run.proofDag[id].deps) :
            run.proofDag[id].deps[j] \in 1..Len(run.proofDag)
    /\ \A n \in 1..MaxNodes :
        /\ (run.nodeTree[n].asmStep > 0 =>
                run.nodeTree[n].asmStep \in 1..Len(run.proofDag))
        /\ (run.nodeTree[n].claimStep > 0 =>
                run.nodeTree[n].claimStep \in 1..Len(run.proofDag))
    /\ (run.cutoffStep > 0 => run.cutoffStep \in 1..Len(run.proofDag))
    /\ (run.finalRoot > 0 => run.finalRoot \in 1..Len(run.proofDag))

CutPoolEvictionIndependent ==
    /\ RunCutPoolEvictionIndependent(runA)
    /\ RunCutPoolEvictionIndependent(runB)

RunLineRefsStrictlyEarlier(run) ==
    /\ ~run.emitError
    /\ (run.phase = "Emitted") =>
        /\ Len(run.emitted) >= 1
        /\ \A k \in 1..Len(run.emitted) :
            LET e == run.emitted[k]
            IN /\ e.line = NumAxioms + k
               /\ \A j \in 1..Len(e.depLines) :
                   /\ e.depLines[j] >= 1
                   /\ e.depLines[j] < e.line

LineRefsStrictlyEarlier ==
    /\ RunLineRefsStrictlyEarlier(runA)
    /\ RunLineRefsStrictlyEarlier(runB)

RunFinalAssumptionsEmpty(run) ==
    /\ (run.phase \in {"TerminalReady", "Emitting", "Emitted"}) =>
        /\ run.finalRoot \in 1..Len(run.proofDag)
        /\ run.proofDag[run.finalRoot].assumptions = {}
    /\ (run.phase = "Emitted") =>
        /\ Len(run.emitted) >= 1
        /\ run.emitted[Len(run.emitted)].stepId = run.finalRoot
        /\ run.emitted[Len(run.emitted)].assumptions = {}

FinalAssumptionsEmpty ==
    /\ RunFinalAssumptionsEmpty(runA)
    /\ RunFinalAssumptionsEmpty(runB)

RunClosedLeavesExactCertified(run) ==
    /\ \A id \in 1..Len(run.proofDag) :
        run.proofDag[id].certSource \in CertSources
    /\ \A n \in 1..MaxNodes :
        (run.nodeTree[n].state = "Closed") =>
            /\ run.nodeTree[n].claimStep \in 1..Len(run.proofDag)
            /\ LET cs == run.proofDag[run.nodeTree[n].claimStep].certSource
               IN /\ cs \in {"SafeBound", "Farkas", "Unsplit"}
                  /\ (run.nodeTree[n].claimKind = "Absurd" =>
                        cs \in {"Farkas", "Unsplit"})
                  /\ (run.nodeTree[n].claimKind = "Bound" =>
                        cs \in {"SafeBound", "Unsplit"})
    /\ (run.cutoffStep > 0) => run.cutoffGridded

ClosedLeavesExactCertified ==
    /\ RunClosedLeavesExactCertified(runA)
    /\ RunClosedLeavesExactCertified(runB)

CanonicalStitchDeterminism ==
    /\ (runA.phase = "BarrierReady" /\ runB.phase = "BarrierReady") =>
        /\ runA.arrivalOrder = <<1, 2>>
        /\ runB.arrivalOrder = <<2, 1>>
        /\ runA.arrivalOrder /= runB.arrivalOrder
    /\ (runA.phase \in {"PostBarrier", "TerminalReady", "Emitting", "Emitted"}
        /\ runB.phase \in {"PostBarrier", "TerminalReady", "Emitting", "Emitted"}) =>
        /\ runA.lastArrival = <<1, 2>>
        /\ runB.lastArrival = <<2, 1>>
        /\ runA.lastArrival /= runB.lastArrival
        /\ runA.proofDag = runB.proofDag
        /\ runA.nodeTree = runB.nodeTree
        /\ runA.cutoffStep = runB.cutoffStep
        /\ runA.finalRoot = runB.finalRoot
    /\ (runA.phase = "Emitted" /\ runB.phase = "Emitted") =>
        runA.emitted = runB.emitted

=============================================================================
