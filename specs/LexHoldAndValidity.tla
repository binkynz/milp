------------------------ MODULE LexHoldAndValidity ------------------------
(*
 * Formal model of lexicographic objective holding, Validity lattice joins,
 * Structure filtering across level transitions, and BasisSnapshot /
 * CrossoverSnapshot handoff.
 *
 * Models:
 * - Validity lattice across Levels == 0..2 and search-tree Nodes == 1..3
 *   (node 1 is root; nodes 2 and 3 are incomparable sibling children of 1):
 *   Reach in {AllLevels, After(k), Level(k)} x Region in {Global, Local(node)}.
 * - Exact, Relative, and Drop hold modes across Sum and Max component
 *   combinations (including Taking vs Idle participation).
 * - Structure and cut-pool filtering across lexicographic level switches,
 *   search-node switches, and dropped holds.
 * - BasisSnapshot validity-checked warm-start handoff (fail-closed rejection
 *   when cuts are stale or foreign) vs unconditional CrossoverSnapshot handoff.
 *
 * Key properties:
 * - NoStaleCutLeakage: Level(k) is never active at j /= k; After(k) is never
 *   active at j <= k or when any hold at <= k is dropped; Local(n) is never
 *   active outside node subtree n; active BasisSnapshot respects the same.
 * - HoldSoundness: Exact holds at level k + 1 come only from settled optimal
 *   values of level k, never from dropped or unsettled levels, and respect Max
 *   combination across participating components.
 * - ValidityLatticeMonotone: joining any two validities either yields the
 *   exact lattice meet or fails closed, never widening to AllLevels or Global.
 *)

EXTENDS Integers, Naturals, Sequences, FiniteSets, TLC

CONSTANTS
    MaxLevel,       \* Maximum lexicographic level index (e.g. 2, giving 0..2)
    NumComponents,  \* Number of independent components (e.g. 2)
    MaxVal          \* Maximum discrete objective value (e.g. 1)

VARIABLES
    currentLevel,       \* 0..MaxLevel
    currentNode,        \* 1..3 (1 = root, 2 & 3 = incomparable children of 1)
    levelCombine,       \* [Levels -> {"Sum", "Max"}]
    levelParticipation, \* [Levels -> [Components -> {"Taking", "Idle"}]]
    levelStatus,        \* [Levels -> {"Open", "Feasible", "Optimal"}]
    compVal,            \* [Levels -> [Components -> 0..UnsetVal]]
    installedHold,      \* [Levels -> HoldRecord]
    globalCuts,         \* SUBSET CuratedValidities
    activeCuts,         \* SUBSET CuratedValidities
    globalStructure,    \* SUBSET StructureCatalog
    activeStructure,    \* SUBSET StructureCatalog
    savedBasis,         \* NoneBasis or BasisRecord
    activeBasis,        \* NoneBasis or BasisRecord
    savedCrossover,     \* BOOLEAN (whether CrossoverSnapshot has been captured)
    activeCrossover,    \* BOOLEAN (whether CrossoverSnapshot has been handed off)
    lastJoinOk          \* BOOLEAN checking runtime join monotonicity

vars == <<
    currentLevel, currentNode, levelCombine, levelParticipation,
    levelStatus, compVal, installedHold, globalCuts, activeCuts,
    globalStructure, activeStructure, savedBasis, activeBasis,
    savedCrossover, activeCrossover, lastJoinOk
>>

Levels == 0..MaxLevel
Components == 1..NumComponents
Nodes == 1..3
UnsetVal == MaxVal + 1
HoldLimitMax == MaxVal + 1

Max(a, b) == IF a >= b THEN a ELSE b

(* Tree ancestry: node 1 is root ancestor of 1..3; 2 and 3 are incomparable siblings. *)
IsAncestor(a, b) == (a = 1) \/ (a = b)

-----------------------------------------------------------------------------
(* Validity lattice constructors and operations *)

VAll == [kind |-> "AllLevels"]
VAfter(k) == [kind |-> "After", level |-> k]
VLevel(k) == [kind |-> "Level", level |-> k]

RGlobal == [kind |-> "Global"]
RLocal(n) == [kind |-> "Local", node |-> n]

MkValidity(r, g) == [reach |-> r, region |-> g]

ReachSet ==
    {VAll}
    \cup {VAfter(k) : k \in Levels}
    \cup {VLevel(k) : k \in Levels}

RegionSet ==
    {RGlobal} \cup {RLocal(n) : n \in Nodes}

ValidityUniverse ==
    {MkValidity(r, g) : r \in ReachSet, g \in RegionSet}

CutCatalog == {
    MkValidity(VLevel(0), RGlobal),
    MkValidity(VLevel(1), RGlobal),
    MkValidity(VAfter(0), RGlobal),
    MkValidity(VAfter(1), RGlobal),
    MkValidity(VAll, RLocal(2)),
    MkValidity(VAfter(0), RLocal(3))
}

StructureCatalog == {
    MkValidity(VAll, RGlobal),
    MkValidity(VLevel(0), RGlobal),
    MkValidity(VAfter(0), RGlobal),
    MkValidity(VAll, RLocal(2))
}

CuratedValidities == CutCatalog \cup {
    MkValidity(VAll, RGlobal),
    MkValidity(VLevel(1), RLocal(2)),
    MkValidity(VAfter(1), RLocal(3))
}

StaticReachHoldsAt(r, j) ==
    CASE r.kind = "AllLevels" -> TRUE
      [] r.kind = "Level"     -> (j = r.level)
      [] r.kind = "After"     -> (j > r.level)

ActiveReachHoldsAt(r, j, holds) ==
    CASE r.kind = "AllLevels" -> TRUE
      [] r.kind = "Level"     -> (j = r.level)
      [] r.kind = "After"     ->
            /\ j > r.level
            /\ \A h \in 0..r.level :
                /\ holds[h].kind \in {"Exact", "Relative"}
                /\ holds[h].kind /= "Drop"

RegionHoldsAt(g, n) ==
    CASE g.kind = "Global" -> TRUE
      [] g.kind = "Local"  -> IsAncestor(g.node, n)

IsValidAt(v, j, n, holds) ==
    /\ ActiveReachHoldsAt(v.reach, j, holds)
    /\ RegionHoldsAt(v.region, n)

JoinReach(r1, r2) ==
    IF r1.kind = "AllLevels" THEN [ok |-> TRUE, reach |-> r2]
    ELSE IF r2.kind = "AllLevels" THEN [ok |-> TRUE, reach |-> r1]
    ELSE IF r1.kind = "Level" /\ r2.kind = "Level" THEN
        IF r1.level = r2.level
        THEN [ok |-> TRUE, reach |-> r1]
        ELSE [ok |-> FALSE, reach |-> VAll]
    ELSE IF r1.kind = "After" /\ r2.kind = "After" THEN
        [ok |-> TRUE, reach |-> VAfter(Max(r1.level, r2.level))]
    ELSE IF r1.kind = "After" /\ r2.kind = "Level" THEN
        IF r2.level > r1.level
        THEN [ok |-> TRUE, reach |-> r2]
        ELSE [ok |-> FALSE, reach |-> VAll]
    ELSE (* r1.kind = "Level" /\ r2.kind = "After" *)
        IF r1.level > r2.level
        THEN [ok |-> TRUE, reach |-> r1]
        ELSE [ok |-> FALSE, reach |-> VAll]

JoinRegionStatic(g1, g2) ==
    IF g1.kind = "Global" THEN [ok |-> TRUE, region |-> g2]
    ELSE IF g2.kind = "Global" THEN [ok |-> TRUE, region |-> g1]
    ELSE IF g1.node = g2.node THEN [ok |-> TRUE, region |-> g1]
    ELSE [ok |-> FALSE, region |-> RGlobal]

JoinRegionAlong(g1, g2, node) ==
    IF ~RegionHoldsAt(g1, node) \/ ~RegionHoldsAt(g2, node)
    THEN [ok |-> FALSE, region |-> RGlobal]
    ELSE IF g1.kind = "Global" THEN [ok |-> TRUE, region |-> g2]
    ELSE IF g2.kind = "Global" THEN [ok |-> TRUE, region |-> g1]
    ELSE IF IsAncestor(g1.node, g2.node)
         THEN [ok |-> TRUE, region |-> g2]
         ELSE [ok |-> TRUE, region |-> g1]

JoinStatic(v1, v2) ==
    LET jr == JoinReach(v1.reach, v2.reach)
        jg == JoinRegionStatic(v1.region, v2.region)
    IN [ok       |-> jr.ok /\ jg.ok,
        validity |-> MkValidity(jr.reach, jg.region)]

JoinAlong(v1, v2, node) ==
    LET jr == JoinReach(v1.reach, v2.reach)
        jg == JoinRegionAlong(v1.region, v2.region, node)
    IN [ok       |-> jr.ok /\ jg.ok,
        validity |-> MkValidity(jr.reach, jg.region)]

FilterSet(S, j, n, holds) ==
    {v \in S : IsValidAt(v, j, n, holds)}

RECURSIVE JoinSetAlong(_, _, _)
JoinSetAlong(S, acc, node) ==
    IF S = {} THEN acc
    ELSE LET x == CHOOSE v \in S : TRUE
             j == JoinAlong(acc.validity, x, node)
         IN IF acc.ok /\ j.ok
            THEN JoinSetAlong(S \ {x}, j, node)
            ELSE [ok |-> FALSE, validity |-> MkValidity(VAll, RGlobal)]

-----------------------------------------------------------------------------
(* Component objective combination and hold limits *)

AllTakingValuesPresent(vals, part) ==
    \A c \in Components :
        (part[c] = "Taking") => (vals[c] <= MaxVal)

AllValuesPresent(vals) ==
    \A c \in Components : vals[c] <= MaxVal

HasAnyTaking(part) ==
    \E c \in Components : part[c] = "Taking"

RECURSIVE MaxTakingRec(_, _, _)
MaxTakingRec(c, vals, part) ==
    IF c = 0 THEN 0
    ELSE LET rest == MaxTakingRec(c - 1, vals, part)
         IN IF part[c] = "Taking" /\ vals[c] <= MaxVal
            THEN Max(vals[c], rest)
            ELSE rest

RECURSIVE MaxAllRec(_, _)
MaxAllRec(c, vals) ==
    IF c = 0 THEN 0
    ELSE Max(vals[c], MaxAllRec(c - 1, vals))

CombinedMaxValue(vals, part) ==
    IF HasAnyTaking(part)
    THEN MaxTakingRec(NumComponents, vals, part)
    ELSE MaxAllRec(NumComponents, vals)

ExactLimitsForLevel(comb, vals, part) ==
    IF comb = "Max"
    THEN LET m == CombinedMaxValue(vals, part)
         IN [c \in Components |-> m]
    ELSE [c \in Components |-> vals[c]]

RelativeLimitsForLevel(comb, vals, part) ==
    LET base == ExactLimitsForLevel(comb, vals, part)
    IN [c \in Components |-> base[c] + 1]

-----------------------------------------------------------------------------
(* Types and initial state *)

NoneHold == [
    kind   |-> "None",
    limits |-> [c \in Components |-> 0]
]

HoldRecordType == [
    kind   : {"None", "Exact", "Relative", "Drop"},
    limits : [Components -> 0..HoldLimitMax]
]

NoneBasis == [
    present  |-> FALSE,
    validity |-> MkValidity(VAll, RGlobal)
]

BasisOK(b) ==
    /\ b.present \in BOOLEAN
    /\ b.validity.reach \in ReachSet
    /\ b.validity.region \in RegionSet

TypeOK ==
    /\ currentLevel \in Levels
    /\ currentNode \in Nodes
    /\ levelCombine \in [Levels -> {"Sum", "Max"}]
    /\ levelParticipation \in [Levels -> [Components -> {"Taking", "Idle"}]]
    /\ levelStatus \in [Levels -> {"Open", "Feasible", "Optimal"}]
    /\ compVal \in [Levels -> [Components -> 0..UnsetVal]]
    /\ installedHold \in [Levels -> HoldRecordType]
    /\ globalCuts \subseteq CuratedValidities
    /\ activeCuts \subseteq CuratedValidities
    /\ globalStructure \subseteq StructureCatalog
    /\ activeStructure \subseteq StructureCatalog
    /\ BasisOK(savedBasis)
    /\ BasisOK(activeBasis)
    /\ savedCrossover \in BOOLEAN
    /\ activeCrossover \in BOOLEAN
    /\ lastJoinOk \in BOOLEAN

(*
 * Representative multi-level fixture covering every Sum/Max combination on active
 * hold levels (0..1) and every component participation pattern (all Taking,
 * mixed Taking/Idle, and all Idle).
 *)
Init ==
    /\ currentLevel       = 0
    /\ currentNode        = 1
    /\ levelCombine       \in { [k \in Levels |-> IF k = 0 THEN c0 ELSE c1] :
                                c0, c1 \in {"Sum", "Max"} }
    /\ levelParticipation \in { [k \in Levels |-> p] :
                                p \in [Components -> {"Taking", "Idle"}] }
    /\ levelStatus        = [k \in Levels |-> "Open"]
    /\ compVal            = [k \in Levels |-> [c \in Components |-> UnsetVal]]
    /\ installedHold      = [k \in Levels |-> NoneHold]
    /\ globalCuts         = {}
    /\ activeCuts         = {}
    /\ globalStructure    = {}
    /\ activeStructure    = {}
    /\ savedBasis         = NoneBasis
    /\ activeBasis        = NoneBasis
    /\ savedCrossover     = FALSE
    /\ activeCrossover    = FALSE
    /\ lastJoinOk         = TRUE

-----------------------------------------------------------------------------
(* Solver transitions *)

OptimalValChoices == {
    [c \in Components |-> IF c = 1 THEN 0 ELSE 1],
    [c \in Components |-> IF c = 1 THEN 1 ELSE 0]
}

FeasibleVal == [c \in Components |-> IF c = 1 THEN 0 ELSE 1]

SettleLevelOptimal(k) ==
    /\ k = currentLevel
    /\ levelStatus[k] /= "Optimal"
    /\ \E vals \in OptimalValChoices :
        /\ levelStatus' = [levelStatus EXCEPT ![k] = "Optimal"]
        /\ compVal'     = [compVal EXCEPT ![k] = vals]
    /\ UNCHANGED <<currentLevel, currentNode, levelCombine, levelParticipation,
                   installedHold, globalCuts, activeCuts, globalStructure,
                   activeStructure, savedBasis, activeBasis, savedCrossover,
                   activeCrossover, lastJoinOk>>

FindFeasibleLevel(k) ==
    /\ k = currentLevel
    /\ levelStatus[k] = "Open"
    /\ levelStatus' = [levelStatus EXCEPT ![k] = "Feasible"]
    /\ compVal'     = [compVal EXCEPT ![k] = FeasibleVal]
    /\ UNCHANGED <<currentLevel, currentNode, levelCombine, levelParticipation,
                   installedHold, globalCuts, activeCuts, globalStructure,
                   activeStructure, savedBasis, activeBasis, savedCrossover,
                   activeCrossover, lastJoinOk>>

(*
 * Transition from level k to k + 1, installing an Exact, Relative, or Drop
 * hold according to soundness rules, and filtering Structure, cuts, and
 * activeBasis to the new level.
 *)
AdvanceLevel(mode) ==
    /\ currentLevel < MaxLevel
    /\ LET k == currentLevel
           nextLvl == k + 1
           st == levelStatus[k]
           comb == levelCombine[k]
           vals == compVal[k]
           part == levelParticipation[k]
           canExact ==
                /\ st = "Optimal"
                /\ IF comb = "Max"
                   THEN (IF HasAnyTaking(part)
                         THEN AllTakingValuesPresent(vals, part)
                         ELSE AllValuesPresent(vals))
                   ELSE AllValuesPresent(vals)
           canRelative ==
                /\ st \in {"Optimal", "Feasible"}
                /\ AllValuesPresent(vals)
           holdRec ==
                IF mode = "Exact"
                THEN [kind |-> "Exact",
                      limits |-> ExactLimitsForLevel(comb, vals, part)]
                ELSE IF mode = "Relative"
                THEN [kind |-> "Relative",
                      limits |-> RelativeLimitsForLevel(comb, vals, part)]
                ELSE [kind |-> "Drop",
                      limits |-> [c \in Components |-> 0]]
           newHolds == [installedHold EXCEPT ![k] = holdRec]
       IN /\ (mode = "Exact" => canExact)
          /\ (mode = "Relative" => canRelative)
          /\ installedHold'   = newHolds
          /\ currentLevel'    = nextLvl
          /\ currentNode'     = 1
          /\ activeCuts'      = FilterSet(globalCuts, nextLvl, 1, newHolds)
          /\ activeStructure' = FilterSet(globalStructure, nextLvl, 1, newHolds)
          /\ activeBasis'     =
                IF activeBasis.present /\
                   IsValidAt(activeBasis.validity, nextLvl, 1, newHolds)
                THEN activeBasis
                ELSE NoneBasis
    /\ UNCHANGED <<levelCombine, levelParticipation, levelStatus, compVal,
                   globalCuts, globalStructure, savedBasis, savedCrossover,
                   activeCrossover, lastJoinOk>>

(*
 * Drop a previously installed hold at level h < currentLevel, cascading Drop
 * to all downstream holds h < k < currentLevel and invalidating all
 * After(r) (r >= h) cuts, Structure entries, and BasisSnapshots.
 *)
DropHold(h) ==
    /\ h < currentLevel
    /\ installedHold[h].kind \in {"Exact", "Relative"}
    /\ LET newHolds == [k \in Levels |->
                            IF k >= h /\ k < currentLevel /\ installedHold[k].kind /= "None"
                            THEN [kind |-> "Drop", limits |-> [c \in Components |-> 0]]
                            ELSE installedHold[k]]
       IN /\ installedHold'   = newHolds
          /\ activeCuts'      = FilterSet(globalCuts, currentLevel, currentNode, newHolds)
          /\ activeStructure' = FilterSet(globalStructure, currentLevel, currentNode, newHolds)
          /\ activeBasis'     =
                IF activeBasis.present /\
                   IsValidAt(activeBasis.validity, currentLevel, currentNode, newHolds)
                THEN activeBasis
                ELSE NoneBasis
    /\ UNCHANGED <<currentLevel, currentNode, levelCombine, levelParticipation,
                   levelStatus, compVal, globalCuts, globalStructure,
                   savedBasis, savedCrossover, activeCrossover, lastJoinOk>>

(* Switch search-tree node, filtering active cuts, Structure, and BasisSnapshot. *)
SwitchNode(n) ==
    /\ n \in Nodes
    /\ n /= currentNode
    /\ currentNode'     = n
    /\ activeCuts'      = FilterSet(globalCuts, currentLevel, n, installedHold)
    /\ activeStructure' = FilterSet(globalStructure, currentLevel, n, installedHold)
    /\ activeBasis'     =
            IF activeBasis.present /\
               IsValidAt(activeBasis.validity, currentLevel, n, installedHold)
            THEN activeBasis
            ELSE NoneBasis
    /\ UNCHANGED <<currentLevel, levelCombine, levelParticipation, levelStatus,
                   compVal, installedHold, globalCuts, globalStructure,
                   savedBasis, savedCrossover, activeCrossover, lastJoinOk>>

(* Add a valid cut or Structure entry whose Validity holds at the current context. *)
AddValidCut ==
    /\ Cardinality(globalCuts) < 2
    /\ \E v \in CutCatalog :
        /\ v \notin globalCuts
        /\ IsValidAt(v, currentLevel, currentNode, installedHold)
        /\ globalCuts' = globalCuts \cup {v}
        /\ activeCuts' = activeCuts \cup {v}
    /\ UNCHANGED <<currentLevel, currentNode, levelCombine, levelParticipation,
                   levelStatus, compVal, installedHold, globalStructure,
                   activeStructure, savedBasis, activeBasis, savedCrossover,
                   activeCrossover, lastJoinOk>>

AddValidStructure ==
    /\ Cardinality(globalStructure) < 1
    /\ \E v \in StructureCatalog :
        /\ v \notin globalStructure
        /\ IsValidAt(v, currentLevel, currentNode, installedHold)
        /\ globalStructure' = globalStructure \cup {v}
        /\ activeStructure' = activeStructure \cup {v}
    /\ UNCHANGED <<currentLevel, currentNode, levelCombine, levelParticipation,
                   levelStatus, compVal, installedHold, globalCuts, activeCuts,
                   savedBasis, activeBasis, savedCrossover, activeCrossover,
                   lastJoinOk>>

(* Derive a joined cut from two active validities using JoinAlong (fail-closed). *)
DeriveJoinedCut ==
    /\ Cardinality(globalCuts) < 2
    /\ \E v1, v2 \in activeCuts :
        LET joined == JoinAlong(v1, v2, currentNode)
        IN IF joined.ok /\ joined.validity \in CuratedValidities /\
              joined.validity \notin globalCuts
           THEN /\ globalCuts' = globalCuts \cup {joined.validity}
                /\ activeCuts' = activeCuts \cup {joined.validity}
                /\ lastJoinOk' = (
                    /\ IsValidAt(joined.validity, currentLevel, currentNode, installedHold)
                    /\ (joined.validity.reach = VAll =>
                            v1.reach = VAll /\ v2.reach = VAll)
                    /\ (joined.validity.region = RGlobal =>
                            v1.region = RGlobal /\ v2.region = RGlobal))
           ELSE /\ lastJoinOk' = TRUE
                /\ UNCHANGED <<globalCuts, activeCuts>>
    /\ UNCHANGED <<currentLevel, currentNode, levelCombine, levelParticipation,
                   levelStatus, compVal, installedHold, globalStructure,
                   activeStructure, savedBasis, activeBasis, savedCrossover,
                   activeCrossover>>

(* Capture and hand off BasisSnapshot and CrossoverSnapshot. *)
SaveBasisSnapshot ==
    /\ LET baseReach ==
                IF currentLevel = 0 THEN VAll
                ELSE IF \A h \in 0..(currentLevel - 1) :
                        installedHold[h].kind \in {"Exact", "Relative"}
                     THEN VAfter(currentLevel - 1)
                     ELSE VLevel(currentLevel)
           joined == JoinSetAlong(
                        activeCuts,
                        [ok |-> TRUE, validity |-> MkValidity(baseReach, RGlobal)],
                        currentNode)
           snap == [
                present  |-> TRUE,
                validity |-> joined.validity
           ]
       IN /\ joined.ok
          /\ savedBasis /= snap
          /\ savedBasis' = snap
    /\ UNCHANGED <<currentLevel, currentNode, levelCombine, levelParticipation,
                   levelStatus, compVal, installedHold, globalCuts, activeCuts,
                   globalStructure, activeStructure, activeBasis, savedCrossover,
                   activeCrossover, lastJoinOk>>

HandoffBasisSnapshot ==
    /\ savedBasis.present
    /\ LET target ==
            IF IsValidAt(savedBasis.validity, currentLevel, currentNode, installedHold)
            THEN savedBasis
            ELSE NoneBasis
       IN /\ activeBasis /= target
          /\ activeBasis' = target
    /\ UNCHANGED <<currentLevel, currentNode, levelCombine, levelParticipation,
                   levelStatus, compVal, installedHold, globalCuts, activeCuts,
                   globalStructure, activeStructure, savedBasis, savedCrossover,
                   activeCrossover, lastJoinOk>>

SaveCrossoverSnapshot ==
    /\ ~savedCrossover
    /\ savedCrossover' = TRUE
    /\ UNCHANGED <<currentLevel, currentNode, levelCombine, levelParticipation,
                   levelStatus, compVal, installedHold, globalCuts, activeCuts,
                   globalStructure, activeStructure, savedBasis, activeBasis,
                   activeCrossover, lastJoinOk>>

HandoffCrossoverSnapshot ==
    /\ savedCrossover
    /\ ~activeCrossover
    /\ activeCrossover' = TRUE
    /\ UNCHANGED <<currentLevel, currentNode, levelCombine, levelParticipation,
                   levelStatus, compVal, installedHold, globalCuts, activeCuts,
                   globalStructure, activeStructure, savedBasis, activeBasis,
                   savedCrossover, lastJoinOk>>

Next ==
    \/ (\E k \in Levels : SettleLevelOptimal(k) \/ FindFeasibleLevel(k))
    \/ (\E mode \in {"Exact", "Relative", "Drop"} : AdvanceLevel(mode))
    \/ (\E h \in Levels : DropHold(h))
    \/ (\E n \in Nodes : SwitchNode(n))
    \/ AddValidCut
    \/ AddValidStructure
    \/ DeriveJoinedCut
    \/ SaveBasisSnapshot
    \/ HandoffBasisSnapshot
    \/ SaveCrossoverSnapshot
    \/ HandoffCrossoverSnapshot

Spec == Init /\ [][Next]_vars

-----------------------------------------------------------------------------
(* Safety invariants *)

(*
 * NoStaleCutLeakage:
 * - Level(k) never active at j /= k.
 * - After(k) never active at j <= k or when any hold at <= k is dropped.
 * - Local(n) never active outside node subtree n.
 * - Active BasisSnapshot respects the same validity boundary.
 *)
CheckNoLeak(v) ==
    /\ (v.reach.kind = "Level" => v.reach.level = currentLevel)
    /\ (v.reach.kind = "After" =>
            /\ currentLevel > v.reach.level
            /\ \A h \in 0..v.reach.level :
                /\ installedHold[h].kind /= "Drop"
                /\ installedHold[h].kind /= "None")
    /\ (v.region.kind = "Local" => IsAncestor(v.region.node, currentNode))

NoStaleCutLeakage ==
    /\ \A v \in activeCuts : CheckNoLeak(v)
    /\ \A v \in activeStructure : CheckNoLeak(v)
    /\ activeBasis.present => CheckNoLeak(activeBasis.validity)

(*
 * HoldSoundness:
 * - Exact holds come ONLY from settled optimal values of level k, never from
 *   dropped or unsettled levels.
 * - Under Max combination, every component holds the combined max over
 *   participating ("Taking") components.
 * - Relative holds require at least a feasible level and never tighten below
 *   the exact bound.
 *)
HoldSoundness ==
    \A h \in Levels :
        LET hr == installedHold[h]
            comb == levelCombine[h]
            vals == compVal[h]
            part == levelParticipation[h]
        IN /\ (hr.kind = "Exact" =>
                /\ levelStatus[h] = "Optimal"
                /\ hr.limits = ExactLimitsForLevel(comb, vals, part))
           /\ (hr.kind = "Relative" =>
                /\ levelStatus[h] \in {"Optimal", "Feasible"}
                /\ AllValuesPresent(vals)
                /\ LET exact == ExactLimitsForLevel(comb, vals, part)
                   IN \A c \in Components : hr.limits[c] >= exact[c])
           /\ (hr.kind \in {"Exact", "Relative"} => h < currentLevel)

(*
 * ValidityLatticeMonotone:
 * - Over the entire ValidityUniverse, joining any two validities either fails
 *   closed or produces the exact lattice meet over Levels x Nodes, and never
 *   widens to AllLevels or Global.
 * - Same holds for lineage-aware JoinAlong at every node and runtime joins.
 *)
ASSUME
    /\ \A v1, v2 \in ValidityUniverse :
        LET js == JoinStatic(v1, v2)
        IN js.ok =>
            /\ \A j \in Levels, n \in Nodes :
                (StaticReachHoldsAt(js.validity.reach, j) /\ RegionHoldsAt(js.validity.region, n))
                <=>
                ( /\ StaticReachHoldsAt(v1.reach, j) /\ RegionHoldsAt(v1.region, n)
                  /\ StaticReachHoldsAt(v2.reach, j) /\ RegionHoldsAt(v2.region, n))
            /\ (js.validity.reach = VAll =>
                    (v1.reach = VAll /\ v2.reach = VAll))
            /\ (js.validity.region = RGlobal =>
                    (v1.region = RGlobal /\ v2.region = RGlobal))
    /\ \A v1, v2 \in CuratedValidities, n \in Nodes :
        LET ja == JoinAlong(v1, v2, n)
        IN ja.ok =>
            /\ \A j \in Levels :
                (StaticReachHoldsAt(ja.validity.reach, j) /\ RegionHoldsAt(ja.validity.region, n))
                <=>
                ( /\ StaticReachHoldsAt(v1.reach, j) /\ RegionHoldsAt(v1.region, n)
                  /\ StaticReachHoldsAt(v2.reach, j) /\ RegionHoldsAt(v2.region, n))
            /\ (ja.validity.reach = VAll =>
                    (v1.reach = VAll /\ v2.reach = VAll))
            /\ (ja.validity.region = RGlobal =>
                    (v1.region = RGlobal /\ v2.region = RGlobal))

ValidityLatticeMonotone ==
    /\ lastJoinOk
    /\ \A v1, v2 \in activeCuts :
        LET ja == JoinAlong(v1, v2, currentNode)
        IN ja.ok =>
            /\ \A j \in Levels :
                (StaticReachHoldsAt(ja.validity.reach, j) /\ RegionHoldsAt(ja.validity.region, currentNode))
                <=>
                ( /\ StaticReachHoldsAt(v1.reach, j) /\ RegionHoldsAt(v1.region, currentNode)
                  /\ StaticReachHoldsAt(v2.reach, j) /\ RegionHoldsAt(v2.region, currentNode))
            /\ (ja.validity.reach = VAll =>
                    (v1.reach = VAll /\ v2.reach = VAll))
            /\ (ja.validity.region = RGlobal =>
                    (v1.region = RGlobal /\ v2.region = RGlobal))

(*
 * CrossoverSnapshotInvariant:
 * - CrossoverSnapshot handoff only occurs after a snapshot has been saved, and
 *   remains decoupled from cut/hold/node validity checks.
 *)
CrossoverSnapshotInvariant ==
    activeCrossover => savedCrossover

=============================================================================
