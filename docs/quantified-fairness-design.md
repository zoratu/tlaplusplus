# Quantified / parameterized fairness — design [DESIGN-APPROVED (Codex, 4th pass)]

> **Codex design-review (2026-12-02): design-needs-changes.** The core semantics
> (`taken`/`enabled` via direct eval) and the closure architecture are sound, but
> the review found real soundness holes. REQUIRED CORRECTIONS, folded into a
> revised two-phase plan at the end of this doc:
> 1. Represent each constraint by a resolved **semantic action plan** (compiled
>    action AST + bound environment incl. `TlaValue` args/model-values + compiled
>    subscript), NOT rendered text + a `parameterized: bool`.
> 2. Build an **independent `Enabled_c` state set** — `ENABLED <<A(c)>>_v`'s witness
>    successor need not be a recorded graph edge, so it CANNOT be derived from the
>    `Taken_c` edge set.
> 3. Make the `taken`/`enabled` oracles **fallible** (`Result<bool, Inconclusive>`),
>    never eval-error-as-`false` (that flips verdicts).
> 4. Route by **semantic representability, not "came from expansion"**: directly
>    authored `WF_v(Step(a))`, `WF_v(A \/ B)`, `WF_v(\E n : Step(n))` (ONE
>    disjunctive-action constraint, *not* a per-instance conjunction), aliased/
>    `LET`-bound, and overlapping-`Next`-disjunct actions ALL need direct eval.
>    "Non-parameterized" does not establish the label-index invariant.
> 5. AST/env binding with lexical scope, dependent-domain support, binder
>    shadowing, and supported-conjunction validation.
> 6. Clear `fairness_extraction_incomplete` only after extraction + action/subscript
>    resolution + oracle prep + property support ALL succeed.
> 7. Replace the `Option<Self::State>`/`Cell<bool>` verdict with a **typed
>    per-property result** `Holds | Violated(cex) | Inconclusive(reason)`, aggregated
>    without losing mixed outcomes.
> 8. The 1-state guardrail: NOT "one state while `ENABLED Next`" (false for
>    `Next == UNCHANGED vars`) — detect a successfully-evaluated **state-changing
>    `<<Next>>_vars` successor with no normalized graph edge** (under-exploration).
> 9. Specify graph **normalization + exact state matching** (fingerprint only as a
>    lookup accelerator; collisions/VIEW/symmetry canonicalization); gate `VIEW` /
>    symmetry / state-action constraints as **inconclusive** unless proven
>    liveness-preserving.
> 10. Add a finite-expansion / evaluation **resource budget** (domain-size +
>     work limits) → `Inconclusive(resource_limit)`, never OOM or dropped instances.

Status: design (pre-implementation; corrections above pending a re-review).
Follows the tableau liveness rewrite
(`docs/liveness-tableau-design.md`). Unblocks Fermion's real liveness specs
(per-node `\A n \in Nodes : WF_v(Step(n))`), currently left UNCHECKED-with-warning
because the old SCC checker — and the shipped tableau's label-indexed primitives —
collapse `Step(a)` and `Step(b)` to the head label `Step`.

---
> **SUPERSEDED (sections below up to "Rollout") by Revision 2 at the end of this
> doc.** The first draft (boolean closures, textual substitution,
> `parameterized: bool`, fingerprint-only equality) is kept only for motivation /
> history. Codex's second design review (2026-12-02, design-needs-changes) found
> the doc carried two incompatible plans; Revision 2 is the single authoritative
> spec. Read "Why the label index can't do it" and "Direct per-instance action
> semantics" for intuition, then skip to **Revision 2**.
---

## Why the label index can't do it

The transition labeller (`evaluate_next_states_labeled_with_instances` →
`extract_action_name`) reduces every disjunct to its HEAD identifier:
`\E n \in S : Step(n)` → `"Step"`. So the `ActionShardIndex` groups all `Step(*)`
edges under one key `"Step"` — it is structurally incapable of telling `Step(a)`
from `Step(b)`. Expanding the quantifier into per-instance constraints does not
help while `taken`/`enabled` consult that index: both instances match every
`Step` edge, which is exactly the collapse (a cycle that takes only `Step(a)` is
wrongly judged to satisfy `WF_v(Step(b))`). This is Codex's "action-index
semantic invariant": the label index does not faithfully represent `Step(n)`, so
`taken`/`ENABLED <<Step(n)>>_v` must be evaluated DIRECTLY against the model.

## Direct per-instance action semantics

tlaplusplus already evaluates an action body on a state:
`evaluate_next_states_with_instances(action_body, defs, instances, state) ->
Vec<successor_state>`. For a parameterized fairness action `A(n)` with `n` bound
to a concrete value `c` (substitute `c` into `A`'s body, or bind it in context):

- **taken `<<A(c)>>_v` on edge `(f, t)`**: `t`'s state is among
  `evaluate_next_states(A_with_n=c, state_f)` AND the subscript `v` differs
  between `state_f` and `state_t`. (Match by fingerprint: `fingerprint(succ) == t`.)
- **enabled `<<A(c)>>_v` at `s`**: `evaluate_next_states(A_with_n=c, state_s)` has
  a member whose state changes `v`. (= `ENABLED <<A(c)>>_v`.)

Both are the TLA+ meaning, independent of how the edge was originally labelled.
Cost: O(instances × graph edges) action evaluations for the parameterized
constraints — bounded, and only paid when a spec actually uses quantified fairness.

## Architecture — tableau takes closures, model owns action semantics

Refactor `find_fair_accepting_subsets` so it no longer knows about the label
index at all. It takes two closures the model builds:

- `taken: &dyn Fn(&FairnessConstraint, u64, u64) -> bool`  — is `(f,t)` a taken
  `<<A>>_v` step for this constraint?
- `enabled: &dyn Fn(&FairnessConstraint, u64) -> bool`     — is `<<A>>_v` enabled
  at `s`?

The tableau's SCC / SF-pruning logic is otherwise unchanged (already reviewed).
The model builds the closures by constraint kind:

- **Non-parameterized** (`WF_v(A)`, `WF_vars(Next)`): the current label-index +
  `v_changed` path (fast; no behaviour change — regression-guarded by the
  existing corpus). Wrapper-`Next` keeps its adjacency-based meaning.
- **Parameterized** (`WF_v(A(c))` from expansion): direct action evaluation as
  above. Memoised: build a per-instance edge set `{(f,t) : A(c) taken}` once per
  instance (one `evaluate_next_states` per state), then `taken`/`enabled` are set
  lookups — same shape as a shard bucket, just computed by eval not by label.

This localises ALL action semantics in the model and keeps the tableau a pure
graph algorithm — the cleanest separation and lowest risk to the reviewed code.

## Expansion (in `extract_spec_fairness`)

Detect a Spec conjunct `\A n \in S : <body>` where `<body>` carries `WF_`/`SF_`.
Resolve `S` to its finite elements (inline `{a,b,..}` or a cfg CONSTANT bound to a
model-value/scalar set — the `resolve_finite_set_elements` machinery). For each
element `c`, substitute `n := c` in `<body>` (whole-identifier substitution) and
extract the resulting per-instance `WF_v(A(c))` / `SF_v(A(c))`. The constraint's
action string is the instantiated text `A(c)`, tagged so the model routes it to
the direct-eval closure (e.g. a new `FairnessConstraint` field
`parameterized: bool`, or a side table of instantiated-action → (action_name,
bound args); a boolean flag is the smallest change).

- Multi-variable binders (`\A m \in S, n \in T : ..`) and nested quantifiers:
  expand the outer, recurse; if any domain is NOT finitely resolvable → leave
  that conjunct unexpanded and set `fairness_extraction_incomplete` (→ inconclusive).
- When EVERY fairness conjunct is fully expanded, `fairness_extraction_incomplete`
  stays false, so the graph-liveness checks run with the complete per-instance
  constraint set. (This is what flips Fermion's specs from "unchecked" to "checked".)

## Inconclusive signal (gate-safety, bundled)

Independently of expansion, the graph-liveness checks still `return None` (leave a
property unchecked) when they cannot be sound: `fairness_extraction_incomplete`,
`spec_has_non_fairness_liveness`, or an unresolvable subscript. Today that is
indistinguishable from "verified, no violation". Surface it:

- The model tracks whether any liveness property was left unchecked for a
  soundness reason (a `Cell<bool>`/returned flag out of the graph-liveness path,
  or a `liveness_inconclusive()` query the CLI calls).
- `run-tla` prints a machine-readable `liveness=inconclusive` line (additive — no
  contract change for existing consumers) listing the reason, instead of only
  `violation=false`.
- A new opt-in flag (`--fail-on-inconclusive`) makes an inconclusive liveness
  result exit non-zero, so a gate can fail-closed. Default off (preserves current
  exit behaviour for other consumers). Fermion's gate.sh sets the flag.

This closes the "silent pass looks like a proof" hole whether or not a given
spec's fairness is fully expanded — and covers the `Frozen(Promote(n))` 1-state
class too (a run that explored 1 state while `Next` is enabled is inconclusive).

## Test matrix (TLC-cross-checked)

- `quant_wf_violates`: `\A n \in {a,b} : WF_v(Step(n))` where a FAIR behaviour
  starves one instance (takes only `Step(a)` forever) → a property that needs all
  nodes to progress is VIOLATED. The head-label collapse would MISS this (it sees
  `Step` taken). TLC violates.
- `quant_wf_holds`: same shape where every instance is taken → HOLDS. Guards
  against a false positive from over-strict per-instance checking.
- `ReproQuantWF` (Fermion): `\A n \in N : WF_x(Set(n))`, `<>[](\A n : x[n]=1)`
  HOLDS — now CHECKED (was unchecked). TLC holds.
- `quant_sf_subcycle`: quantified STRONG fairness exercising the per-instance
  SF-pruning path.
- Inconclusive: a spec with genuinely unresolvable fairness (infinite domain)
  must report `liveness=inconclusive` and (with the flag) exit non-zero — NOT
  `violation=false`.
- Re-run all existing liveness specs + discriminators (no regression; the
  non-parameterized path is unchanged).

## Rollout — revised two-phase plan (post-review)

The review showed the typed-result + inconclusive machinery (corrections #3, #7,
#8) is a *foundation* the quantified-fairness feature builds on (clearing the
incomplete flag flips a property from `Inconclusive` to `Holds`/`Violated`), and
it independently delivers the peer's gate-safety ask. So split:

**Phase 1 — typed liveness result + inconclusive signal (smaller, foundational).**
- Introduce a per-property `LivenessOutcome = Holds | Violated(cex) |
  Inconclusive(reason)` threaded out of the graph-liveness path, replacing the
  `Option<State>` + `Cell`-style tracking (correction #7). Reasons:
  `fairness_incomplete`, `non_fairness_assumption`, `unresolvable_subscript`,
  `unsupported_shape`, `view_or_symmetry`, `under_exploration`, `resource_limit`.
- `run-tla`: additive `liveness=inconclusive` line(s) with a stable property id +
  reason code; `--fail-on-inconclusive` makes it exit non-zero (default off, no
  contract change). Gate-safe.
- The 1-state/under-exploration detector per correction #8 (state-changing
  `<<Next>>_vars` successor with no graph edge), reported as
  `Inconclusive(under_exploration)`.
- Gate `VIEW`/symmetry/constraints as `Inconclusive(view_or_symmetry)` for
  liveness unless proven preserving (correction #9).
This closes the "silent pass looks like a proof" hole NOW, for every deferred
case, independent of quantified fairness.

**Phase 2 — quantified/parameterized fairness (on the Phase-1 foundation).**
- Semantic action plan per constraint (correction #1): `Indexed(label-key) |
  WholeNext | Direct { action_ast, bound_env, subscript_ast }`, selected by
  semantic representability (correction #4), with the fallible oracle
  (correction #3) and independent `Enabled_c` (correction #2).
- Finite-domain expansion with AST/env binding (corrections #5) + resource budget
  (correction #10); clear the incomplete flag only when fully prepared
  (correction #6). Normalized exact state matching (correction #9).
- The tableau closures become `Result<bool, Inconclusive>`; `find_fair_accepting_
  subsets`'s SF-pruning core stays, lifted to propagate the inconclusive channel.

Each phase: implement → Codex impl-review → diff_tlc CI. Phase 1 is its own PR
(stacked on #213); Phase 2 stacks on Phase 1. Re-review THIS corrected design
before Phase 2 implementation.

---

# Revision 2 (authoritative spec — post second design review)

This is the single plan to implement. It supersedes everything above except the
two intuition sections. It addresses the five blocking corrections: Indexed
routing rule, lexical expansion grammar+algorithm, transactional preparation +
oracle-error propagation, exact normalization/matching, evaluator-enforced budget.

## 0. Transactional preparation, not a mutable flag

Phase-2 output is a `LivenessPrep` VALUE, not a mutated `fairness_extraction_incomplete`:

```
enum PreparedConstraint { Indexed{key, subscript}, WholeNext{subscript}, Direct(DirectPlan) }
struct LivenessPrep {
    constraints: Vec<PreparedConstraint>,   // fully prepared, or ↓
    status: PrepStatus,                      // Ready | Inconclusive(reason)
}
```

`LivenessPrep::prepare(model, budget) -> LivenessPrep` runs ALL of: grammar-check
+ expand fairness syntax, resolve each action+subscript lexically, route each
constraint, build every Direct taken/enabled set (or install the lazy-error
policy), under the budget. It is Ready ONLY if every step succeeded; any failure
yields `Inconclusive(reason)` and discards partial work. The graph-liveness
checks take a `&LivenessPrep`: `Ready` -> run with `constraints`; `Inconclusive(r)`
-> return that reason for every property (feeding Phase-1's per-property outcome
without overwriting an independent Holds/Violated of a *different*, already-checked
property). No global mutable flag; `fairness_extraction_incomplete` is replaced by
this per-run prepared value.

## 1. Indexed routing rule (when the label index is sound)

Route a constraint `WF_v(A)` / `SF_v(A)` to `Indexed` ONLY when the label index
provably represents `A` faithfully; else `Direct`; if neither is decidable,
`Inconclusive(unsupported_shape)`. Conservative decidable test — `Indexed` iff ALL:

- `A` is a single head identifier with NO arguments (`A`, or `Next` -> `WholeNext`),
  i.e. `extract_action_name(A) == A` and `A` has no `(...)`;
- that head names exactly one top-level `Next` disjunct (no other disjunct shares
  the head — no overlap), checked against `split_action_disjuncts(Next)` +
  `extract_action_name` per disjunct;
- `A` is not alias/`LET`/operator-parameter bound to something the head hides.

Anything parameterized (`Step(c)`), disjunctive (`A \/ B`), quantified-in-action
(`\E n : Step(n)` — ONE constraint over that whole action), aliased, or
overlapping -> `Direct`. This makes the existing fast path opt-IN under proof and
is a no-op for the current corpus (all its fairness is single-head or WholeNext).

## 2. Lexical expansion grammar + algorithm

Supported fairness-formula grammar (anything outside -> `Inconclusive(unsupported_shape)`,
never a stronger extracted conjunction):

```
F ::= WF_v(A) | SF_v(A)                         -- fairness atom
    | F /\ F                                     -- conjunction
    | \A x \in D : F                             -- bounded universal (D state-independent, finite)
    | ( F )
    | Name        where Name == F' resolves      -- definition/LET wrapper, recurse
```

Expansion = a RECURSIVE traversal carrying a lexical env (immutable frames):

- `WF_v(A)`/`SF_v(A)`: emit one constraint; `A`'s free variables are resolved in
  the current env (bound quantifier values + constants + LET), NOT by text rewrite
  — bind them in the evaluator environment the Direct plan will use.
- `F /\ G`: expand both under the same env.
- `\A x \in D : F`: resolve `D` to its finite element VALUES in the current env
  (constants/inline/earlier-bound vars — DEPENDENT domains allowed because later
  binders see earlier frames). Multi-binder `\A x \in D1, y \in D2 : F` = nested
  `\A x \in D1 : \A y \in D2 : F`. For each value `c`, push a frame `x|->c`
  (shadowing an outer `x` without mutating it) and recurse. `D` NOT finitely
  resolvable (flexible/state-dependent/infinite) -> `Inconclusive(resource_limit)`
  or `(unsupported_shape)`. Empty `D` -> success, contributes no constraints.
- Do NOT expand a quantifier INSIDE an action (`WF_v(\E n : Step(n))` stays ONE
  Direct constraint whose action is the whole `\E` body).
- `LET`/definition wrapper: resolve and recurse, preserving its lexical env.

Enforce the budget INCREMENTALLY per emitted constraint / per domain element (section 5),
never by materializing the full Cartesian product first.

## 3. Direct oracle — fallible, evaluator-enforced

`DirectPlan` holds the compiled action AST, the bound env (incl. `TlaValue` args,
model values, instance context, LET frames), and the compiled subscript AST.

Primitives (both fallible, both subscript-aware):
- `taken(f,t) -> Result<bool, Inconclusive>`: evaluate `A` (bound env) at `state_f`
  under the BUDGET; among its successors find one that EXACTLY equals `state_t`
  (section 4); AND the subscript differs between `state_f`,`state_t` (subscript eval
  is part of the fallible op — an eval error on either side -> `Inconclusive`).
- `enabled(s) -> Result<bool, Inconclusive>`: evaluate `A` at `state_s` (budget);
  `true` iff some successor changes the subscript. Computed by EVAL, independent of
  recorded graph edges (an `ENABLED <<A(c)>>_v` witness successor need not be a
  recorded edge — correction #2).

Preparation materializes these into per-instance sets `Taken_c` (edges),
`Enabled_c` (states) so the tableau does set lookups, each built under the
budget; OR, if a lazy policy is chosen, the oracle evaluates on demand and any
`Inconclusive` aborts preparation.

Tableau integration: `find_fair_accepting_subsets`' `taken`/`enabled` become
`Result<bool, Inconclusive>`. The SF-pruning core is unchanged in STRUCTURE but
lifted to propagate the error channel: ANY `Inconclusive` from an oracle during
the search abandons the WHOLE property as `Inconclusive(reason)` — never a partial
Holds/Violated (a mid-search unknown could flip either verdict, so continuing is
unsound). Properties already decided are unaffected.

## 4. Exact normalization + matching (replaces fingerprint-only equality)

A successor produced by `evaluate_next_states` must be matched to an explored
graph state EXACTLY:
1. Normalize the evaluated successor through the SAME representation pipeline as
   explored states (canonicalization: symmetry/VIEW if applied, Seq/Function
   normal form, etc.).
2. Use the fingerprint ONLY to find candidate(s).
3. Confirm EXACT structural/semantic equality on a fingerprint hit (guards against
   collision and against a normalization mismatch).
4. If any transformation in the pipeline is NOT known liveness-preserving for this
   spec (VIEW/symmetry/state-constraint) -> gate the whole property
   `Inconclusive(view_or_symmetry)` (already a Phase-1 reason).

## 5. Resource budget (evaluator-enforced)

A single `Budget` threaded through preparation AND every `evaluate_next_states`
call, charged BEFORE/DURING successor generation (not after a giant `Vec` is
built). Counters with configurable limits: expanded tuples + generated
constraints; domain elements visited; action evaluations; successor candidates
produced+inspected; normalization/exact comparisons; stored taken edges + enabled
states. Any limit hit -> discard partial preparation -> `Inconclusive(resource_limit)`.
Expansion is incremental (stream domain elements, stop at the limit), never a
materialized Cartesian product.

## 6. Test matrix (TLC-cross-checked)

As in the superseded section PLUS: an empty-domain `\A n \in {} : WF..` (vacuous,
property checked); a dependent-domain binder; a `WF_v(\E n : Step(n))` single-
constraint case; an overlapping-Next-disjunct spec forced to Direct; a
resource-limit spec that must report `Inconclusive(resource_limit)` not a verdict;
and the Fermion `ReproQuantWF` flipping from inconclusive to CHECKED-and-holds.
Re-run all existing liveness + discriminator specs (no regression — the Indexed
path is a provable no-op for them).

## 7. Rollout

Single PR stacked on #214. Order: `LivenessPrep` + routing + grammar/expansion ->
Direct oracle + budget -> normalization -> tableau error-channel lift -> tests.
Codex impl-review at the milestone; diff_tlc CI. Re-review THIS Revision 2 design
before implementation if the verdict was still design-needs-changes.

---

## Revision 2 addendum — final two blocking items (3rd design review)

The 3rd review resolved sections 2/3/4 (lexical expansion, transactional
prep+oracle errors, normalization). Two items close here.

### A. Exact Indexed index-fidelity invariant (section 1)

The single-head/sole-disjunct syntactic test is NECESSARY but not SUFFICIENT: the
label index is built from recorded transitions, and successor DEDUPLICATION can
drop the edge produced by disjunct `A` while keeping an identical edge `(s,t)`
labelled by another disjunct `B` (`A: x'=1 /\ UNCHANGED y` and
`B: x'=1 /\ y'=y` produce the same successor). Then the `A` bucket MISSES `(s,t)`
even though `A` genuinely labels it — an unsound Indexed "not taken".

Exact invariant that `Indexed` requires:

> For every graph edge `(s,t)`, the `A` bucket contains `(s,t)` IFF evaluating the
> single resolved disjunct `A` at `s` can produce `t` — regardless of whether any
> other disjunct also produces `t` and regardless of dedup.

This holds only when the transition labeller records a label for EVERY producing
disjunct of a shared edge (multi-label edges), OR `A`'s successor set is disjoint
from every other disjunct's on the reachable graph. Since neither is guaranteed by
the current single-label, dedup-on-fingerprint index, the routing rule is
TIGHTENED: `Indexed` is used ONLY when the labeller is known to satisfy the
multi-label invariant for `A`; otherwise `A` (even single-head, sole-disjunct)
routes to **Direct**, where `taken`/`enabled` evaluate the exact resolved `A`
disjunct and so are correct by construction. Identity is **resolved operator
identity** (module + instance + definition), never source spelling — two specs
that both define `Step` in different instances are different actions.

Net: Direct is the sound default; Indexed is a provable-fidelity fast path. For
the current corpus the labeller's edges are 1:1 with disjuncts (no lossy dedup
across distinct-head disjuncts), so the existing specs stay on the fast path and
do not regress; a spec where fidelity cannot be proven simply pays Direct's eval
cost (or, if that exceeds budget, reports `Inconclusive(resource_limit)`).

### B. Evaluator-internal, allocation-aware budget (section 5)

The multiplicity counters are necessary but do not bound work/memory INSIDE one
counted operation (a huge `SUBSET` domain, one enormous set/seq/function value, a
nonterminating recursive operator, deep normalization/equality over a giant
value). The budget must therefore be enforced at evaluator granularity:

- A `Budget` handle is threaded into the action evaluator, domain enumeration,
  normalization, fingerprinting, and deep-equality used by Direct preparation —
  reusing/extending tlaplusplus's EXISTING evaluation budget (CLAUDE.md:
  "Evaluation budget to prevent exponential blowup in analysis") rather than a
  parallel mechanism. It charges, with configurable limits:
  - evaluator operator-steps and recursive-call depth/count;
  - value nodes (or bytes) charged BEFORE allocation — a value that would exceed
    the node/byte limit aborts construction;
  - domain-expression construction AND enumeration (stream elements; stop at the
    element limit before materializing the whole domain);
  - successor construction (stream; an interruptible `evaluate_next_states` that
    yields candidates and can stop before building an unbounded `Vec`);
  - subscript evaluation; normalization/fingerprint/deep-equality ops;
  - definition unfolding (WITH cycle detection — correction from the review) and
    grammar/AST traversal during expansion.
- Any limit hit anywhere → the evaluator returns a budget-exceeded error →
  preparation discards partial work → `LivenessPrep::Inconclusive(resource_limit)`.

Implementation note (scope honesty): instrumenting the evaluator with
allocation-aware, streaming, interruptible accounting is itself a meaningful
sub-project. Where the existing budget cannot *guarantee* bounded work on a single
operation needed by Direct preparation, the sound interim is to CAP the operation
(domain size, value size, eval steps) and, on exceeding the cap, report
`Inconclusive(resource_limit)` — never attempt the unbounded operation. That keeps
soundness (no OOM, no wrong verdict) while the full fine-grained budget is built
incrementally; a capped-and-inconclusive run is strictly better than today's
unchecked deferral.

### Status

With A (Direct-as-sound-default + fidelity invariant) and B (evaluator-granular,
cap-or-budget), all five blocking corrections are addressed in the spec. Proceed
to implementation with the usual milestone impl-review; the budget sub-project (B)
lands incrementally behind the cap-and-inconclusive fallback so no stage ships an
unbounded path.
