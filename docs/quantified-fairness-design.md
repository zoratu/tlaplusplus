# Quantified / parameterized fairness — design

Status: design (pre-implementation). Follows the tableau liveness rewrite
(`docs/liveness-tableau-design.md`). Unblocks Fermion's real liveness specs
(per-node `\A n \in Nodes : WF_v(Step(n))`), currently left UNCHECKED-with-warning
because the old SCC checker — and the shipped tableau's label-indexed primitives —
collapse `Step(a)` and `Step(b)` to the head label `Step`.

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

## Rollout

Expansion + the closure refactor + direct-eval + the inconclusive signal land
together (the expansion is only sound once direct-eval exists). Behind the same
entry points; `find_fair_accepting_subsets`'s SF-pruning core is untouched.
Codex design-review THIS doc, then implement, then Codex impl-review, then
diff_tlc CI. New PR stacked on #213.
