//! Phase 1 gate-safety: a liveness property left UNCHECKED for a soundness reason
//! must be reported as inconclusive, not silently pass as "no violation". This
//! tests the model-level `liveness_inconclusive_reasons()` that the CLI surfaces
//! as `liveness=inconclusive` and (with --fail-on-inconclusive) a non-zero exit.

use std::fs;

use tempfile::TempDir;
use tlaplusplus::models::tla_native::TlaModel;

fn load(module_name: &str, module_src: &str, cfg_src: &str) -> TlaModel {
    let dir = TempDir::new().expect("tempdir");
    let module_path = dir.path().join(format!("{module_name}.tla"));
    let cfg_path = dir.path().join(format!("{module_name}.cfg"));
    fs::write(&module_path, module_src).expect("write module");
    fs::write(&cfg_path, cfg_src).expect("write cfg");
    TlaModel::from_files(&module_path, Some(&cfg_path), None, None).expect("model loads")
}

// Quantified fairness is deferred → the <>[](..) property is left UNCHECKED and
// must be reported inconclusive with reason `fairness_incomplete`.
const QUANT: &str = r#"---- MODULE IncQuant ----
CONSTANT N
VARIABLE x
Init == x = [n \in N |-> 0]
Set(n) == x[n] = 0 /\ x' = [x EXCEPT ![n] = 1]
Next == \E n \in N : Set(n)
Spec == Init /\ [][Next]_x /\ \A n \in N : WF_x(Set(n))
AllSet == <>[](\A n \in N : x[n] = 1)
====
"#;

// Fully-resolvable inline fairness → the property IS checked, so it must NOT be
// listed as inconclusive (it holds, or its violation is reported separately).
const INLINE: &str = r#"---- MODULE IncInline ----
EXTENDS Naturals
VARIABLE x
Init == x = 0
Next == x < 2 /\ x' = x + 1
Spec == Init /\ [][Next]_x /\ WF_x(Next)
EvTwo == <>[](x = 2)
====
"#;

#[test]
fn quantified_fairness_property_is_inconclusive() {
    let model = load(
        "IncQuant",
        QUANT,
        "CONSTANT N = {a, b}\nSPECIFICATION Spec\nCHECK_DEADLOCK FALSE\nPROPERTIES\n  AllSet\n",
    );
    let inc = model.liveness_inconclusive_reasons();
    assert!(
        inc.iter().any(|(p, r)| p == "AllSet" && *r == "fairness_incomplete"),
        "quantified-fairness property must be reported inconclusive(fairness_incomplete); got {:?}",
        inc
    );
}

#[test]
fn resolvable_fairness_property_is_not_inconclusive() {
    let model = load(
        "IncInline",
        INLINE,
        "SPECIFICATION Spec\nCHECK_DEADLOCK FALSE\nPROPERTIES\n  EvTwo\n",
    );
    let inc = model.liveness_inconclusive_reasons();
    assert!(
        inc.is_empty(),
        "a fully-resolvable liveness property must be CHECKED, not inconclusive; got {:?}",
        inc
    );
}

// `[](P => <>Q)` is an `Always(Implies(..))` AST shape: `is_liveness_property()`
// has no `Always` arm, but the graph checks DO handle it (graph_liveness_eventually_shape).
// The classifier must treat it as HANDLED (not drop it, not call it unsupported).
// With deferred quantified fairness it is therefore inconclusive(fairness_incomplete).
const IMPL_QUANT: &str = r#"---- MODULE IncImplQuant ----
CONSTANT N
VARIABLE x
Init == x = [n \in N |-> 0]
Set(n) == x[n] = 0 /\ x' = [x EXCEPT ![n] = 1]
Next == \E n \in N : Set(n)
Spec == Init /\ [][Next]_x /\ \A n \in N : WF_x(Set(n))
AllDone == [](TRUE => <>(\A n \in N : x[n] = 1))
====
"#;

#[test]
fn always_implies_eventually_shape_is_handled_not_dropped() {
    // Regression for the Codex-flagged drift: the `[](P=><>Q)` shape must be
    // classified by the graph-check shape fns, NOT is_liveness_property() (which
    // lacks an Always arm). Here it is handled-but-globally-bailed → inconclusive
    // with the GLOBAL reason (fairness_incomplete), never "unsupported_shape".
    let model = load(
        "IncImplQuant",
        IMPL_QUANT,
        "CONSTANT N = {a, b}\nSPECIFICATION Spec\nCHECK_DEADLOCK FALSE\nPROPERTIES\n  AllDone\n",
    );
    let inc = model.liveness_inconclusive_reasons();
    assert!(
        inc.iter().any(|(p, r)| p == "AllDone" && *r == "fairness_incomplete"),
        "[](P=><>Q) must be handled-shape → global reason, not unsupported_shape; got {:?}",
        inc
    );
}

// A spec that conjoins a NON-fairness temporal assumption → non_fairness_assumption.
const NONFAIR_ASSUMPTION: &str = r#"---- MODULE IncNonFair ----
EXTENDS Naturals
VARIABLE x
Init == x = 0
Next == x < 2 /\ x' = x + 1
Spec == Init /\ [][Next]_x /\ WF_x(Next) /\ <>(x = 1)
EvTwo == <>[](x = 2)
====
"#;

#[test]
fn non_fairness_assumption_reason() {
    let model = load(
        "IncNonFair",
        NONFAIR_ASSUMPTION,
        "SPECIFICATION Spec\nCHECK_DEADLOCK FALSE\nPROPERTIES\n  EvTwo\n",
    );
    let inc = model.liveness_inconclusive_reasons();
    assert!(
        inc.iter().any(|(p, r)| p == "EvTwo" && *r == "non_fairness_assumption"),
        "a non-fairness temporal Spec conjunct must yield non_fairness_assumption; got {:?}",
        inc
    );
}
