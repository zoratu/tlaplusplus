//! Quantified / parameterized fairness — Stage 1: lexical expansion of the
//! fairness-formula grammar into per-instance fairness atoms.
//!
//! This implements §2 (lexical expansion grammar + algorithm) and the §5 budget
//! (expansion side) of the DESIGN-APPROVED `docs/quantified-fairness-design.md`.
//! It is a PURE function over the parsed Spec fairness text + the module/config;
//! it does NOT yet alter any liveness verdict (the Direct oracle, routing, tableau
//! error-channel, and normalization are later stages). So wiring this in is a
//! no-op for behaviour until those stages land — a safe, testable foundation.
//!
//! Soundness rule (from the design): anything OUTSIDE the supported grammar, or a
//! domain that is not finitely resolvable, yields `Inconclusive(reason)` — NEVER a
//! partially-extracted, stronger conjunction. Expansion is INCREMENTAL under a
//! budget: it streams domain elements and stops at the limit, never materializing
//! an unbounded Cartesian product.
//!
//! Grammar (anything else → `Inconclusive(UnsupportedShape)`):
//! ```text
//! F ::= WF_v(A) | SF_v(A)                 -- fairness atom
//!     | F /\ F                             -- conjunction
//!     | \A x \in D : F                     -- bounded universal (D finite, state-independent)
//!     | ( F )
//!     | Name   where Name == F' resolves   -- definition/LET wrapper, recurse
//! ```

use std::collections::BTreeMap;

use crate::tla::cfg::ConfigValue;
use crate::tla::formula::split_top_level;
use crate::tla::module::TlaModule;

/// Why a liveness obligation could not be conclusively prepared/checked. The
/// string codes match the Phase-1 `liveness=inconclusive` reason codes so the two
/// layers stay consistent.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InconclusiveReason {
    /// A fairness/property shape outside the supported grammar.
    UnsupportedShape,
    /// A domain / expansion that exceeded the resource budget or is not finitely
    /// resolvable (streamed off a limit).
    ResourceLimit,
}

impl InconclusiveReason {
    pub fn code(&self) -> &'static str {
        match self {
            InconclusiveReason::UnsupportedShape => "unsupported_shape",
            InconclusiveReason::ResourceLimit => "resource_limit",
        }
    }
}

/// Weak vs strong fairness.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FairnessKind {
    Weak,
    Strong,
}

/// One per-instance fairness atom produced by expansion: `WF_<<subscript>>(action)`
/// / `SF_...` with the bound variables of any enclosing `\A` quantifier resolved
/// to concrete values. `bindings` is the lexical environment (var → value) the
/// later Direct oracle evaluates the action under — bound in an ENVIRONMENT, not
/// substituted into the action text (per the design).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FairnessInstance {
    pub kind: FairnessKind,
    /// The fairness action source text, e.g. `Set(n)` — the quantifier variable is
    /// NOT rewritten here; its value is in `bindings`.
    pub action: String,
    /// The raw subscript tokens as parsed (`["vars"]`, `["x","y"]`); resolution to
    /// concrete state variables is the existing `resolve_subscript_vars` step.
    pub subscript: Vec<String>,
    /// Lexical environment: bound quantifier variable → concrete value.
    pub bindings: Vec<(String, ConfigValue)>,
}

/// Budget for the expansion side (the §5 budget's expansion counters). Enforced
/// INCREMENTALLY: domain elements and emitted instances are charged as produced,
/// so expansion stops BEFORE materializing an unbounded product. (Evaluator-side
/// budget for the Direct oracle is a later stage.)
#[derive(Debug, Clone)]
pub struct ExpansionBudget {
    pub max_instances: usize,
    pub max_domain_elements: usize,
    pub max_depth: usize,
}

impl Default for ExpansionBudget {
    fn default() -> Self {
        // Generous but finite — a real spec's per-node fairness is tens of nodes,
        // not millions. Exceeding this reports inconclusive(resource_limit), never
        // an unbounded run or a dropped instance.
        ExpansionBudget {
            max_instances: 100_000,
            max_domain_elements: 100_000,
            max_depth: 32,
        }
    }
}

#[derive(Debug, Default)]
struct BudgetState {
    instances: usize,
    domain_elements: usize,
}

/// Result of expanding one fairness conjunct (or the whole Spec fairness).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Expansion {
    /// Fully expanded to these per-instance atoms (possibly empty — a vacuous
    /// `\A x \in {} : ..` contributes none, which is sound).
    Instances(Vec<FairnessInstance>),
    /// Could not be soundly expanded; leave the liveness property unchecked.
    Inconclusive(InconclusiveReason),
}

/// Expand a fairness-formula text `f` (a conjunct of the Spec beyond
/// `Init`/`[][Next]_v`) into per-instance atoms, under `budget`, resolving bound
/// domains against `module` definitions and `constants`. The lexical environment
/// `env` carries outer `\A` bindings (empty at the top call).
pub fn expand_fairness(
    f: &str,
    module: &TlaModule,
    constants: &BTreeMap<String, ConfigValue>,
    budget: &ExpansionBudget,
) -> Expansion {
    let mut state = BudgetState::default();
    let mut out = Vec::new();
    match expand_rec(f, module, constants, &[], budget, &mut state, 0, &mut out) {
        Ok(()) => Expansion::Instances(out),
        Err(reason) => Expansion::Inconclusive(reason),
    }
}

#[allow(clippy::too_many_arguments)]
fn expand_rec(
    f: &str,
    module: &TlaModule,
    constants: &BTreeMap<String, ConfigValue>,
    env: &[(String, ConfigValue)],
    budget: &ExpansionBudget,
    state: &mut BudgetState,
    depth: usize,
    out: &mut Vec<FairnessInstance>,
) -> Result<(), InconclusiveReason> {
    if depth > budget.max_depth {
        return Err(InconclusiveReason::ResourceLimit);
    }
    let s = strip_outer_parens(f.trim());

    // Conjunction: expand every top-level `/\` conjunct under the same env.
    let conjs = split_top_level(s, "/\\");
    if conjs.len() > 1 {
        for c in conjs {
            expand_rec(
                c.trim(),
                module,
                constants,
                env,
                budget,
                state,
                depth + 1,
                out,
            )?;
        }
        return Ok(());
    }

    // Bounded universal: `\A x \in D : F` (also `\A x \in D1, y \in D2 : F`).
    if let Some((binders, body)) = parse_bounded_forall(s) {
        return expand_forall(
            &binders, body, module, constants, env, budget, state, depth, out,
        );
    }

    // Fairness atom: `WF_<sub>(A)` / `SF_<sub>(A)`.
    if let Some((kind, subscript, action)) = parse_fairness_atom(s) {
        charge_instance(budget, state)?;
        out.push(FairnessInstance {
            kind,
            action,
            subscript,
            bindings: env.to_vec(),
        });
        return Ok(());
    }

    // A bare operator name that resolves to a (zero-arg) definition whose body is
    // itself in the grammar: unfold and recurse (LET/def wrapper).
    if let Some(name) = parse_identifier(s) {
        if let Some(def) = module.definitions.get(&name) {
            if def.params.is_empty() {
                let body = def.body.clone();
                return expand_rec(
                    &body,
                    module,
                    constants,
                    env,
                    budget,
                    state,
                    depth + 1,
                    out,
                );
            }
        }
    }

    // Anything else is outside the supported grammar.
    Err(InconclusiveReason::UnsupportedShape)
}

#[allow(clippy::too_many_arguments)]
fn expand_forall(
    binders: &[(String, String)],
    body: &str,
    module: &TlaModule,
    constants: &BTreeMap<String, ConfigValue>,
    env: &[(String, ConfigValue)],
    budget: &ExpansionBudget,
    state: &mut BudgetState,
    depth: usize,
    out: &mut Vec<FairnessInstance>,
) -> Result<(), InconclusiveReason> {
    // Desugar `\A x \in D1, y \in D2 : F` to nested foralls so later binders see
    // earlier frames (dependent domains).
    let (var, domain_expr) = &binders[0];
    let elems = match resolve_finite_domain(domain_expr, constants, env) {
        Some(v) => v,
        None => return Err(InconclusiveReason::ResourceLimit),
    };
    for value in elems {
        state.domain_elements += 1;
        if state.domain_elements > budget.max_domain_elements {
            return Err(InconclusiveReason::ResourceLimit);
        }
        // Push an immutable frame `var ↦ value` (shadows an outer `var`).
        let mut new_env = env.to_vec();
        new_env.push((var.clone(), value));
        if binders.len() > 1 {
            expand_forall(
                &binders[1..],
                body,
                module,
                constants,
                &new_env,
                budget,
                state,
                depth + 1,
                out,
            )?;
        } else {
            expand_rec(
                body,
                module,
                constants,
                &new_env,
                budget,
                state,
                depth + 1,
                out,
            )?;
        }
    }
    Ok(())
}

fn charge_instance(budget: &ExpansionBudget, state: &mut BudgetState) -> Result<(), InconclusiveReason> {
    state.instances += 1;
    if state.instances > budget.max_instances {
        Err(InconclusiveReason::ResourceLimit)
    } else {
        Ok(())
    }
}

/// Resolve a domain expression to its finite element VALUES, in the current env.
/// Supports an inline `{a, b, ..}` literal and a constant/env name bound to a
/// finite `Set`. `None` if not statically finite (e.g. `Nat`, an operator call) —
/// the caller turns that into `Inconclusive(resource_limit)`.
fn resolve_finite_domain(
    domain: &str,
    constants: &BTreeMap<String, ConfigValue>,
    env: &[(String, ConfigValue)],
) -> Option<Vec<ConfigValue>> {
    let d = strip_outer_parens(domain.trim());
    if let Some(inner) = d.strip_prefix('{').and_then(|x| x.strip_suffix('}')) {
        let mut out = Vec::new();
        for elem in split_top_level(inner, ",") {
            let e = elem.trim();
            if e.is_empty() {
                continue;
            }
            out.push(parse_atom_value(e, env));
        }
        return Some(out);
    }
    if let Some(name) = parse_identifier(d) {
        // An earlier binder bound this name to a Set.
        if let Some((_, ConfigValue::Set(items))) = env.iter().find(|(n, _)| *n == name) {
            return Some(items.clone());
        }
        if let Some(ConfigValue::Set(items)) = constants.get(&name) {
            return Some(items.clone());
        }
    }
    None
}

/// Parse a domain-element atom to a value (model value / int / bool); falls back
/// to a model value for an opaque identifier.
fn parse_atom_value(tok: &str, env: &[(String, ConfigValue)]) -> ConfigValue {
    let t = tok.trim();
    if let Ok(i) = t.parse::<i64>() {
        return ConfigValue::Int(i);
    }
    if t == "TRUE" {
        return ConfigValue::Bool(true);
    }
    if t == "FALSE" {
        return ConfigValue::Bool(false);
    }
    if let Some((_, v)) = env.iter().find(|(n, _)| n == t) {
        return v.clone();
    }
    ConfigValue::ModelValue(t.to_string())
}

/// Parse `\A x \in D : body` (one or more comma-separated binders), tolerating one
/// layer of outer parens. Returns `(binders, body)`.
fn parse_bounded_forall(s: &str) -> Option<(Vec<(String, String)>, &str)> {
    let rest = s.strip_prefix("\\A")?.trim_start();
    let colon = top_level_colon(rest)?;
    let binder_text = rest[..colon].trim();
    let body = rest[colon + 1..].trim();
    let mut binders = Vec::new();
    for b in split_top_level(binder_text, ",") {
        let b = b.trim();
        let in_idx = b.find("\\in")?;
        let var = parse_identifier(b[..in_idx].trim())?;
        let domain = b[in_idx + 3..].trim().to_string();
        binders.push((var, domain));
    }
    if binders.is_empty() {
        return None;
    }
    Some((binders, body))
}

/// Parse `WF_<sub>(A)` / `SF_<sub>(A)` → (kind, subscript tokens, action text).
fn parse_fairness_atom(s: &str) -> Option<(FairnessKind, Vec<String>, String)> {
    let (kind, rest) = if let Some(r) = s.strip_prefix("WF_") {
        (FairnessKind::Weak, r)
    } else if let Some(r) = s.strip_prefix("SF_") {
        (FairnessKind::Strong, r)
    } else {
        return None;
    };
    // `<sub>(action)`: the subscript is everything up to the first `(`, and the
    // action is that paren group — whose MATCHING close must be the LAST char, so
    // nothing trails (`WF_v(A) \/ WF_v(B)` is rejected: the `(A)` close is not the
    // end). This also correctly spans nested parens inside the action.
    let paren = rest.find('(')?;
    let sub_text = rest[..paren].trim();
    let bytes = rest.as_bytes();
    let mut depth = 0i32;
    let mut close = None;
    for (i, &c) in bytes.iter().enumerate().skip(paren) {
        match c {
            b'(' => depth += 1,
            b')' => {
                depth -= 1;
                if depth == 0 {
                    close = Some(i);
                    break;
                }
            }
            _ => {}
        }
    }
    let close = close?;
    // Reject if any non-whitespace follows the matching close.
    if rest[close + 1..].trim() != "" {
        return None;
    }
    let action = rest[paren + 1..close].trim().to_string();
    let subscript = parse_subscript_tokens(sub_text);
    Some((kind, subscript, action))
}

fn parse_subscript_tokens(sub: &str) -> Vec<String> {
    let s = sub.trim();
    if let Some(inner) = s.strip_prefix("<<").and_then(|x| x.strip_suffix(">>")) {
        return inner
            .split(',')
            .map(|p| p.trim().to_string())
            .filter(|p| !p.is_empty())
            .collect();
    }
    vec![s.to_string()]
}

fn parse_identifier(s: &str) -> Option<String> {
    let t = s.trim();
    if t.is_empty() {
        return None;
    }
    let mut chars = t.chars();
    match chars.next() {
        Some(c) if c.is_alphabetic() || c == '_' => {}
        _ => return None,
    }
    if t.chars().all(|c| c.is_alphanumeric() || c == '_') {
        Some(t.to_string())
    } else {
        None
    }
}

/// First top-level `:` (bracket depth 0) not part of `::`/`:=`.
fn top_level_colon(s: &str) -> Option<usize> {
    let b = s.as_bytes();
    let mut depth = 0i32;
    for (i, &c) in b.iter().enumerate() {
        match c {
            b'(' | b'[' | b'{' => depth += 1,
            b')' | b']' | b'}' => depth -= 1,
            b':' if depth == 0 => {
                let next = b.get(i + 1).copied();
                let prev = if i > 0 { b.get(i - 1).copied() } else { None };
                if next != Some(b'=') && next != Some(b':') && prev != Some(b':') {
                    return Some(i);
                }
            }
            _ => {}
        }
    }
    None
}

/// Strip parens that wrap the WHOLE string (depth never returns to 0 before end).
fn strip_outer_parens(s: &str) -> &str {
    let mut cur = s.trim();
    loop {
        let inner = match cur.strip_prefix('(').and_then(|x| x.strip_suffix(')')) {
            Some(i) => i.trim(),
            None => return cur,
        };
        let mut depth = 0i32;
        let mut ok = true;
        for c in inner.chars() {
            match c {
                '(' => depth += 1,
                ')' => {
                    depth -= 1;
                    if depth < 0 {
                        ok = false;
                        break;
                    }
                }
                _ => {}
            }
        }
        if ok && depth == 0 {
            cur = inner;
        } else {
            return cur;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tla::module::{TlaDefinition, TlaModule};

    fn empty_module() -> TlaModule {
        TlaModule::default()
    }

    fn consts(pairs: &[(&str, ConfigValue)]) -> BTreeMap<String, ConfigValue> {
        pairs.iter().map(|(k, v)| (k.to_string(), v.clone())).collect()
    }

    fn mv(s: &str) -> ConfigValue {
        ConfigValue::ModelValue(s.to_string())
    }

    #[test]
    fn quantified_inline_domain_expands_per_instance() {
        let r = expand_fairness(
            "\\A n \\in {a, b} : WF_vars(Set(n))",
            &empty_module(),
            &consts(&[]),
            &ExpansionBudget::default(),
        );
        let Expansion::Instances(insts) = r else {
            panic!("expected instances, got {:?}", r)
        };
        assert_eq!(insts.len(), 2);
        assert!(insts.iter().all(|i| i.action == "Set(n)" && i.kind == FairnessKind::Weak));
        assert!(insts.iter().any(|i| i.bindings == vec![("n".into(), mv("a"))]));
        assert!(insts.iter().any(|i| i.bindings == vec![("n".into(), mv("b"))]));
    }

    #[test]
    fn quantified_constant_domain_expands() {
        let r = expand_fairness(
            "\\A n \\in N : SF_x(Step(n))",
            &empty_module(),
            &consts(&[("N", ConfigValue::Set(vec![mv("n1"), mv("n2"), mv("n3")]))]),
            &ExpansionBudget::default(),
        );
        let Expansion::Instances(insts) = r else {
            panic!("expected instances, got {:?}", r)
        };
        assert_eq!(insts.len(), 3);
        assert!(insts.iter().all(|i| i.kind == FairnessKind::Strong));
    }

    #[test]
    fn empty_domain_is_vacuous_not_inconclusive() {
        let r = expand_fairness(
            "\\A n \\in {} : WF_vars(Set(n))",
            &empty_module(),
            &consts(&[]),
            &ExpansionBudget::default(),
        );
        assert_eq!(r, Expansion::Instances(vec![]));
    }

    #[test]
    fn conjunction_of_quantified_and_inline() {
        let r = expand_fairness(
            "(\\A n \\in {a, b} : WF_v(Step(n))) /\\ WF_v(Tick)",
            &empty_module(),
            &consts(&[]),
            &ExpansionBudget::default(),
        );
        let Expansion::Instances(insts) = r else {
            panic!("expected instances, got {:?}", r)
        };
        assert_eq!(insts.len(), 3); // Step(a), Step(b), Tick
        assert!(insts.iter().any(|i| i.action == "Tick" && i.bindings.is_empty()));
    }

    #[test]
    fn multi_binder_is_cartesian() {
        let r = expand_fairness(
            "\\A n \\in {a, b}, m \\in {p, q} : WF_v(Act(n, m))",
            &empty_module(),
            &consts(&[]),
            &ExpansionBudget::default(),
        );
        let Expansion::Instances(insts) = r else {
            panic!("expected instances, got {:?}", r)
        };
        assert_eq!(insts.len(), 4);
        assert!(insts.iter().all(|i| i.bindings.len() == 2));
    }

    #[test]
    fn named_operator_wrapper_unfolds() {
        let mut m = empty_module();
        m.definitions.insert(
            "Fairness".to_string(),
            TlaDefinition {
                name: "Fairness".to_string(),
                params: vec![],
                body: "\\A n \\in {a, b} : WF_v(Step(n))".to_string(),
                is_recursive: false,
            },
        );
        let r = expand_fairness("Fairness", &m, &consts(&[]), &ExpansionBudget::default());
        let Expansion::Instances(insts) = r else {
            panic!("expected instances, got {:?}", r)
        };
        assert_eq!(insts.len(), 2);
    }

    #[test]
    fn unresolvable_domain_is_resource_limit() {
        // `Nat` is not a finite resolvable set.
        let r = expand_fairness(
            "\\A n \\in Nat : WF_v(Step(n))",
            &empty_module(),
            &consts(&[]),
            &ExpansionBudget::default(),
        );
        assert_eq!(r, Expansion::Inconclusive(InconclusiveReason::ResourceLimit));
    }

    #[test]
    fn unsupported_shape_is_inconclusive() {
        // A disjunction of fairness is outside the grammar.
        let r = expand_fairness(
            "WF_v(A) \\/ WF_v(B)",
            &empty_module(),
            &consts(&[]),
            &ExpansionBudget::default(),
        );
        assert_eq!(r, Expansion::Inconclusive(InconclusiveReason::UnsupportedShape));
    }

    #[test]
    fn domain_budget_overflow_is_resource_limit() {
        let tight = ExpansionBudget {
            max_instances: 1,
            max_domain_elements: 1,
            max_depth: 32,
        };
        let r = expand_fairness(
            "\\A n \\in {a, b, c} : WF_v(Step(n))",
            &empty_module(),
            &consts(&[]),
            &tight,
        );
        assert_eq!(r, Expansion::Inconclusive(InconclusiveReason::ResourceLimit));
    }

    #[test]
    fn plain_inline_wf_single_instance() {
        let r = expand_fairness(
            "WF_vars(Next)",
            &empty_module(),
            &consts(&[]),
            &ExpansionBudget::default(),
        );
        let Expansion::Instances(insts) = r else {
            panic!("expected instances, got {:?}", r)
        };
        assert_eq!(insts.len(), 1);
        assert_eq!(insts[0].action, "Next");
        assert_eq!(insts[0].subscript, vec!["vars".to_string()]);
        assert!(insts[0].bindings.is_empty());
    }
}
