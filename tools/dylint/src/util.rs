use rustc_ast as ast;
use rustc_attr_ir::{Attribute, AttributeKind, CfgEntry};
use rustc_hir::def::{CtorOf, DefKind, Res};
use rustc_hir::{HirId, Pat, PatKind};
use rustc_lint::{EarlyContext, LateContext, Lint, LintContext};
use rustc_middle::ty::{self, AdtDef, GenericArgKind, Ty};
use rustc_span::{Span, Symbol, sym};

/// Returns `true` if `ty` contains any raw floating-point type (`f32`/`f64`) anywhere in its
/// type arguments, references, tuples, arrays, or slices.
pub fn contains_raw_float<'tcx>(ty: Ty<'tcx>) -> bool {
    ty.walk().any(|arg| {
        let GenericArgKind::Type(inner) = arg.kind() else {
            return false;
        };
        matches!(inner.kind(), ty::Float(_))
    })
}

/// Strips any nesting of `Option` and `Box` from `ty`.
pub fn peel_option_box<'tcx>(cx: &LateContext<'tcx>, mut ty: Ty<'tcx>) -> Ty<'tcx> {
    while let ty::Adt(adt_def, args) = *ty.kind()
        && (adt_def.is_box() || is_diagnostic_adt(cx, adt_def, sym::Option))
    {
        ty = args.type_at(0);
    }
    ty
}

/// Returns `true` if `pat` matches `Result::Ok(..)`.
pub fn is_result_ok_pat<'tcx>(cx: &LateContext<'tcx>, pat: &'tcx Pat<'tcx>) -> bool {
    let PatKind::TupleStruct(qpath, ..) = pat.kind else {
        return false;
    };
    let Res::Def(DefKind::Ctor(CtorOf::Variant, _), ctor_id) =
        cx.qpath_res(&qpath, pat.hir_id)
    else {
        return false;
    };
    let variant_id = cx.tcx.parent(ctor_id);
    if cx.tcx.item_name(variant_id) != sym::Ok {
        return false;
    }
    let enum_id = cx.tcx.parent(variant_id);
    cx.tcx.get_diagnostic_item(sym::Result) == Some(enum_id)
}

struct PlainDiag {
    message: String,
    help: Option<String>,
}

impl<'a> rustc_errors::Diagnostic<'a> for PlainDiag {
    fn into_diag(
        self,
        dcx: rustc_errors::DiagCtxtHandle<'a>,
        level: rustc_errors::Level,
    ) -> rustc_errors::Diag<'a> {
        let mut diag = rustc_errors::Diag::new(dcx, level, self.message);
        if let Some(help) = self.help {
            diag.help(help);
        }
        diag
    }
}

pub fn emit_hir_lint(
    cx: &LateContext<'_>,
    lint: &'static Lint,
    span: Span,
    message: impl Into<String>,
    help: Option<String>,
) {
    cx.emit_span_lint(
        lint,
        span,
        PlainDiag {
            message: message.into(),
            help,
        },
    );
}

pub fn emit_ast_lint(
    cx: &EarlyContext<'_>,
    lint: &'static Lint,
    span: Span,
    message: impl Into<String>,
    help: Option<String>,
) {
    cx.emit_span_lint(
        lint,
        span,
        PlainDiag {
            message: message.into(),
            help,
        },
    );
}

/// Returns `true` if `hir_id` itself or any enclosing HIR node is marked as test code
/// (`#[cfg(test)]` or `#[test]`).
pub fn is_in_test_code(cx: &LateContext<'_>, hir_id: HirId) -> bool {
    let tcx = cx.tcx;
    for (id, _node) in
        std::iter::once((hir_id, tcx.hir_node(hir_id))).chain(tcx.hir_parent_iter(hir_id))
    {
        if hir_attrs_indicate_test(tcx.hir_attrs(id)) {
            return true;
        }
    }
    false
}

fn cfg_entry_has_positive_test(entry: &CfgEntry) -> bool {
    match entry {
        CfgEntry::NameValue {
            name, value: None, ..
        } => *name == sym::test,
        CfgEntry::All(subs, _) => subs.iter().any(cfg_entry_has_positive_test),
        CfgEntry::Any(subs, _) => !subs.is_empty() && subs.iter().all(cfg_entry_has_positive_test),
        CfgEntry::Not(..)
        | CfgEntry::Bool(..)
        | CfgEntry::NameValue { .. }
        | CfgEntry::Version(..) => false,
    }
}

fn hir_attrs_indicate_test(attrs: &[Attribute]) -> bool {
    attrs.iter().any(|attr| match attr {
        Attribute::Parsed(AttributeKind::RustcTestMarker(_)) => true,
        Attribute::Parsed(AttributeKind::CfgTrace(entries)) => {
            entries.iter().any(|(entry, _)| cfg_entry_has_positive_test(entry))
        }
        Attribute::Tool(item) => {
            item.path
                .segments
                .last()
                .is_some_and(|s| *s == sym::test)
        }
        _ => false,
    })
}

fn meta_list_has_positive_test(list: &[ast::MetaItemInner], require_all: bool) -> bool {
    if require_all {
        return !list.is_empty() && list.iter().all(meta_item_has_positive_test);
    }
    list.iter().any(meta_item_has_positive_test)
}

fn meta_item_has_positive_test(item: &ast::MetaItemInner) -> bool {
    let Some(meta) = item.meta_item() else {
        return false;
    };
    if meta.has_name(sym::not) {
        return false;
    }
    if meta.has_name(sym::test) && meta.is_word() {
        return true;
    }
    if meta.has_name(sym::all)
        && let Some(inner) = meta.meta_item_list()
    {
        return meta_list_has_positive_test(&inner, false);
    }
    if meta.has_name(sym::any)
        && let Some(inner) = meta.meta_item_list()
    {
        return meta_list_has_positive_test(&inner, true);
    }
    false
}

fn meta_item_mentions_test(item: &ast::MetaItemInner) -> bool {
    let Some(meta) = item.meta_item() else {
        return false;
    };
    if meta.has_name(sym::test) && meta.is_word() {
        return true;
    }
    if (meta.has_name(sym::not) || meta.has_name(sym::all) || meta.has_name(sym::any))
        && let Some(inner) = meta.meta_item_list()
    {
        return inner.iter().any(meta_item_mentions_test);
    }
    false
}

fn meta_item_has_negated_test(item: &ast::MetaItemInner) -> bool {
    let Some(meta) = item.meta_item() else {
        return false;
    };
    if meta.has_name(sym::not)
        && let Some(inner) = meta.meta_item_list()
        && inner.len() == 1
        && let Some(sub) = inner[0].meta_item()
    {
        if sub.has_name(sym::test) && sub.is_word() {
            return true;
        }
        if sub.has_name(sym::any)
            && let Some(any_inner) = sub.meta_item_list()
        {
            return any_inner.iter().any(meta_item_has_positive_test);
        }
        return false;
    }
    if meta.has_name(sym::all)
        && let Some(inner) = meta.meta_item_list()
    {
        return inner.iter().any(meta_item_has_negated_test);
    }
    if meta.has_name(sym::any)
        && let Some(inner) = meta.meta_item_list()
    {
        return !inner.is_empty() && inner.iter().all(meta_item_has_negated_test);
    }
    false
}

fn meta_item_matching_dylint_lib<'a>(
    item: &ast::MetaItemInner,
    libs: &'a [String],
) -> Option<&'a str> {
    let meta = item.meta_item()?;
    if meta.has_name(Symbol::intern("dylint_lib"))
        && let Some(val) = meta.value_str()
    {
        return libs
            .iter()
            .map(String::as_str)
            .find(|&lib| lib == val.as_str());
    }
    if (meta.has_name(sym::all) || meta.has_name(sym::any))
        && let Some(inner) = meta.meta_item_list()
    {
        return inner
            .iter()
            .find_map(|sub| meta_item_matching_dylint_lib(sub, libs));
    }
    None
}

fn meta_item_is_expect_or_allow(item: &ast::MetaItemInner) -> bool {
    let Some(meta) = item.meta_item() else {
        return false;
    };
    if meta.has_name(sym::expect) || meta.has_name(sym::allow) {
        return true;
    }
    if meta.has_name(sym::cfg_attr)
        && let Some(list) = meta.meta_item_list()
        && let Some((_cond, targets)) = list.split_first()
    {
        return targets.iter().any(meta_item_is_expect_or_allow);
    }
    false
}

pub fn ast_has_test_attr(attrs: &[ast::Attribute]) -> bool {
    attrs.iter().any(|attr| {
        attr.has_name(sym::test) || attr.path().last().is_some_and(|s| *s == sym::test)
    })
}

fn cfg_attr_positive_test(attr: &ast::Attribute) -> Option<Span> {
    (attr.has_name(sym::cfg)
        && attr
            .meta_item_list()
            .is_some_and(|list| meta_list_has_positive_test(&list, false)))
    .then_some(attr.span)
}

/// Returns `true` if `attrs` contains a `#[cfg(...)]` gate requiring `test`.
pub fn ast_has_cfg_test_gate(attrs: &[ast::Attribute]) -> bool {
    attrs.iter().any(|attr| cfg_attr_positive_test(attr).is_some())
}

/// Returns the span of a `#[cfg(test)]` or `#[cfg_attr(test, ...)]` attribute in `attrs`.
pub fn ast_has_cfg_test(attrs: &[ast::Attribute]) -> Option<Span> {
    for attr in attrs {
        if let Some(span) = cfg_attr_positive_test(attr) {
            return Some(span);
        }
        if attr.has_name(sym::cfg_attr)
            && let Some(list) = attr.meta_item_list()
            && let Some((cond, _targets)) = list.split_first()
            && meta_item_has_positive_test(cond)
        {
            return Some(attr.span);
        }
    }
    None
}

/// Returns the span of any `#[cfg(...)]` or `#[cfg_attr(...)]` attribute in `attrs` whose
/// condition references `test` (including `not(test)` and `any(test, ...)`).
pub fn ast_has_cfg_test_asymmetry(attrs: &[ast::Attribute]) -> Option<Span> {
    for attr in attrs {
        if attr.has_name(sym::cfg)
            && attr
                .meta_item_list()
                .is_some_and(|list| list.iter().any(meta_item_mentions_test))
        {
            return Some(attr.span);
        }
        if attr.has_name(sym::cfg_attr)
            && let Some(list) = attr.meta_item_list()
            && let Some((cond, _targets)) = list.split_first()
            && meta_item_mentions_test(cond)
        {
            return Some(attr.span);
        }
    }
    None
}

/// Returns `true` for `#[cfg_attr(not(test), expect|allow(...))]`.
pub fn ast_has_cfg_attr_not_test_suppression(attr: &ast::Attribute) -> bool {
    attr.has_name(sym::cfg_attr)
        && attr.meta_item_list().is_some_and(|list| {
            list.split_first().is_some_and(|(cond, targets)| {
                meta_item_has_negated_test(cond)
                    && targets.iter().any(meta_item_is_expect_or_allow)
            })
        })
}

/// Returns the matched library name for `#[cfg_attr(dylint_lib = "<lib>", expect|allow(...))]`.
pub fn ast_matching_dylint_suppression<'a>(
    attr: &ast::Attribute,
    libs: &'a [String],
) -> Option<&'a str> {
    if libs.is_empty() || !attr.has_name(sym::cfg_attr) {
        return None;
    }
    let list = attr.meta_item_list()?;
    let (cond, targets) = list.split_first()?;
    if !targets.iter().any(meta_item_is_expect_or_allow) {
        return None;
    }
    meta_item_matching_dylint_lib(cond, libs)
}

fn meta_item_is_clippy_indexing_slicing(item: &ast::MetaItemInner) -> bool {
    let Some(meta) = item.meta_item() else {
        return false;
    };
    let segs = &meta.path.segments;
    segs.len() == 2
        && segs[0].ident.name.as_str() == "clippy"
        && segs[1].ident.name.as_str() == "indexing_slicing"
}

fn meta_item_suppresses_indexing_slicing(item: &ast::MetaItemInner) -> bool {
    let Some(meta) = item.meta_item() else {
        return false;
    };
    if (meta.has_name(sym::expect) || meta.has_name(sym::allow))
        && let Some(list) = meta.meta_item_list()
    {
        return list.iter().any(meta_item_is_clippy_indexing_slicing);
    }
    if meta.has_name(sym::cfg_attr)
        && let Some(list) = meta.meta_item_list()
        && let Some((_cond, targets)) = list.split_first()
    {
        return targets.iter().any(meta_item_suppresses_indexing_slicing);
    }
    false
}

/// Returns `true` if `attr` suppresses `clippy::indexing_slicing` via `expect`/`allow`
/// (including nested inside `cfg_attr`).
pub fn ast_has_indexing_slicing_suppression(attr: &ast::Attribute) -> bool {
    if (attr.has_name(sym::expect) || attr.has_name(sym::allow))
        && let Some(list) = attr.meta_item_list()
    {
        return list.iter().any(meta_item_is_clippy_indexing_slicing);
    }
    if attr.has_name(sym::cfg_attr)
        && let Some(list) = attr.meta_item_list()
        && let Some((_cond, targets)) = list.split_first()
    {
        return targets.iter().any(meta_item_suppresses_indexing_slicing);
    }
    false
}

/// Returns `true` if `path` matches any `::`-separated prefix in `prefixes`.
pub fn matches_module_prefix(path: &[&str], prefixes: &[String]) -> bool {
    prefixes.iter().any(|allowed| {
        let allowed_segs: Vec<&str> = allowed.split("::").collect();
        path.len() >= allowed_segs.len() && path[..allowed_segs.len()] == allowed_segs[..]
    })
}

/// Returns the path segments of `def_id` (excluding crate root).
pub fn def_path_segments(cx: &LateContext<'_>, def_id: rustc_hir::def_id::DefId) -> Vec<String> {
    cx.tcx
        .def_path(def_id)
        .data
        .into_iter()
        .filter_map(|elem| match elem.data {
            rustc_hir::definitions::DefPathData::TypeNs(sym)
            | rustc_hir::definitions::DefPathData::ValueNs(sym)
            | rustc_hir::definitions::DefPathData::MacroNs(sym) => Some(sym.as_str().to_owned()),
            _ => None,
        })
        .collect()
}

/// Returns `true` if `adt_def` is the standard library type registered as diagnostic item `name`.
pub fn is_diagnostic_adt(cx: &LateContext<'_>, adt_def: AdtDef<'_>, name: Symbol) -> bool {
    cx.tcx.get_diagnostic_item(name) == Some(adt_def.did())
}
