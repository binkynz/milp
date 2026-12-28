use rustc_ast as ast;
use rustc_attr_ir::{Attribute, AttributeKind, CfgEntry};
use rustc_hir::HirId;
use rustc_lint::{EarlyContext, LateContext, Lint, LintContext};
use rustc_middle::ty::AdtDef;
use rustc_span::{Span, Symbol, sym};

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

pub fn ast_has_test_attr(attrs: &[ast::Attribute]) -> bool {
    attrs.iter().any(|attr| {
        attr.has_name(sym::test) || attr.path().last().is_some_and(|s| *s == sym::test)
    })
}

pub fn ast_has_cfg_test(attrs: &[ast::Attribute]) -> Option<Span> {
    for attr in attrs {
        if attr.has_name(sym::cfg)
            && attr
                .meta_item_list()
                .is_some_and(|list| meta_list_has_positive_test(&list, false))
        {
            return Some(attr.span);
        }
    }
    None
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
