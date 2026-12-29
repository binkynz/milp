use rustc_ast as ast;
use rustc_ast::visit::{self, Visitor};
use rustc_lint::{EarlyContext, EarlyLintPass, LintContext};
use rustc_lint_defs::{declare_lint, impl_lint_pass};
use rustc_span::Span;
use serde::Deserialize;

use crate::util::{
    ast_has_cfg_attr_not_test_suppression, ast_has_cfg_test, ast_has_cfg_test_asymmetry,
    ast_has_cfg_test_gate, ast_has_indexing_slicing_suppression, ast_has_test_attr,
    ast_matching_dylint_suppression, emit_ast_lint, matches_module_prefix,
};

declare_lint! {
    /// Rejects `#[cfg(test)]` (and `#[cfg_attr(test|not(test), ...)]`) on production types or logic.
    pub CFG_TEST_IN_PROD,
    Deny,
    "`#[cfg(test)]` on struct field, enum variant, or statement/expression in production code"
}

declare_lint! {
    /// Rejects `#[cfg_attr(dylint_lib = "<lib>", expect|allow(...))]` suppressions for configured
    /// Dylint libraries.
    pub FORBID_DYLINT_SUPPRESSION,
    Deny,
    "`#[cfg_attr(dylint_lib = ..., expect|allow(...))]` suppresses a configured lint library"
}

declare_lint! {
    /// Rejects `pub(in ...)` restricted visibility syntax in favor of `pub(crate)`/`pub(super)`/`pub(self)`.
    pub RESTRICTED_PUB_IN_PATH,
    Deny,
    "`pub(in ...)` restricted visibility path leaks module hierarchy"
}

declare_lint! {
    /// Rejects `#[expect/allow(clippy::indexing_slicing)]` outside test code and configured modules.
    pub INDEXING_SLICING_ALLOWLIST,
    Deny,
    "`clippy::indexing_slicing` suppressed outside allowlisted kernel modules"
}

const TYPE_HELP: &str = "keep production types identical in test and non-test profiles";
const LOGIC_HELP: &str = "move test-only logic into a `#[cfg(test)] mod` or `#[cfg(test)] fn`";
const NOT_TEST_HELP: &str =
    "fix the warning or dead code in production instead of suppressing it under `cfg_attr(not(test), ...)`";
const VIS_HELP: &str =
    "use `pub(crate)`, `pub(super)`, `pub(self)`, or private visibility by restructuring module boundaries";

#[derive(Default, Deserialize)]
#[serde(default)]
struct Config {
    unsuppressable_dylint_libs: Vec<String>,
}

#[derive(Default, Deserialize)]
#[serde(default)]
struct IndexingConfig {
    allowed_modules: Vec<String>,
}

pub struct TestIsolation {
    unsuppressable_dylint_libs: Vec<String>,
    indexing_allowed_modules: Vec<String>,
}

impl TestIsolation {
    pub fn from_config() -> Self {
        let config = dylint_linting::config_or_default::<Config>("test_isolation");
        let indexing =
            dylint_linting::config_or_default::<IndexingConfig>("indexing_slicing_allowlist");
        Self {
            unsuppressable_dylint_libs: config.unsuppressable_dylint_libs,
            indexing_allowed_modules: indexing.allowed_modules,
        }
    }
}

impl_lint_pass!(TestIsolation => [
    CFG_TEST_IN_PROD,
    FORBID_DYLINT_SUPPRESSION,
    RESTRICTED_PUB_IN_PATH,
    INDEXING_SLICING_ALLOWLIST,
]);

struct TestIsolationWalker<'a, 'cx> {
    cx: &'a EarlyContext<'cx>,
    unsuppressable_dylint_libs: &'a [String],
    indexing_allowed_modules: &'a [String],
    mod_path: Vec<String>,
    is_test_crate: bool,
    in_test_mod: bool,
    in_test_fn: bool,
}

impl TestIsolationWalker<'_, '_> {
    fn is_in_indexing_allowed_module(&self) -> bool {
        let refs: Vec<&str> = self.mod_path.iter().map(String::as_str).collect();
        matches_module_prefix(&refs, self.indexing_allowed_modules)
    }

    fn check_visibility(&self, vis: &ast::Visibility) {
        if self.in_test_mod || self.in_test_fn || vis.span.from_expansion() {
            return;
        }
        if matches!(
            vis.kind,
            ast::VisibilityKind::Restricted {
                shorthand: false,
                ..
            }
        ) {
            emit_ast_lint(
                self.cx,
                RESTRICTED_PUB_IN_PATH,
                vis.span,
                "`pub(in ...)` visibility restriction is not allowed",
                Some(VIS_HELP.into()),
            );
        }
    }

    /// Reports a `#[cfg(test)]` or `#[cfg_attr(test, ...)]` in `attrs` unless macro-generated.
    fn report(&self, attrs: &[ast::Attribute], node_span: Span, message: &str, help: &str) {
        if let Some(attr_span) = ast_has_cfg_test(attrs)
            && !attr_span.from_expansion()
            && !node_span.from_expansion()
        {
            emit_ast_lint(
                self.cx,
                CFG_TEST_IN_PROD,
                attr_span,
                message,
                Some(help.into()),
            );
        }
    }

    /// Reports any `#[cfg]`/`#[cfg_attr]` referencing `test` on a production type field/variant.
    fn report_type_asymmetry(
        &self,
        attrs: &[ast::Attribute],
        node_span: Span,
        message: &str,
        help: &str,
    ) {
        if let Some(attr_span) = ast_has_cfg_test_asymmetry(attrs)
            && !attr_span.from_expansion()
            && !node_span.from_expansion()
        {
            emit_ast_lint(
                self.cx,
                CFG_TEST_IN_PROD,
                attr_span,
                message,
                Some(help.into()),
            );
        }
    }

    fn check_struct_fields(&self, fields: &[ast::FieldDef]) {
        if self.in_test_mod {
            return;
        }
        for field in fields {
            self.report_type_asymmetry(
                &field.attrs,
                field.span,
                "`#[cfg]`/`#[cfg_attr]` referencing `test` is not allowed on a production struct field",
                TYPE_HELP,
            );
        }
    }

    fn visit_item_inner(&mut self, item: &ast::Item) {
        let prev_mod = self.in_test_mod;
        let prev_fn = self.in_test_fn;
        let mut pushed_mod = false;

        match &item.kind {
            ast::ItemKind::Mod(_, ident, _) => {
                if ast_has_cfg_test_gate(&item.attrs) {
                    self.in_test_mod = true;
                }
                self.mod_path.push(ident.name.as_str().to_owned());
                pushed_mod = true;
            }
            ast::ItemKind::Fn(..) => {
                if ast_has_cfg_test_gate(&item.attrs) || ast_has_test_attr(&item.attrs) {
                    self.in_test_fn = true;
                }
            }
            ast::ItemKind::Struct(_, _, vd) | ast::ItemKind::Union(_, _, vd) => {
                if ast_has_cfg_test_gate(&item.attrs) {
                    self.in_test_mod = true;
                } else {
                    self.check_struct_fields(vd.fields());
                }
            }
            ast::ItemKind::Enum(_, _, enum_def) => {
                if ast_has_cfg_test_gate(&item.attrs) {
                    self.in_test_mod = true;
                } else if !self.in_test_mod {
                    for variant in &enum_def.variants {
                        self.report_type_asymmetry(
                            &variant.attrs,
                            variant.span,
                            "`#[cfg]`/`#[cfg_attr]` referencing `test` is not allowed on a production enum variant",
                            TYPE_HELP,
                        );
                        self.check_struct_fields(variant.data.fields());
                    }
                }
            }
            _ => {}
        }
        self.check_visibility(&item.vis);
        visit::walk_item(self, item);

        if pushed_mod {
            self.mod_path.pop();
        }
        self.in_test_mod = prev_mod;
        self.in_test_fn = prev_fn;
    }
}

impl<'ast> Visitor<'ast> for TestIsolationWalker<'_, '_> {
    fn visit_attribute(&mut self, attr: &'ast ast::Attribute) {
        if !attr.span.from_expansion() {
            if let Some(lib) =
                ast_matching_dylint_suppression(attr, self.unsuppressable_dylint_libs)
            {
                emit_ast_lint(
                    self.cx,
                    FORBID_DYLINT_SUPPRESSION,
                    attr.span,
                    format!("`#[cfg_attr(dylint_lib = \"{lib}\", ...)]` lint suppression is not allowed"),
                    Some(format!(
                        "fix the underlying structural violation instead of suppressing `{lib}`"
                    )),
                );
            } else if !self.in_test_mod && !self.in_test_fn {
                if ast_has_cfg_attr_not_test_suppression(attr) {
                    emit_ast_lint(
                        self.cx,
                        CFG_TEST_IN_PROD,
                        attr.span,
                        "`#[cfg_attr(not(test), expect|allow(...))]` is not allowed in production code",
                        Some(NOT_TEST_HELP.into()),
                    );
                } else if !self.is_test_crate
                    && ast_has_indexing_slicing_suppression(attr)
                    && !self.is_in_indexing_allowed_module()
                {
                    emit_ast_lint(
                        self.cx,
                        INDEXING_SLICING_ALLOWLIST,
                        attr.span,
                        "`clippy::indexing_slicing` may only be suppressed inside allowlisted kernel modules",
                        Some(
                            "use checked `.get()`/`.get_mut()` or move tight verified loops into an allowlisted module".into(),
                        ),
                    );
                }
            }
        }
        visit::walk_attribute(self, attr);
    }

    fn visit_item(&mut self, item: &'ast ast::Item) {
        self.visit_item_inner(item);
    }

    fn visit_assoc_item(&mut self, item: &'ast ast::AssocItem, ctxt: ast::visit::AssocCtxt) {
        let prev_fn = self.in_test_fn;
        if matches!(item.kind, ast::AssocItemKind::Fn(..))
            && (ast_has_cfg_test_gate(&item.attrs) || ast_has_test_attr(&item.attrs))
        {
            self.in_test_fn = true;
        }
        self.check_visibility(&item.vis);
        visit::walk_assoc_item(self, item, ctxt);
        self.in_test_fn = prev_fn;
    }

    fn visit_field_def(&mut self, field: &'ast ast::FieldDef) {
        self.check_visibility(&field.vis);
        visit::walk_field_def(self, field);
    }

    fn visit_stmt(&mut self, stmt: &'ast ast::Stmt) {
        if !self.in_test_mod && !self.in_test_fn {
            let attrs: &[ast::Attribute] = match &stmt.kind {
                ast::StmtKind::Let(local) => &local.attrs,
                ast::StmtKind::MacCall(mac_stmt) => &mac_stmt.attrs,
                _ => &[],
            };
            self.report(
                attrs,
                stmt.span,
                "`#[cfg(test)]` is not allowed on a statement inside a non-test function",
                LOGIC_HELP,
            );
        }
        visit::walk_stmt(self, stmt);
    }

    fn visit_expr(&mut self, expr: &'ast ast::Expr) {
        if !self.in_test_mod && !self.in_test_fn {
            self.report(
                &expr.attrs,
                expr.span,
                "`#[cfg(test)]` is not allowed on an expression inside a non-test function",
                LOGIC_HELP,
            );
        }
        visit::walk_expr(self, expr);
    }
}

impl EarlyLintPass for TestIsolation {
    fn check_crate(&mut self, cx: &EarlyContext<'_>, krate: &ast::Crate) {
        let mut mod_path = Vec::new();
        if let Some(name) = &cx.sess().opts.crate_name {
            mod_path.push(name.clone());
        }
        let mut walker = TestIsolationWalker {
            cx,
            unsuppressable_dylint_libs: &self.unsuppressable_dylint_libs,
            indexing_allowed_modules: &self.indexing_allowed_modules,
            mod_path,
            is_test_crate: cx.sess().opts.test,
            in_test_mod: false,
            in_test_fn: false,
        };
        visit::walk_crate(&mut walker, krate);
    }
}
