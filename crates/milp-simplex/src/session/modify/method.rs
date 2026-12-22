//! Scoped override of a session's simplex method.

use std::ops;

use crate::policy;
use crate::session;

/// Exclusive access to a [`session::Session`] under another [`policy::Method`].
///
/// Dropping the guard gives the session back the method it had, however the work in between ended.
/// The basis and the iterate stay where that work left them.
#[must_use = "the session takes its own method back as soon as the guard is dropped"]
#[derive(Debug)]
pub struct MethodGuard<'s> {
    session: &'s mut session::Session,
    configured: policy::Method,
}

impl session::Session {
    /// Runs the session under `method` until the returned [`MethodGuard`] is dropped.
    ///
    /// Switches as [`Self::set_method`] does, and fails with the session unchanged where that
    /// fails; the method already configured needs no switch.
    pub fn with_method(
        &mut self,
        method: policy::Method,
    ) -> Result<MethodGuard<'_>, session::InvariantError> {
        let configured = self.spec.settings.dispatch.method;
        if method != configured {
            self.set_method(method)?;
        }
        Ok(MethodGuard {
            session: self,
            configured,
        })
    }
}

impl ops::Deref for MethodGuard<'_> {
    type Target = session::Session;

    fn deref(&self) -> &session::Session {
        self.session
    }
}

impl ops::DerefMut for MethodGuard<'_> {
    fn deref_mut(&mut self) -> &mut session::Session {
        self.session
    }
}

impl Drop for MethodGuard<'_> {
    // Not `set_method`, which can fail and may move a cold iterate.
    fn drop(&mut self) {
        self.session.spec.settings.dispatch.method = self.configured;
    }
}
