//! Authentication carried on the request side.

/// Authentication that a request carries.
///
/// The default is [`Auth::None`].
#[derive(Clone, Default)]
#[non_exhaustive]
pub enum Auth {
    #[default]
    /// No authentication.
    None,
    /// HTTP Basic authentication.
    Basic {
        /// User name.
        username: String,
        /// Password.
        password: String,
    },
    /// Bearer token authentication. The value is the token.
    Bearer(String),
}

/// Prints the variant. The password and the token print as `[REDACTED]`.
impl std::fmt::Debug for Auth {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        use crate::redact::REDACTED;
        match self {
            Auth::None => f.write_str("None"),
            Auth::Basic { username, .. } => f
                .debug_struct("Basic")
                .field("username", username)
                .field("password", &REDACTED)
                .finish(),
            Auth::Bearer(_) => f.debug_tuple("Bearer").field(&REDACTED).finish(),
        }
    }
}
