//! Authentication carried on the request side.

/// Authentication that a request carries.
///
/// The default is [`Auth::None`].
#[derive(Debug, Clone, Default)]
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
