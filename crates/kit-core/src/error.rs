//! Error types for kit

use thiserror::Error;

/// Result type alias for kit operations. The error type is [`KitError`].
pub type Result<T> = std::result::Result<T, KitError>;

/// A general error type for applications and services that use kit-core.
///
/// The other kit crates have their own error types.
///
/// Each variant holds a message string. Use [`KitError::is_retryable`] and
/// [`KitError::is_constraint_violation`] to sort an error by how to handle it.
///
/// # Examples
///
/// ```
/// use kit_core::KitError;
///
/// let err = KitError::Deadlock("deadlock detected".to_string());
/// assert!(err.is_retryable());
/// assert_eq!(err.to_string(), "Deadlock detected: deadlock detected");
/// ```
#[derive(Error, Debug, Clone)]
#[non_exhaustive]
pub enum KitError {
    /// A MongoDB operation failed.
    #[error("MongoDB error: {0}")]
    MongoDB(String),

    /// A database operation failed.
    #[error("Database error: {0}")]
    Database(String),

    /// Converting a value to a stored or wire format failed.
    #[error("Serialization error: {0}")]
    Serialization(String),

    /// Reading a value from a stored or wire format failed.
    #[error("Deserialization error: {0}")]
    Deserialization(String),

    /// Opening or keeping a connection failed.
    #[error("Connection error: {0}")]
    Connection(String),

    /// A query is invalid or failed.
    #[error("Query error: {0}")]
    Query(String),

    /// A value failed validation.
    #[error("Validation error: {0}")]
    Validation(String),

    /// An internal error. The state of the program is not as expected.
    #[error("Internal error: {0}")]
    Internal(String),

    // PostgreSQL-specific error types for better error handling
    /// Unique constraint violation (SQLSTATE 23505)
    #[error("Conflict: {0}")]
    Conflict(String),

    /// Foreign key constraint violation (SQLSTATE 23503, 23502)
    #[error("Foreign key constraint violation: {0}")]
    ForeignKey(String),

    /// Deadlock detected (SQLSTATE 40P01) - retryable
    #[error("Deadlock detected: {0}")]
    Deadlock(String),

    /// Connection timeout - retryable
    #[error("Timeout: {0}")]
    Timeout(String),

    /// Transient error that may succeed on retry
    #[error("Transient error: {0}")]
    Transient(String),
}

impl KitError {
    /// Returns true if this error is potentially retryable.
    ///
    /// Only `Deadlock`, `Timeout` and `Transient` are retryable.
    ///
    /// # Examples
    ///
    /// ```
    /// use kit_core::KitError;
    ///
    /// assert!(KitError::Timeout("slow".into()).is_retryable());
    /// assert!(!KitError::Query("bad".into()).is_retryable());
    /// ```
    pub fn is_retryable(&self) -> bool {
        matches!(
            self,
            KitError::Deadlock(_) | KitError::Timeout(_) | KitError::Transient(_)
        )
    }

    /// Returns true if this is a constraint violation error.
    ///
    /// Only `Conflict` and `ForeignKey` are constraint violations.
    pub fn is_constraint_violation(&self) -> bool {
        matches!(self, KitError::Conflict(_) | KitError::ForeignKey(_))
    }
}

/// A JSON error that comes from reading text (bad syntax, early end or a wrong shape) becomes
/// `Deserialization`. An I/O failure becomes `Serialization`. serde_json reports a value that it
/// cannot write (for example a map with a non-string key) as a data error, so that case also
/// becomes `Deserialization`.
impl From<serde_json::Error> for KitError {
    fn from(err: serde_json::Error) -> Self {
        use serde_json::error::Category;
        match err.classify() {
            Category::Syntax | Category::Eof | Category::Data => {
                KitError::Deserialization(err.to_string())
            }
            Category::Io => KitError::Serialization(err.to_string()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_error_display_mongodb() {
        let err = KitError::MongoDB("connection refused".to_string());
        assert_eq!(err.to_string(), "MongoDB error: connection refused");
    }

    #[test]
    fn test_error_display_database() {
        let err = KitError::Database("invalid query".to_string());
        assert_eq!(err.to_string(), "Database error: invalid query");
    }

    #[test]
    fn test_error_display_serialization() {
        let err = KitError::Serialization("invalid JSON".to_string());
        assert_eq!(err.to_string(), "Serialization error: invalid JSON");
    }

    #[test]
    fn test_error_display_deserialization() {
        let err = KitError::Deserialization("missing field".to_string());
        assert_eq!(err.to_string(), "Deserialization error: missing field");
    }

    #[test]
    fn test_error_display_connection() {
        let err = KitError::Connection("timeout".to_string());
        assert_eq!(err.to_string(), "Connection error: timeout");
    }

    #[test]
    fn test_error_display_query() {
        let err = KitError::Query("invalid operator".to_string());
        assert_eq!(err.to_string(), "Query error: invalid operator");
    }

    #[test]
    fn test_error_display_validation() {
        let err = KitError::Validation("field required".to_string());
        assert_eq!(err.to_string(), "Validation error: field required");
    }

    #[test]
    fn test_error_display_internal() {
        let err = KitError::Internal("unexpected state".to_string());
        assert_eq!(err.to_string(), "Internal error: unexpected state");
    }

    #[test]
    fn test_from_serde_json_error() {
        let json_err = serde_json::from_str::<String>("invalid").unwrap_err();
        let err: KitError = json_err.into();
        assert!(matches!(err, KitError::Deserialization(_)));
        let eof: KitError = serde_json::from_str::<u32>("").unwrap_err().into();
        assert!(matches!(eof, KitError::Deserialization(_)));
        let data: KitError = serde_json::from_str::<u32>("\"x\"").unwrap_err().into();
        assert!(matches!(data, KitError::Deserialization(_)));
    }

    #[test]
    fn test_from_serde_json_write_error_is_serialization() {
        struct Failing;
        impl std::io::Write for Failing {
            fn write(&mut self, _: &[u8]) -> std::io::Result<usize> {
                Err(std::io::Error::other("disk full"))
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }
        std::io::Write::flush(&mut Failing).unwrap();
        let err: KitError = serde_json::to_writer(Failing, &1u8).unwrap_err().into();
        assert!(matches!(err, KitError::Serialization(_)), "{err:?}");
    }

    #[test]
    #[allow(clippy::unnecessary_literal_unwrap)] // Testing Result type alias
    fn test_result_type_ok() {
        let result: Result<i32> = Ok(42);
        assert_eq!(result.unwrap(), 42);
    }

    #[test]
    fn test_result_type_err() {
        let result: Result<i32> = Err(KitError::Query("failed".to_string()));
        assert!(result.is_err());
    }

    #[test]
    fn test_error_display_conflict() {
        let err = KitError::Conflict("duplicate key value".to_string());
        assert_eq!(err.to_string(), "Conflict: duplicate key value");
    }

    #[test]
    fn test_error_display_foreign_key() {
        let err = KitError::ForeignKey("violates foreign key constraint".to_string());
        assert_eq!(
            err.to_string(),
            "Foreign key constraint violation: violates foreign key constraint"
        );
    }

    #[test]
    fn test_error_display_deadlock() {
        let err = KitError::Deadlock("deadlock detected".to_string());
        assert_eq!(err.to_string(), "Deadlock detected: deadlock detected");
    }

    #[test]
    fn test_error_display_timeout() {
        let err = KitError::Timeout("connection timed out".to_string());
        assert_eq!(err.to_string(), "Timeout: connection timed out");
    }

    #[test]
    fn test_error_display_transient() {
        let err = KitError::Transient("serialization failure".to_string());
        assert_eq!(err.to_string(), "Transient error: serialization failure");
    }

    #[test]
    fn test_is_retryable() {
        assert!(KitError::Deadlock("test".to_string()).is_retryable());
        assert!(KitError::Timeout("test".to_string()).is_retryable());
        assert!(KitError::Transient("test".to_string()).is_retryable());
        assert!(!KitError::Conflict("test".to_string()).is_retryable());
        assert!(!KitError::ForeignKey("test".to_string()).is_retryable());
        assert!(!KitError::Query("test".to_string()).is_retryable());
    }

    #[test]
    fn test_is_constraint_violation() {
        assert!(KitError::Conflict("test".to_string()).is_constraint_violation());
        assert!(KitError::ForeignKey("test".to_string()).is_constraint_violation());
        assert!(!KitError::Deadlock("test".to_string()).is_constraint_violation());
        assert!(!KitError::Query("test".to_string()).is_constraint_violation());
    }
}
