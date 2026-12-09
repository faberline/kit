//! Request body model — tagged union covering all wire representations.

/// A single field in a multipart form upload.
#[derive(Debug, Clone)]
pub struct MultipartField {
    /// Form field name.
    pub name: String,
    /// File name reported for the upload, if any.
    pub filename: Option<String>,
    /// MIME type of the data, if known.
    pub mime_type: Option<String>,
    /// Raw content of the field.
    pub data: Vec<u8>,
}

/// Body of an HTTP request.
///
/// The builder helpers on [`crate::http::Request`] (`.json`, `.form`,
/// `.multipart`, `.bytes`, `.text`) populate this and also set
/// `Content-Type` where appropriate.
#[derive(Debug, Clone, Default)]
#[non_exhaustive]
pub enum RequestBody {
    #[default]
    /// No body.
    None,
    /// A JSON value.
    Json(serde_json::Value),
    /// URL-encoded form pairs.
    Form(std::collections::HashMap<String, String>),
    /// Multipart form fields.
    Multipart(Vec<MultipartField>),
    /// Raw bytes.
    Bytes(Vec<u8>),
    /// Plain text.
    Text(String),
}
