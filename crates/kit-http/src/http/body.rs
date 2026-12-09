//! Request body model — tagged union covering all wire representations.

/// A single field in a multipart form upload.
#[derive(Debug, Clone)]
#[non_exhaustive]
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

impl MultipartField {
    /// Create a field with a name and its data. It has no file name and no
    /// MIME type.
    pub fn new(name: impl Into<String>, data: Vec<u8>) -> Self {
        Self {
            name: name.into(),
            filename: None,
            mime_type: None,
            data,
        }
    }

    /// Set the file name of the upload.
    pub fn with_filename(mut self, filename: impl Into<String>) -> Self {
        self.filename = Some(filename.into());
        self
    }

    /// Set the MIME type of the data.
    pub fn with_mime_type(mut self, mime_type: impl Into<String>) -> Self {
        self.mime_type = Some(mime_type.into());
        self
    }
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
