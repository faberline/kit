//! # arraykit
//!
//! N-dimensional arrays (inspired by NumPy).

#![deny(missing_docs)]

pub mod array;

// Re-export commonly used types
pub use array::{DType, NdArray, Shape};
