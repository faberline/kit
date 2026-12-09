//! # frame
//!
//! DataFrame and Series (Pandas-like).

#![deny(missing_docs)]

pub mod frame;

// Re-export commonly used types
pub use frame::{Column, DataFrame, Series};
