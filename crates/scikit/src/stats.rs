//! Statistical functions module (scipy.stats equivalent).
//!
//! Provides probability distributions, hypothesis testing, and descriptive statistics.

mod descriptive;
mod distributions;
mod hypothesis;

pub use descriptive::*;
#[cfg(feature = "ts")]
pub(crate) use descriptive::{add_exact, mean_of, mean_of_sum};
pub use distributions::*;
pub use hypothesis::*;
