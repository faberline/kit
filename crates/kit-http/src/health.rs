//! Health status model: a status, a named check and a list of checks.
//!
//! The types here hold data only. They do not run any check.

/// Aggregate health of a component. Ordered most- to least-healthy.
/// @spec .score/tech_design/projects/httpkit/health.md#schema
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
#[non_exhaustive]
pub enum HealthStatus {
    #[serde(rename = "healthy")]
    /// The component works as expected.
    Healthy,
    #[serde(rename = "degraded")]
    /// The component works with reduced quality.
    Degraded,
    #[serde(rename = "unhealthy")]
    /// The component does not work.
    Unhealthy,
}

/// @spec .score/tech_design/projects/httpkit/health.md#schema.as_str
impl HealthStatus {
    /// Canonical string representation (matches serde rename values).
    pub fn as_str(self) -> &'static str {
        match self {
            HealthStatus::Healthy => "healthy",
            HealthStatus::Degraded => "degraded",
            HealthStatus::Unhealthy => "unhealthy",
        }
    }
}

/// @spec .score/tech_design/projects/httpkit/health.md#schema.from_str
impl std::str::FromStr for HealthStatus {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "healthy" => Ok(HealthStatus::Healthy),
            "degraded" => Ok(HealthStatus::Degraded),
            "unhealthy" => Ok(HealthStatus::Unhealthy),
            _ => Err(format!("invalid HealthStatus: {}", s)),
        }
    }
}

use serde::{Deserialize, Serialize};

/// @spec .score/tech_design/projects/httpkit/health.md#schema
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct HealthCheck {
    /// Identifier for the check (e.g. "db", "cache").
    pub name: String,
    /// Status that the check reports.
    pub status: HealthStatus,
    /// Free-form detail shown alongside the status.
    #[serde(default)]
    pub description: Option<String>,
}

/// @spec .score/tech_design/projects/httpkit/health.md#x-constructor
impl HealthCheck {
    /// Constructor generated from `x-constructor`. Returns `Err(String)` when
    /// a validation rule fails.
    pub fn new(
        name: String,
        status: crate::health::HealthStatus,
        description: Option<String>,
    ) -> Result<Self, String> {
        Ok(Self {
            name,
            status,
            description,
        })
    }
}

/// @spec .score/tech_design/projects/httpkit/health.md#schema
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct HealthManager {
    /// Registered checks, aggregated by `aggregate_status()` (lowest-health wins).
    pub checks: Vec<HealthCheck>,
}

/// @spec .score/tech_design/projects/httpkit/health.md#x-constructor
impl HealthManager {
    /// Constructor generated from `x-constructor`. Returns `Err(String)` when
    /// a validation rule fails.
    pub fn new(checks: Vec<crate::health::HealthCheck>) -> Result<Self, String> {
        Ok(Self { checks })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::str::FromStr;

    #[test]
    fn test_health_status_as_str_values() {
        assert_eq!(HealthStatus::Healthy.as_str(), "healthy");
        assert_eq!(HealthStatus::Degraded.as_str(), "degraded");
        assert_eq!(HealthStatus::Unhealthy.as_str(), "unhealthy");
    }

    #[test]
    fn test_health_status_from_str_roundtrip_and_error() {
        for status in [
            HealthStatus::Healthy,
            HealthStatus::Degraded,
            HealthStatus::Unhealthy,
        ] {
            assert_eq!(HealthStatus::from_str(status.as_str()), Ok(status));
        }
        assert_eq!(
            HealthStatus::from_str("broken"),
            Err("invalid HealthStatus: broken".to_string())
        );
    }

    #[test]
    fn test_health_status_serde_matches_as_str() {
        let json = serde_json::to_string(&HealthStatus::Degraded).unwrap();
        assert_eq!(json, "\"degraded\"");
    }

    #[test]
    fn test_health_check_new_keeps_fields() {
        let check = HealthCheck::new(
            "db".to_string(),
            HealthStatus::Degraded,
            Some("slow".into()),
        )
        .unwrap();
        assert_eq!(check.name, "db");
        assert_eq!(check.status, HealthStatus::Degraded);
        assert_eq!(check.description.as_deref(), Some("slow"));
    }

    #[test]
    fn test_health_manager_new_keeps_checks_in_order() {
        let a = HealthCheck::new("a".to_string(), HealthStatus::Healthy, None).unwrap();
        let b = HealthCheck::new("b".to_string(), HealthStatus::Unhealthy, None).unwrap();
        let manager = HealthManager::new(vec![a.clone(), b.clone()]).unwrap();
        assert_eq!(manager.checks, vec![a, b]);
    }
}
