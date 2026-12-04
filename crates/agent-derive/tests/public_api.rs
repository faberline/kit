//! Root public surface check for agent-derive. Fails to compile if a derive is removed,
//! and checks the output of each derive.

use agent::{AgentError, AgentSchema};
use agent_derive::{AgentOutput, AgentTool};
use serde::{Deserialize, Serialize};

#[derive(AgentSchema)]
#[allow(dead_code)]
struct PublicSchema {
    name: String,
    age: i64,
}

#[derive(AgentSchema, AgentTool, Deserialize, Serialize, Debug)]
#[tool(name = "public_lookup", description = "Public API check")]
#[allow(dead_code)]
struct PublicTool {
    #[schema(description = "A query")]
    query: String,
}

#[derive(AgentSchema, AgentOutput, Deserialize, Debug, PartialEq)]
#[allow(dead_code)]
struct PublicOutput {
    city: String,
    temp_c: i32,
}

#[test]
fn agent_schema_derive_exists() {
    let js = PublicSchema::schema().to_json_schema();
    assert_eq!(js["type"], "object");
    assert_eq!(js["properties"]["name"]["type"], "string");
}

#[test]
fn agent_tool_derive_exists() {
    assert_eq!(PublicTool::TOOL_NAME, "public_lookup");
    assert_eq!(PublicTool::TOOL_DESCRIPTION, "Public API check");
    assert_eq!(PublicTool::tool_parameters_json()["type"], "object");
}

#[test]
fn agent_output_derive_exists() {
    let out = PublicOutput::parse_response(r#"{"city":"Taipei","temp_c":24}"#).unwrap();
    assert_eq!(
        out,
        PublicOutput {
            city: "Taipei".into(),
            temp_c: 24
        }
    );
}

#[test]
fn agent_output_derive_rejects_non_json() {
    let err = PublicOutput::parse_response("not json").unwrap_err();
    assert!(
        matches!(err, AgentError::MalformedLLMResponse(_)),
        "expected MalformedLLMResponse, got {err:?}"
    );
}
