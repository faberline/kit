// `#[tool(...)]` does not apply to an output type.
use agent::AgentSchema;
use agent_derive::{AgentOutput, AgentTool};
use serde::Deserialize;

#[derive(AgentSchema, AgentOutput, AgentTool, Deserialize)]
#[tool(name = "n", description = "d")]
struct WithTool {
    a: i32,
}

fn main() {}
