// `#[derive(AgentTool)]` needs a `#[tool(...)]` attribute on the struct.
use agent_derive::AgentTool;

#[derive(AgentTool)]
struct NoAttr {
    a: i32,
}

fn main() {}
