// `#[serde(flatten)]` changes the JSON shape. The schema cannot show it.
use agent::AgentSchema;
use serde::Deserialize;

#[derive(AgentSchema, Deserialize)]
struct Inner {
    city: String,
}

#[derive(AgentSchema, Deserialize)]
struct Outer {
    #[serde(flatten)]
    inner: Inner,
}

fn main() {}
