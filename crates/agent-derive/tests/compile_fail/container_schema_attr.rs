// `#[schema(...)]` applies only to fields, not to the struct.
use agent::AgentSchema;

#[derive(AgentSchema)]
#[schema(description = "A person", bogus_key = 1)]
struct Person {
    name: String,
}

fn main() {}
