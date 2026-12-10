// A struct cannot hold a field of its own type: the schema has no `$ref`.
use agent::AgentSchema;

#[derive(AgentSchema)]
struct Tree {
    name: String,
    children: Vec<Tree>,
}

fn main() {}
