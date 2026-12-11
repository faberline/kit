# agent-derive

Proc-macro derive for agent::Schema (pydantic-style typed I/O).

`#[derive(AgentTool)]` and `#[derive(AgentOutput)]` generate code that names `::serde_json`. A crate that uses them needs `serde` and `serde_json` as direct dependencies.

Part of [kit](https://github.com/faberline/kit). Experimental.

License: MIT.
