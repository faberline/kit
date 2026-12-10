# kit-http

Rust HTTP toolkit: a server-side route/app model (`App`, `Router`, OpenAPI document
generation) and an async HTTP client (`HttpClient`, `RequestBuilder`, and a middleware trait and chain that you run with `MiddlewareChain::execute`; `HttpClient` does not run a chain by itself).
Used by the `agent` crate for provider and integration calls.

```bash
cargo test -p kit-http
```
