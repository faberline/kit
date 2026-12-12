# kit-core

Small Rust support crate: one error type, error sanitizing and HTTP scalar types. `kit-http` uses the HTTP types. The other kit crates have their own error types. `KitError` and the sanitizer are for applications.

- `KitError` and `Result`: a general error type and its result alias. `is_retryable` and `is_constraint_violation` classify an error.
- `sanitize_error`, `sanitize_error_message`, `categorize_error` and `ErrorCategory`: remove MongoDB connection strings (`mongodb://`, `mongodb+srv://`), the user info of URLs with any scheme, IPv4 and IPv6 addresses, `password`, `passwd`, `pwd`, `secret`, `token` and `api_key` values, bearer tokens and `Authorization:` header values from an error text before logging. kit-http `sanitize_error_message` uses the same rules for credentials and secrets.
- `HttpMethod`, `HttpStatus`, `HttpRequestLike` and `HttpResponseLike`: HTTP method and status types, and the request and response traits that `kit-http` uses.

## Example

```rust
use kit_core::{sanitize_error, HttpMethod};

let text = sanitize_error("connect failed: password=hunter2", false);
assert_eq!(text, "connect failed: [PASSWORD_REDACTED]=[REDACTED]");
let _method = HttpMethod::Get;
```

## Test

```bash
cargo test -p faberline-kit-core
```
