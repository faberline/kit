//! An `Endpoint` that comes from serde or from a field write can hold a method,
//! a path or a parameter location that `Endpoint::new` would have normalized.
//! Preflight and OpenAPI must treat it as the normalized value.

use kit_http::app::{App, Endpoint, RouteParameter};
use serde_json::{json, Value};
use std::collections::HashMap;

fn raw_endpoint() -> Endpoint {
    serde_json::from_value(json!({
        "method": " get ",
        "path": "items",
        "handler_name": null,
        "dependency_keys": [],
        "parameters": [{
            "name": "x-key",
            "location": "Header",
            "required": true
        }],
        "request_model": null,
        "request_schema": null,
        "response_model": null,
        "response_schema": null,
        "status_code": 200
    }))
    .expect("endpoint should deserialize")
}

fn preflight_with_header(app: &App) -> Value {
    serde_json::from_str(&app.preflight_request_json_with_context(
        "GET",
        "/items",
        Value::Null,
        HashMap::new(),
        HashMap::new(),
        HashMap::from([("x-key".to_string(), "v".to_string())]),
    ))
    .expect("report should parse")
}

#[test]
fn preflight_matches_an_endpoint_with_unnormalized_method_and_path() {
    let mut app = App::new(HashMap::new());
    app.add_endpoint(raw_endpoint());
    let report = preflight_with_header(&app);
    assert_eq!(report["matched"], true, "{report}");
    assert_eq!(report["status_code"], 200, "{report}");
    assert_eq!(report["method"], "GET");
    assert_eq!(report["path"], "/items");
}

#[test]
fn a_header_parameter_with_upper_case_location_is_read_from_headers() {
    let mut endpoint = Endpoint::new("GET", "/items");
    let mut parameter = RouteParameter::header("x-key");
    parameter.location = "Header".to_string();
    endpoint.parameters.push(parameter);
    let mut app = App::new(HashMap::new());
    app.add_endpoint(endpoint);
    let report = preflight_with_header(&app);
    assert_eq!(report["status_code"], 200, "{report}");
}

#[test]
fn openapi_normalizes_method_path_and_location_of_an_unnormalized_endpoint() {
    let mut app = App::new(HashMap::new());
    app.add_endpoint(raw_endpoint());
    let doc: Value = serde_json::from_str(&app.openapi_json()).expect("openapi should parse");
    let operation = &doc["paths"]["/items"]["get"];
    assert!(operation.is_object(), "{doc}");
    assert_eq!(operation["parameters"][0]["in"], "header");
}
