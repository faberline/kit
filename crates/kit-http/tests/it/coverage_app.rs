use kit_http::app::{
    App, BackgroundTask, BackgroundTasks, CORSMiddleware, Endpoint, Middleware, Parameter,
    ParameterKind, RequestContext, Route, RouteParameter, Router, StaticFiles, StreamingResponse,
};
use serde::{de::DeserializeOwned, Serialize};
use serde_json::{json, Value};
use std::collections::HashMap;

fn map(pairs: &[(&str, &str)]) -> HashMap<String, String> {
    pairs
        .iter()
        .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
        .collect()
}

fn openapi(app: &App) -> Value {
    serde_json::from_str(&app.openapi_json()).expect("openapi should parse")
}

fn report(
    app: &App,
    method: &str,
    path: &str,
    body: Value,
    dependencies: HashMap<String, String>,
    query: HashMap<String, String>,
    headers: HashMap<String, String>,
) -> Value {
    serde_json::from_str(&app.preflight_request_json_with_context(
        method,
        path,
        body,
        dependencies,
        query,
        headers,
    ))
    .expect("report should parse")
}

fn roundtrip<T>(value: &T, type_name: &str)
where
    T: Clone + PartialEq + std::fmt::Debug + Serialize + DeserializeOwned,
{
    assert_eq!(&value.clone(), value);
    assert!(format!("{value:?}").contains(type_name));
    let text = serde_json::to_string(value).expect("serialize");
    let back: T = serde_json::from_str(&text).expect("deserialize");
    assert_eq!(&back, value);
}

// ---- Route -----------------------------------------------------------------

#[test]
fn app_route_new_keeps_method_and_adds_slash() {
    let route = Route::new("get", "x");
    assert_eq!(route.method, "get");
    assert_eq!(route.path, "/x");
    assert_eq!(route.name, None);
}

#[test]
fn app_route_blank_path_is_root() {
    assert_eq!(Route::new("get", "  ").path, "/");
}

#[test]
fn app_route_with_name_sets_name() {
    assert_eq!(
        Route::new("get", "x").with_name("n").name,
        Some("n".to_string())
    );
}

// ---- Endpoint --------------------------------------------------------------

#[test]
fn app_endpoint_new_defaults() {
    let endpoint = Endpoint::new("  ", "  ");
    assert_eq!(endpoint.method, "GET");
    assert_eq!(endpoint.path, "/");
    assert_eq!(endpoint.status_code, 200);
    assert_eq!(endpoint.handler_name, None);
    assert!(endpoint.dependency_keys.is_empty());
    assert!(endpoint.parameters.is_empty());
    assert_eq!(endpoint.request_model, None);
    assert_eq!(endpoint.request_schema, None);
    assert_eq!(endpoint.response_model, None);
    assert_eq!(endpoint.response_schema, None);
}

#[test]
fn app_endpoint_new_normalizes_method_and_path() {
    let endpoint = Endpoint::new(" post ", "a");
    assert_eq!(endpoint.method, "POST");
    assert_eq!(endpoint.path, "/a");
}

#[test]
fn app_endpoint_handler_name_blank_is_none() {
    assert_eq!(
        Endpoint::new("GET", "/")
            .with_handler_name("  ")
            .handler_name,
        None
    );
    assert_eq!(
        Endpoint::new("GET", "/")
            .with_handler_name(" h ")
            .handler_name,
        Some("h".to_string())
    );
}

#[test]
fn app_endpoint_dependency_keys_trimmed_and_blank_dropped() {
    let endpoint = Endpoint::new("GET", "/").with_dependency_keys([" a ", "", "b"]);
    assert_eq!(endpoint.dependency_keys, ["a", "b"]);
    let single = Endpoint::new("GET", "/").with_dependency_key("  ");
    assert!(single.dependency_keys.is_empty());
}

#[test]
fn app_endpoint_blank_parameter_name_is_dropped() {
    let endpoint = Endpoint::new("GET", "/").with_parameters([
        RouteParameter::query("a"),
        RouteParameter::new("  ", "query"),
    ]);
    assert_eq!(endpoint.parameters.len(), 1);
    assert_eq!(endpoint.parameters[0].name, "a");
}

#[test]
fn app_endpoint_blank_models_and_schemas_are_none() {
    let endpoint = Endpoint::new("GET", "/")
        .with_request_model("")
        .with_response_model("  ")
        .with_request_schema_json("  ")
        .with_response_schema_json("");
    assert_eq!(endpoint.request_model, None);
    assert_eq!(endpoint.response_model, None);
    assert_eq!(endpoint.request_schema, None);
    assert_eq!(endpoint.response_schema, None);

    let set = Endpoint::new("GET", "/")
        .with_request_schema_json(" {} ")
        .with_response_schema_json(" [] ")
        .with_status_code(201);
    assert_eq!(set.request_schema, Some("{}".to_string()));
    assert_eq!(set.response_schema, Some("[]".to_string()));
    assert_eq!(set.status_code, 201);
}

#[test]
fn app_endpoint_route_carries_method_path_and_name() {
    let route = Endpoint::new("get", "/a").with_handler_name("h").route();
    assert_eq!(route, Route::new("GET", "/a").with_name("h"));
    assert_eq!(Endpoint::new("get", "/a").route().name, None);
}

// ---- RouteParameter --------------------------------------------------------

#[test]
fn app_route_parameter_new_trims_name_and_normalizes_location() {
    let header = RouteParameter::new(" X ", "HEADER ");
    assert_eq!(header.name, "X");
    assert_eq!(header.location, "header");
    assert!(header.required);
    assert_eq!(header.description, None);
    assert_eq!(header.default_json, None);
    assert_eq!(header.schema_json, None);

    assert_eq!(RouteParameter::new("a", "cookie").location, "query");
    assert_eq!(RouteParameter::query("a").location, "query");
    assert_eq!(RouteParameter::header("a").location, "header");
}

#[test]
fn app_route_parameter_required_flags() {
    assert!(!RouteParameter::query("a").optional().required);
    let p = RouteParameter::query("a").required(false);
    assert!(!p.required);
    assert!(
        RouteParameter::query("a")
            .required(false)
            .required(true)
            .required
    );
}

#[test]
fn app_route_parameter_description_and_schema_blank_is_none() {
    assert_eq!(
        RouteParameter::query("a").description("  ").description,
        None
    );
    assert_eq!(
        RouteParameter::query("a").description(" d ").description,
        Some("d".to_string())
    );
    assert_eq!(RouteParameter::query("a").schema_json("").schema_json, None);
}

#[test]
fn app_route_parameter_default_makes_optional() {
    let blank = RouteParameter::query("a").default_json("  ");
    assert_eq!(blank.default_json, None);
    assert!(blank.required);

    let set = RouteParameter::query("a").default_json("1");
    assert_eq!(set.default_json, Some("1".to_string()));
    assert!(!set.required);
}

// ---- Router and App --------------------------------------------------------

#[test]
fn app_router_prefix_normalization() {
    assert_eq!(Router::new("  ", Vec::new()).prefix, "");
    assert_eq!(Router::new("/", Vec::new()).prefix, "");
    assert_eq!(Router::new("api/", Vec::new()).prefix, "/api");
    assert_eq!(Router::new("/v1/", Vec::new()).prefix, "/v1");
}

#[test]
fn app_router_full_path_joins_prefix() {
    let prefixed = Router::new("/api", Vec::new());
    assert_eq!(prefixed.full_path(&Route::new("GET", "/")), "/api");
    assert_eq!(
        prefixed.full_path(&Route::new("GET", "items")),
        "/api/items"
    );

    let bare = Router::new("", Vec::new());
    assert_eq!(bare.full_path(&Route::new("GET", "items")), "/items");
}

#[test]
fn app_router_add_route_and_endpoint_counts() {
    let mut router = Router::new("", Vec::new());
    router.add_route("get", "items");
    assert_eq!(router.routes[0].path, "/items");
    assert_eq!(router.endpoint_count(), 0);

    router.add_endpoint(Endpoint::new("POST", "/items"));
    assert_eq!(router.endpoint_count(), 1);
    assert_eq!(router.routes.len(), 2);
}

#[test]
fn app_app_counts_routes_and_endpoints() {
    let mut app = App::new(HashMap::new());
    app.add_route("GET", "/r");
    app.add_endpoint(Endpoint::new("GET", "/r"));
    assert_eq!(app.route_count(), 2);
    assert_eq!(app.endpoint_count(), 1);
    assert_eq!(app.endpoints().len(), 1);
}

// ---- OpenAPI ---------------------------------------------------------------

#[test]
fn app_openapi_empty_app_has_defaults() {
    let doc = openapi(&App::new(HashMap::new()));
    assert_eq!(doc["openapi"], "3.1.0");
    assert_eq!(doc["info"]["title"], "Kit API");
    assert_eq!(doc["info"]["version"], "0.1.0");
    assert_eq!(doc["paths"], json!({}));
    assert_eq!(doc["components"]["schemas"], json!({}));
}

#[test]
fn app_openapi_metadata_overrides_title_and_version() {
    let app = App::new(map(&[("title", "T"), ("version", "2")]));
    let doc = openapi(&app);
    assert_eq!(doc["info"]["title"], "T");
    assert_eq!(doc["info"]["version"], "2");
}

#[test]
fn app_openapi_groups_methods_under_one_path() {
    let mut app = App::new(HashMap::new());
    app.add_endpoint(Endpoint::new("GET", "/x"));
    app.add_endpoint(Endpoint::new("POST", "/x"));
    let doc = openapi(&app);
    let methods = doc["paths"]["/x"].as_object().expect("path object");
    assert!(methods.contains_key("get"));
    assert!(methods.contains_key("post"));
}

#[test]
fn app_openapi_status_code_sets_response_description() {
    let mut app = App::new(HashMap::new());
    app.add_endpoint(Endpoint::new("get", "/e").with_status_code(404));
    app.add_endpoint(Endpoint::new("get", "/ok").with_status_code(399));
    app.add_endpoint(Endpoint::new("get", "/bad").with_status_code(400));
    let doc = openapi(&app);
    assert_eq!(
        doc["paths"]["/e"]["get"]["responses"]["404"]["description"],
        "Error Response"
    );
    assert_eq!(
        doc["paths"]["/ok"]["get"]["responses"]["399"]["description"],
        "Successful Response"
    );
    assert_eq!(
        doc["paths"]["/bad"]["get"]["responses"]["400"]["description"],
        "Error Response"
    );
}

#[test]
fn app_openapi_operation_id_and_dependencies_are_optional() {
    let mut app = App::new(HashMap::new());
    app.add_endpoint(
        Endpoint::new("GET", "/a")
            .with_handler_name("op")
            .with_dependency_key("db"),
    );
    app.add_endpoint(Endpoint::new("GET", "/b"));
    let doc = openapi(&app);
    assert_eq!(doc["paths"]["/a"]["get"]["operationId"], "op");
    assert_eq!(
        doc["paths"]["/a"]["get"]["x-kit-dependencies"],
        json!(["db"])
    );
    assert!(doc["paths"]["/b"]["get"].get("operationId").is_none());
    assert!(doc["paths"]["/b"]["get"]
        .get("x-kit-dependencies")
        .is_none());
}

#[test]
fn app_openapi_request_model_with_schema_is_component() {
    let mut app = App::new(HashMap::new());
    app.add_endpoint(
        Endpoint::new("POST", "/i")
            .with_request_model("Item")
            .with_request_schema_json(r#"{"type":"string"}"#),
    );
    let doc = openapi(&app);
    assert_eq!(
        doc["components"]["schemas"]["Item"],
        json!({"type": "string"})
    );
    assert_eq!(
        doc["paths"]["/i"]["post"]["requestBody"]["content"]["application/json"]["schema"]["$ref"],
        "#/components/schemas/Item"
    );
}

#[test]
fn app_openapi_response_model_ref_uses_status_code() {
    let mut app = App::new(HashMap::new());
    app.add_endpoint(
        Endpoint::new("POST", "/i")
            .with_status_code(201)
            .with_response_model("ItemRead")
            .with_response_schema_json(r#"{"type":"object"}"#),
    );
    let doc = openapi(&app);
    assert_eq!(
        doc["paths"]["/i"]["post"]["responses"]["201"]["content"]["application/json"]["schema"]
            ["$ref"],
        "#/components/schemas/ItemRead"
    );
    assert_eq!(
        doc["components"]["schemas"]["ItemRead"],
        json!({"type": "object"})
    );
}

#[test]
fn app_openapi_model_without_valid_schema_uses_fallback() {
    let mut app = App::new(HashMap::new());
    app.add_endpoint(Endpoint::new("POST", "/n").with_request_model("Item"));
    app.add_endpoint(
        Endpoint::new("POST", "/b")
            .with_request_model("Bad")
            .with_request_schema_json("{"),
    );
    let doc = openapi(&app);
    assert_eq!(
        doc["components"]["schemas"]["Item"],
        json!({"title": "Item", "type": "object"})
    );
    assert_eq!(
        doc["components"]["schemas"]["Bad"],
        json!({"title": "Bad", "type": "object"})
    );
}

#[test]
fn app_openapi_first_model_schema_wins() {
    let mut app = App::new(HashMap::new());
    app.add_endpoint(
        Endpoint::new("POST", "/a")
            .with_request_model("Item")
            .with_request_schema_json(r#"{"type":"string"}"#),
    );
    app.add_endpoint(
        Endpoint::new("POST", "/b")
            .with_request_model("Item")
            .with_request_schema_json(r#"{"type":"integer"}"#),
    );
    let doc = openapi(&app);
    assert_eq!(
        doc["components"]["schemas"]["Item"],
        json!({"type": "string"})
    );
}

#[test]
fn app_openapi_query_parameter_defaults_to_string_schema() {
    let mut app = App::new(HashMap::new());
    app.add_endpoint(Endpoint::new("GET", "/q").with_parameter(RouteParameter::query("q")));
    let doc = openapi(&app);
    let parameter = &doc["paths"]["/q"]["get"]["parameters"][0];
    assert_eq!(parameter["name"], "q");
    assert_eq!(parameter["in"], "query");
    assert_eq!(parameter["required"], true);
    assert_eq!(parameter["schema"], json!({"type": "string"}));
    assert!(parameter.get("description").is_none());
}

#[test]
fn app_openapi_parameter_description_is_emitted_when_set() {
    let mut app = App::new(HashMap::new());
    app.add_endpoint(
        Endpoint::new("GET", "/q")
            .with_parameter(RouteParameter::query("q").description("the query")),
    );
    let doc = openapi(&app);
    assert_eq!(
        doc["paths"]["/q"]["get"]["parameters"][0]["description"],
        "the query"
    );
}

#[test]
fn app_openapi_parameter_schema_and_default_rules() {
    let mut app = App::new(HashMap::new());
    app.add_endpoint(
        Endpoint::new("GET", "/p")
            .with_parameter(RouteParameter::query("bad").schema_json("{"))
            .with_parameter(
                RouteParameter::query("n")
                    .schema_json(r#"{"type":"integer"}"#)
                    .default_json("5"),
            )
            .with_parameter(
                RouteParameter::query("list")
                    .schema_json("[1]")
                    .default_json("5"),
            )
            .with_parameter(RouteParameter::query("d").default_json("{")),
    );
    let doc = openapi(&app);
    let params = &doc["paths"]["/p"]["get"]["parameters"];
    assert_eq!(params[0]["schema"], json!({"type": "string"}));
    assert_eq!(
        params[1]["schema"],
        json!({"type": "integer", "default": 5})
    );
    assert_eq!(params[2]["schema"], json!([1]));
    assert_eq!(params[3]["schema"], json!({"type": "string"}));
    assert_eq!(params[3]["required"], false);
}

// ---- Preflight -------------------------------------------------------------

#[test]
fn app_preflight_unmatched_route_is_404() {
    let app = App::new(HashMap::new());
    let got = report(
        &app,
        "get",
        "nope",
        json!({"a": 1}),
        HashMap::new(),
        HashMap::new(),
        HashMap::new(),
    );
    assert_eq!(got["matched"], false);
    assert_eq!(got["status_code"], 404);
    assert_eq!(got["method"], "GET");
    assert_eq!(got["path"], "/nope");
    assert_eq!(got["body"], json!({"a": 1}));
    assert_eq!(got["errors"], json!(["route not found"]));
}

#[test]
fn app_preflight_matches_lowercase_method_and_bare_path() {
    let mut app = App::new(HashMap::new());
    app.add_endpoint(
        Endpoint::new("POST", "/x")
            .with_request_model("Item")
            .with_response_model("ItemRead"),
    );
    let got = report(
        &app,
        "post",
        "x",
        json!(null),
        HashMap::new(),
        HashMap::new(),
        HashMap::new(),
    );
    assert_eq!(got["matched"], true);
    assert_eq!(got["status_code"], 200);
    assert_eq!(got["method"], "POST");
    assert_eq!(got["path"], "/x");
    assert_eq!(got["request_model"], "Item");
    assert_eq!(got["response_model"], "ItemRead");
    assert_eq!(got["errors"], json!([]));
}

#[test]
fn app_preflight_unparsable_request_schema_is_422() {
    let mut app = App::new(HashMap::new());
    app.add_endpoint(Endpoint::new("POST", "/x").with_request_schema_json("{"));
    let got = report(
        &app,
        "POST",
        "/x",
        json!({}),
        HashMap::new(),
        HashMap::new(),
        HashMap::new(),
    );
    assert_eq!(got["status_code"], 422);
    let first = got["errors"][0].as_str().expect("error text");
    assert!(
        first.starts_with("request schema parse error: "),
        "got {first}"
    );
}

#[test]
fn app_preflight_unresolved_dependency_is_500() {
    let mut app = App::new(HashMap::new());
    app.add_endpoint(
        Endpoint::new("GET", "/d")
            .with_dependency_keys(["db", "user"])
            .with_status_code(201),
    );
    let partial = report(
        &app,
        "GET",
        "/d",
        json!(null),
        map(&[("db", "pg")]),
        HashMap::new(),
        HashMap::new(),
    );
    assert_eq!(partial["status_code"], 500);
    assert_eq!(partial["dependencies"], json!({"db": "pg"}));
    assert_eq!(
        partial["dependency_errors"],
        json!(["dependency not resolved: user"])
    );
    assert_eq!(partial["errors"], json!([]));

    let full = report(
        &app,
        "GET",
        "/d",
        json!(null),
        map(&[("db", "pg"), ("user", "u")]),
        HashMap::new(),
        HashMap::new(),
    );
    assert_eq!(full["status_code"], 201);
    assert_eq!(full["dependency_errors"], json!([]));
}

#[test]
fn app_preflight_body_error_wins_over_dependency_error() {
    let mut app = App::new(HashMap::new());
    app.add_endpoint(
        Endpoint::new("POST", "/b")
            .with_request_schema_json(r#"{"type":"object","required":["a"]}"#)
            .with_dependency_key("db"),
    );
    let got = report(
        &app,
        "POST",
        "/b",
        json!({}),
        HashMap::new(),
        HashMap::new(),
        HashMap::new(),
    );
    assert_eq!(got["status_code"], 422);
    assert_eq!(got["errors"], json!(["$.a: missing required field"]));
    assert_eq!(
        got["dependency_errors"],
        json!(["dependency not resolved: db"])
    );
}

#[test]
fn app_preflight_query_parameter_is_passed_through() {
    let mut app = App::new(HashMap::new());
    app.add_endpoint(Endpoint::new("GET", "/q").with_parameter(RouteParameter::query("q")));
    let got = report(
        &app,
        "GET",
        "/q",
        json!(null),
        HashMap::new(),
        map(&[("q", "kit")]),
        HashMap::new(),
    );
    assert_eq!(got["parameters"]["q"], "kit");
    assert_eq!(got["errors"], json!([]));
}

#[test]
fn app_preflight_header_lookup_is_case_insensitive() {
    let mut app = App::new(HashMap::new());
    app.add_endpoint(Endpoint::new("GET", "/h").with_parameter(RouteParameter::header("X-Id")));

    let exact = report(
        &app,
        "GET",
        "/h",
        json!(null),
        HashMap::new(),
        HashMap::new(),
        map(&[("X-Id", "1")]),
    );
    assert_eq!(exact["parameters"]["X-Id"], "1");

    let other_case = report(
        &app,
        "GET",
        "/h",
        json!(null),
        HashMap::new(),
        HashMap::new(),
        map(&[("x-id", "7")]),
    );
    assert_eq!(other_case["parameters"]["X-Id"], "7");
}

#[test]
fn app_preflight_default_fills_missing_parameter() {
    let mut app = App::new(HashMap::new());
    app.add_endpoint(
        Endpoint::new("GET", "/h")
            .with_parameter(RouteParameter::header("X-Id").default_json("\"d\"")),
    );
    let got = report(
        &app,
        "GET",
        "/h",
        json!(null),
        HashMap::new(),
        HashMap::new(),
        HashMap::new(),
    );
    assert_eq!(got["parameters"]["X-Id"], "d");
    assert_eq!(got["errors"], json!([]));
}

#[test]
fn app_preflight_optional_parameter_absent_is_skipped() {
    let mut app = App::new(HashMap::new());
    app.add_endpoint(
        Endpoint::new("GET", "/o").with_parameter(RouteParameter::query("q").optional()),
    );
    let got = report(
        &app,
        "GET",
        "/o",
        json!(null),
        HashMap::new(),
        HashMap::new(),
        HashMap::new(),
    );
    assert!(got["parameters"].get("q").is_none());
    assert_eq!(got["errors"], json!([]));
    assert_eq!(got["status_code"], 200);
}

#[test]
fn app_preflight_invalid_default_json_is_ignored() {
    let mut app = App::new(HashMap::new());
    app.add_endpoint(
        Endpoint::new("GET", "/o")
            .with_parameter(RouteParameter::query("q").optional().default_json("{")),
    );
    let got = report(
        &app,
        "GET",
        "/o",
        json!(null),
        HashMap::new(),
        HashMap::new(),
        HashMap::new(),
    );
    assert!(got["parameters"].get("q").is_none());
    assert_eq!(got["errors"], json!([]));
    assert_eq!(got["status_code"], 200);
}

#[test]
fn app_preflight_missing_required_header_is_422() {
    let mut app = App::new(HashMap::new());
    app.add_endpoint(Endpoint::new("GET", "/h").with_parameter(RouteParameter::header("X-Id")));
    let got = report(
        &app,
        "GET",
        "/h",
        json!(null),
        HashMap::new(),
        HashMap::new(),
        HashMap::new(),
    );
    assert_eq!(got["status_code"], 422);
    assert_eq!(
        got["errors"],
        json!(["header.X-Id: missing required parameter"])
    );
    assert_eq!(
        got["detail"],
        json!([{"loc": ["header", "X-Id"], "msg": "Field required", "type": "missing"}])
    );
}

#[test]
fn app_preflight_missing_required_query_is_422() {
    let mut app = App::new(HashMap::new());
    app.add_endpoint(Endpoint::new("GET", "/q").with_parameter(RouteParameter::query("q")));
    let got = report(
        &app,
        "GET",
        "/q",
        json!(null),
        HashMap::new(),
        HashMap::new(),
        HashMap::new(),
    );
    assert_eq!(got["status_code"], 422);
    assert_eq!(
        got["errors"],
        json!(["query.q: missing required parameter"])
    );
}

#[test]
fn app_preflight_does_not_check_a_parameter_value_against_its_schema() {
    let mut app = App::new(HashMap::new());
    app.add_endpoint(Endpoint::new("GET", "/p").with_parameter(
        RouteParameter::query("n").schema_json(r#"{"type":"integer","minimum":1}"#),
    ));
    let got = report(
        &app,
        "GET",
        "/p",
        json!(null),
        HashMap::new(),
        map(&[("n", "abc")]),
        HashMap::new(),
    );
    assert_eq!(got["status_code"], 200);
    assert_eq!(got["errors"], json!([]));
    assert_eq!(got["parameters"]["n"], "abc");
}

#[test]
fn app_preflight_without_context_matches_empty_context() {
    let mut app = App::new(HashMap::new());
    app.add_endpoint(Endpoint::new("GET", "/x").with_handler_name("h"));
    let plain: Value =
        serde_json::from_str(&app.preflight_request_json("GET", "/x", json!(null), HashMap::new()))
            .expect("parse");
    let contextual = report(
        &app,
        "GET",
        "/x",
        json!(null),
        HashMap::new(),
        HashMap::new(),
        HashMap::new(),
    );
    assert_eq!(plain, contextual);
}

// ---- Background tasks ------------------------------------------------------

#[test]
fn app_background_task_new_and_builders() {
    let task = BackgroundTask::new(" n ");
    assert_eq!(task.name, "n");
    assert_eq!(task.payload_json, None);
    assert_eq!(task.queue, None);

    assert_eq!(
        BackgroundTask::new("n").payload_json("  ").payload_json,
        None
    );
    assert_eq!(BackgroundTask::new("n").queue("").queue, None);
    assert_eq!(
        BackgroundTask::new("n").queue(" q ").queue,
        Some("q".to_string())
    );
}

#[test]
fn app_background_tasks_new_is_empty() {
    let tasks = BackgroundTasks::new();
    assert_eq!(tasks.len(), 0);
    assert!(tasks.is_empty());
    assert_eq!(tasks.task_count(), 0);
    assert_eq!(BackgroundTasks::default(), BackgroundTasks::new());
}

#[test]
fn app_background_tasks_add_rejects_blank_name() {
    let mut tasks = BackgroundTasks::new();
    assert!(!tasks.add_task(BackgroundTask::new("  ")));
    assert_eq!(tasks.len(), 0);
    assert!(tasks.add_task(BackgroundTask::new("a")));
    assert_eq!(tasks.task_count(), 1);
}

#[test]
fn app_background_tasks_add_named_task_counts() {
    let mut tasks = BackgroundTasks::new();
    assert!(tasks.add_task(BackgroundTask::new("a")));
    assert!(tasks.add_named_task("b", Some(r#"{"k":1}"#.to_string()), Some("q".to_string())));
    assert!(tasks.add_named_task("c", None, None));
    assert!(!tasks.add_named_task(" ", None, None));
    assert_eq!(tasks.len(), 3);
    assert_eq!(tasks.task_count(), 3);
    assert!(!tasks.is_empty());
}

#[test]
fn app_background_tasks_tasks_value_and_json() {
    let mut tasks = BackgroundTasks::new();
    assert_eq!(tasks.tasks_json(), "[]");
    tasks.add_named_task("b", Some(r#"{"k":1}"#.to_string()), Some("q".to_string()));
    tasks.add_named_task("c", None, None);
    tasks.add_named_task("d", Some("not json".to_string()), None);
    let expected = json!([
        {"name": "b", "payload": {"k": 1}, "queue": "q"},
        {"name": "c", "payload": null, "queue": null},
        {"name": "d", "payload": null, "queue": null}
    ]);
    assert_eq!(tasks.tasks_value(), expected);
    assert_eq!(tasks.tasks_json(), expected.to_string());
}

#[test]
fn app_background_tasks_drain_returns_all_in_order() {
    let mut tasks = BackgroundTasks::new();
    tasks.add_task(BackgroundTask::new("a"));
    tasks.add_task(BackgroundTask::new("b"));
    let drained = tasks.drain();
    let names: Vec<&str> = drained.iter().map(|t| t.name.as_str()).collect();
    assert_eq!(names, ["a", "b"]);
    assert_eq!(tasks.len(), 0);
    assert_eq!(tasks.task_count(), 0);
    assert!(tasks.is_empty());
}

// ---- Derived traits and plain types ----------------------------------------

#[test]
fn app_middleware_and_static_files_traits() {
    roundtrip(
        &Middleware::new("m").with_options(map(&[("k", "v")])),
        "Middleware",
    );
    roundtrip(
        &CORSMiddleware::new()
            .with_allow_origins(vec!["*".to_string()])
            .with_allow_methods(vec!["GET".to_string()])
            .with_allow_credentials(true),
        "CORSMiddleware",
    );
    roundtrip(
        &StaticFiles::new().with_directory("d").with_html(true),
        "StaticFiles",
    );
}

#[test]
fn app_parameter_kinds_and_parameter_traits() {
    for kind in [
        ParameterKind::Depends,
        ParameterKind::Query,
        ParameterKind::Body,
        ParameterKind::Header,
    ] {
        let a = kind;
        let b = kind;
        assert_eq!(a, b);
        assert!(!format!("{kind:?}").is_empty());
        let text = serde_json::to_string(&kind).expect("serialize");
        let back: ParameterKind = serde_json::from_str(&text).expect("deserialize");
        assert_eq!(back, kind);
    }
    roundtrip(
        &Parameter::new(ParameterKind::Query).with_required(true),
        "Parameter",
    );
}

#[test]
fn app_request_context_and_streaming_response_traits() {
    roundtrip(&RequestContext, "RequestContext");
    roundtrip(
        &StreamingResponse::new(200).with_headers(map(&[("x", "y")])),
        "StreamingResponse",
    );
}

#[test]
fn app_route_endpoint_and_app_traits() {
    roundtrip(&Route::new("GET", "/r").with_name("n"), "Route");
    roundtrip(
        &Endpoint::new("GET", "/e")
            .with_dependency_key("db")
            .with_parameter(RouteParameter::query("q").description("d"))
            .with_status_code(201),
        "Endpoint",
    );
    roundtrip(
        &RouteParameter::header("X")
            .default_json("1")
            .schema_json("{}"),
        "RouteParameter",
    );
    roundtrip(&Router::new("/api", vec!["t".to_string()]), "Router");

    let mut app = App::new(map(&[("title", "T")]));
    app.add_endpoint(Endpoint::new("GET", "/a"));
    roundtrip(&app, "App");
}

#[test]
fn app_background_task_and_tasks_traits() {
    roundtrip(
        &BackgroundTask::new("n").payload_json("{}").queue("q"),
        "BackgroundTask",
    );
    let mut tasks = BackgroundTasks::new();
    tasks.add_task(BackgroundTask::new("a"));
    roundtrip(&tasks, "BackgroundTasks");
}

#[test]
fn app_background_tasks_deserialize_checks_count_and_names() {
    let t: BackgroundTasks = serde_json::from_str(r#"{"task_count":3,"tasks":[]}"#).unwrap();
    assert_eq!(t.len(), 0);
    assert_eq!(t.task_count(), 0);
    let bad = r#"{"tasks":[{"name":"","payload_json":null,"queue":null}]}"#;
    assert!(serde_json::from_str::<BackgroundTasks>(bad).is_err());
    let mut tasks = BackgroundTasks::new();
    tasks.add_task(BackgroundTask::new("a"));
    assert_eq!(tasks.tasks().len(), 1);
    assert_eq!(tasks.tasks()[0].name, "a");
}

#[test]
fn openapi_has_the_path_parameters_the_default_types_and_the_first_endpoint() {
    let mut app = App::new(HashMap::new());
    let defaults = [
        ("a", "5", json!({"type": "integer", "default": 5})),
        ("b", "0.5", json!({"type": "number", "default": 0.5})),
        ("c", "true", json!({"type": "boolean", "default": true})),
        ("d", "[1]", json!({"type": "array", "default": [1]})),
        ("e", "{}", json!({"type": "object", "default": {}})),
        ("f", "null", json!({"default": null})),
        ("g", "\"x\"", json!({"type": "string", "default": "x"})),
        ("h", "", json!({"type": "string"})),
    ];
    let mut endpoint = Endpoint::new("GET", "/u/{id}/{id}/{}/{n}/{open").with_handler_name("one");
    let parameters = defaults.iter();
    endpoint.parameters = parameters
        .map(|(name, default, _)| RouteParameter::query(*name).default_json(*default))
        .collect();
    app.add_endpoint(endpoint);
    app.add_endpoint(Endpoint::new("get", "/u/{id}/{id}/{}/{n}/{open").with_handler_name("two"));
    let doc = openapi(&app);
    let operation = &doc["paths"]["/u/{id}/{id}/{}/{n}/{open"]["get"];
    assert_eq!(operation["operationId"], "one");
    let parameters = operation["parameters"].as_array().unwrap();
    let place = json!({"name": "id", "in": "path", "required": true, "schema": {"type": "string"}});
    assert_eq!(parameters[0], place);
    assert_eq!(parameters[1]["name"], "n");
    assert_eq!(parameters.len(), 2 + defaults.len());
    for (parameter, (name, _, schema)) in parameters[2..].iter().zip(defaults) {
        assert_eq!(parameter["name"], name);
        assert_eq!(parameter["schema"], schema, "{name}");
    }
}
