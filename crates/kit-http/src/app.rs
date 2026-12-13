//! Core API application model.
//!
//! `App` is a native route registry and host contract target. It is
//! not an ASGI/WSGI callable; native host code dispatches directly into this
//! model.

mod validation;

use self::validation::validate_json_schema_value;
use crate::redact::{Params, Size};
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use std::collections::{HashMap, HashSet};

/// The size of a JSON text, for `Debug`. The text itself can hold a secret.
fn json_size(text: &Option<String>) -> Option<Size> {
    text.as_deref().map(|text| Size::bytes(text.as_bytes()))
}

/// One route of a router: an HTTP method and a path.
///
/// A route stores only the method, the path and an optional name. Use
/// [`Endpoint`] when you need schemas, parameters or dependencies.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct Route {
    /// HTTP method as the caller gave it. [`Route::new`] does not change its case.
    pub method: String,
    /// Request path. It always starts with `/`.
    pub path: String,
    /// Optional route name. [`Endpoint::route`] sets it to the handler name.
    pub name: Option<String>,
}

impl Route {
    /// Creates a route with no name.
    ///
    /// The method is kept as given. The path is trimmed and gets a leading `/`.
    /// An empty path becomes `/`.
    ///
    /// # Examples
    ///
    /// ```
    /// use kit_http::app::Route;
    ///
    /// let route = Route::new("GET", "items");
    /// assert_eq!(route.method, "GET");
    /// assert_eq!(route.path, "/items");
    /// assert_eq!(route.name, None);
    /// ```
    pub fn new(method: impl Into<String>, path: impl Into<String>) -> Self {
        Self {
            method: method.into(),
            path: normalize_path(&path.into()),
            name: None,
        }
    }

    /// Returns the route with its name set to `name`.
    pub fn with_name(mut self, name: impl Into<String>) -> Self {
        self.name = Some(name.into());
        self
    }
}

/// Native endpoint metadata shared by HTTP routing, DI, schema validation,
/// OpenAPI generation, and host dispatch.
///
/// Build it with [`Endpoint::new`] and its `with_*` setters. `Debug` prints the size of a schema,
/// not its text.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct Endpoint {
    /// HTTP method in upper case. [`Endpoint::new`] normalizes it. Preflight and
    /// OpenAPI normalize it again when they read it.
    pub method: String,
    /// Request path. It starts with `/`. [`Endpoint::new`] normalizes it. Preflight
    /// and OpenAPI normalize it again when they read it.
    pub path: String,
    /// Name of the handler function, if one is set.
    pub handler_name: Option<String>,
    /// Keys of the dependencies the handler needs, in the order they were added.
    pub dependency_keys: Vec<String>,
    /// Non-body parameters (query and header) the endpoint accepts.
    #[serde(default)]
    pub parameters: Vec<RouteParameter>,
    /// Name of the request body model, if one is set.
    pub request_model: Option<String>,
    /// JSON Schema text for the request body, if one is set.
    pub request_schema: Option<String>,
    /// Name of the response body model, if one is set.
    pub response_model: Option<String>,
    /// JSON Schema text for the response body, if one is set.
    pub response_schema: Option<String>,
    /// HTTP status code of a successful response. The default is 200.
    pub status_code: u16,
}

impl std::fmt::Debug for Endpoint {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Endpoint")
            .field("method", &self.method)
            .field("path", &self.path)
            .field("handler_name", &self.handler_name)
            .field("dependency_keys", &self.dependency_keys)
            .field("parameters", &self.parameters)
            .field("request_model", &self.request_model)
            .field("request_schema", &json_size(&self.request_schema))
            .field("response_model", &self.response_model)
            .field("response_schema", &json_size(&self.response_schema))
            .field("status_code", &self.status_code)
            .finish()
    }
}

impl Endpoint {
    /// Creates an endpoint with status code 200 and no schemas, parameters or dependencies.
    ///
    /// The method is trimmed and made upper case. An empty method becomes `GET`.
    /// The path is trimmed and gets a leading `/`. An empty path becomes `/`.
    ///
    /// # Examples
    ///
    /// ```
    /// use kit_http::app::Endpoint;
    ///
    /// let endpoint = Endpoint::new(" post ", "items");
    /// assert_eq!(endpoint.method, "POST");
    /// assert_eq!(endpoint.path, "/items");
    /// assert_eq!(endpoint.status_code, 200);
    /// ```
    pub fn new(method: impl Into<String>, path: impl Into<String>) -> Self {
        Self {
            method: normalize_method(&method.into()),
            path: normalize_path(&path.into()),
            handler_name: None,
            dependency_keys: Vec::new(),
            parameters: Vec::new(),
            request_model: None,
            request_schema: None,
            response_model: None,
            response_schema: None,
            status_code: 200,
        }
    }

    /// Returns the endpoint with its handler name set.
    ///
    /// The name is trimmed. An empty name clears the handler name.
    pub fn with_handler_name(mut self, handler_name: impl Into<String>) -> Self {
        self.handler_name = non_empty(handler_name.into());
        self
    }

    /// Returns the endpoint with one dependency key added.
    ///
    /// The key is trimmed. An empty key is ignored.
    pub fn with_dependency_key(mut self, key: impl Into<String>) -> Self {
        let key = key.into();
        let trimmed = key.trim();
        if !trimmed.is_empty() {
            self.dependency_keys.push(trimmed.to_string());
        }
        self
    }

    /// Returns the endpoint with each of `keys` added, as [`Endpoint::with_dependency_key`] does.
    pub fn with_dependency_keys<I, S>(mut self, keys: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        for key in keys {
            self = self.with_dependency_key(key);
        }
        self
    }

    /// Returns the endpoint with one parameter added.
    ///
    /// A parameter whose name is empty after trimming is ignored.
    pub fn with_parameter(mut self, parameter: RouteParameter) -> Self {
        if !parameter.name.trim().is_empty() {
            self.parameters.push(parameter);
        }
        self
    }

    /// Returns the endpoint with each of `parameters` added, as [`Endpoint::with_parameter`] does.
    pub fn with_parameters<I>(mut self, parameters: I) -> Self
    where
        I: IntoIterator<Item = RouteParameter>,
    {
        for parameter in parameters {
            self = self.with_parameter(parameter);
        }
        self
    }

    /// Returns the endpoint with the request model name set.
    ///
    /// The name is trimmed. An empty name clears the model.
    pub fn with_request_model(mut self, model: impl Into<String>) -> Self {
        self.request_model = non_empty(model.into());
        self
    }

    /// Returns the endpoint with the request body JSON Schema set.
    ///
    /// The text is trimmed. Empty text clears the schema.
    pub fn with_request_schema_json(mut self, schema_json: impl Into<String>) -> Self {
        self.request_schema = non_empty(schema_json.into());
        self
    }

    /// Returns the endpoint with the response model name set.
    ///
    /// The name is trimmed. An empty name clears the model.
    pub fn with_response_model(mut self, model: impl Into<String>) -> Self {
        self.response_model = non_empty(model.into());
        self
    }

    /// Returns the endpoint with the response body JSON Schema set.
    ///
    /// The text is trimmed. Empty text clears the schema.
    pub fn with_response_schema_json(mut self, schema_json: impl Into<String>) -> Self {
        self.response_schema = non_empty(schema_json.into());
        self
    }

    /// Returns the endpoint with the success status code set. The code is not checked.
    pub fn with_status_code(mut self, status_code: u16) -> Self {
        self.status_code = status_code;
        self
    }

    /// Returns the [`Route`] of this endpoint.
    ///
    /// The route name is the handler name.
    pub fn route(&self) -> Route {
        let mut route = Route::new(self.method.clone(), self.path.clone());
        route.name = self.handler_name.clone();
        route
    }
}

/// FastAPI-style non-body route parameter metadata for OpenAPI and preflight.
///
/// `Debug` prints the size of the default value and of the schema, not their text.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct RouteParameter {
    /// Parameter name, trimmed.
    pub name: String,
    /// Where the parameter is read: `query` or `header`.
    pub location: String,
    /// True when the request must supply the parameter.
    pub required: bool,
    /// Human-readable description for the OpenAPI document.
    pub description: Option<String>,
    /// Default value as JSON text. A default makes the parameter optional.
    pub default_json: Option<String>,
    /// JSON Schema text for the value. When it is absent, the OpenAPI output uses the type of the
    /// default value, or `{"type": "string"}`.
    /// Preflight does not check a request value against this schema.
    pub schema_json: Option<String>,
}

impl std::fmt::Debug for RouteParameter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RouteParameter")
            .field("name", &self.name)
            .field("location", &self.location)
            .field("required", &self.required)
            .field("description", &self.description)
            .field("default_json", &json_size(&self.default_json))
            .field("schema_json", &json_size(&self.schema_json))
            .finish()
    }
}

impl RouteParameter {
    /// Creates a required query parameter.
    ///
    /// # Examples
    ///
    /// ```
    /// use kit_http::app::RouteParameter;
    ///
    /// let parameter = RouteParameter::query("page").optional();
    /// assert_eq!(parameter.location, "query");
    /// assert!(!parameter.required);
    /// ```
    pub fn query(name: impl Into<String>) -> Self {
        Self::new(name, "query")
    }

    /// Creates a required header parameter.
    pub fn header(name: impl Into<String>) -> Self {
        Self::new(name, "header")
    }

    /// Creates a required parameter.
    ///
    /// The name is trimmed. The location `header` (any case, trimmed) gives a header parameter. Any other location gives a query parameter.
    pub fn new(name: impl Into<String>, location: impl Into<String>) -> Self {
        Self {
            name: name.into().trim().to_string(),
            location: normalize_parameter_location(&location.into()),
            required: true,
            description: None,
            default_json: None,
            schema_json: None,
        }
    }

    /// Returns the parameter marked as not required.
    pub fn optional(mut self) -> Self {
        self.required = false;
        self
    }

    /// Returns the parameter with the required flag set to `required`.
    pub fn required(mut self, required: bool) -> Self {
        self.required = required;
        self
    }

    /// Returns the parameter with a description.
    ///
    /// The text is trimmed. Empty text clears the description.
    pub fn description(mut self, description: impl Into<String>) -> Self {
        self.description = non_empty(description.into());
        self
    }

    /// Returns the parameter with a default value given as JSON text.
    ///
    /// The text is trimmed. A non-empty default also makes the parameter optional. Empty text clears the default and does not change the required flag.
    pub fn default_json(mut self, default_json: impl Into<String>) -> Self {
        self.default_json = non_empty(default_json.into());
        if self.default_json.is_some() {
            self.required = false;
        }
        self
    }

    /// Returns the parameter with a JSON Schema for its value.
    ///
    /// The text is trimmed. Empty text clears the schema.
    pub fn schema_json(mut self, schema_json: impl Into<String>) -> Self {
        self.schema_json = non_empty(schema_json.into());
        self
    }
}

/// A group of routes and endpoints under one path prefix.
///
/// # Examples
///
/// ```
/// use kit_http::app::{Endpoint, Router};
///
/// let mut router = Router::new("/api/", vec!["items".to_string()]);
/// router.add_endpoint(Endpoint::new("GET", "/items"));
/// assert_eq!(router.prefix, "/api");
/// assert_eq!(router.endpoint_count(), 1);
/// let route = &router.routes[0];
/// assert_eq!(router.full_path(route), "/api/items");
/// ```
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct Router {
    /// Path prefix without a trailing `/`. It is empty for no prefix.
    pub prefix: String,
    /// Tags that group the router in documentation.
    pub tags: Vec<String>,
    /// All routes, including the route of each endpoint.
    pub routes: Vec<Route>,
    /// Endpoints with full metadata, in the order they were added.
    pub endpoints: Vec<Endpoint>,
}

impl Router {
    /// Creates an empty router.
    ///
    /// The prefix is trimmed and gets a leading `/`. A trailing `/` is removed. An empty prefix or `/` gives no prefix.
    pub fn new(prefix: impl Into<String>, tags: Vec<String>) -> Self {
        Self {
            prefix: normalize_prefix(&prefix.into()),
            tags,
            routes: Vec::new(),
            endpoints: Vec::new(),
        }
    }

    /// Adds a route that has no endpoint metadata.
    pub fn add_route(&mut self, method: impl Into<String>, path: impl Into<String>) {
        self.routes.push(Route::new(method, path));
    }

    /// Adds an endpoint and its route.
    pub fn add_endpoint(&mut self, endpoint: Endpoint) {
        self.routes.push(endpoint.route());
        self.endpoints.push(endpoint);
    }

    /// Returns the route path with the router prefix in front.
    ///
    /// With no prefix, it returns the normalized route path. A route path of `/` gives the prefix alone.
    pub fn full_path(&self, route: &Route) -> String {
        join_paths(&self.prefix, &route.path)
    }

    /// Returns the number of endpoints.
    pub fn endpoint_count(&self) -> usize {
        self.endpoints.len()
    }

    /// [`Router::full_path`] of an endpoint. Its public `path` can be a text that is not
    /// normalized.
    fn endpoint_path(&self, endpoint: &Endpoint) -> String {
        join_paths(&self.prefix, &normalize_path(&endpoint.path))
    }
}

/// A route registry: metadata, a router, middleware and static mounts.
///
/// An `App` can build an OpenAPI document and can check a request against its
/// endpoints without running a handler.
///
/// # Examples
///
/// ```
/// use std::collections::HashMap;
/// use kit_http::app::{App, Endpoint};
///
/// let mut app = App::new(HashMap::new());
/// app.add_endpoint(Endpoint::new("GET", "/items"));
/// assert_eq!(app.endpoint_count(), 1);
/// assert_eq!(app.route_count(), 1);
///
/// let doc: serde_json::Value = serde_json::from_str(&app.openapi_json()).unwrap();
/// assert_eq!(doc["openapi"], "3.1.0");
/// assert!(doc["paths"]["/items"]["get"].is_object());
/// ```
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct App {
    /// Free-form metadata. The OpenAPI output reads `title` and `version`.
    pub metadata: HashMap<String, String>,
    /// The router that holds the routes and endpoints. [`App::new`] gives it no prefix. The
    /// OpenAPI document and the preflight check put its prefix before each path.
    pub router: Router,
    /// Middleware entries, in order.
    pub middleware: Vec<Middleware>,
    /// Static file mounts.
    pub mounts: Vec<StaticFiles>,
}

impl std::fmt::Debug for App {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("App")
            .field("metadata", &Params::of(&self.metadata))
            .field("router", &self.router)
            .field("middleware", &self.middleware)
            .field("mounts", &self.mounts)
            .finish()
    }
}

impl App {
    /// Creates an app with the given metadata and no routes, middleware or mounts.
    pub fn new(metadata: HashMap<String, String>) -> Self {
        Self {
            metadata,
            router: Router::new(String::new(), Vec::new()),
            middleware: Vec::new(),
            mounts: Vec::new(),
        }
    }

    /// Set the middleware entries, in order.
    pub fn with_middleware(mut self, middleware: Vec<Middleware>) -> Self {
        self.middleware = middleware;
        self
    }

    /// Set the static file mounts.
    pub fn with_mounts(mut self, mounts: Vec<StaticFiles>) -> Self {
        self.mounts = mounts;
        self
    }

    /// Adds a route to the app router. See [`Router::add_route`].
    pub fn add_route(&mut self, method: impl Into<String>, path: impl Into<String>) {
        self.router.add_route(method, path);
    }

    /// Adds an endpoint to the app router. See [`Router::add_endpoint`].
    pub fn add_endpoint(&mut self, endpoint: Endpoint) {
        self.router.add_endpoint(endpoint);
    }

    /// Returns the number of routes, including the route of each endpoint.
    pub fn route_count(&self) -> usize {
        self.router.routes.len()
    }

    /// Returns the number of endpoints.
    pub fn endpoint_count(&self) -> usize {
        self.router.endpoint_count()
    }

    /// Returns the endpoints in the order they were added.
    pub fn endpoints(&self) -> &[Endpoint] {
        &self.router.endpoints
    }

    /// Returns an OpenAPI 3.1.0 document as JSON text.
    ///
    /// The `title` and `version` metadata keys fill the `info` object. The
    /// defaults are `Kit API` and `0.1.0`. Each endpoint becomes an operation under
    /// its full path, with the router prefix, and lower-case method. Request and response models
    /// become components, with the first stored schema that is JSON, else an empty object
    /// schema. Each `{name}` in a path
    /// becomes a path parameter. Of endpoints with the same method and path, the document has the
    /// first one, which preflight uses too.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::collections::HashMap;
    /// use kit_http::app::{App, Endpoint};
    ///
    /// let mut metadata = HashMap::new();
    /// metadata.insert("title".to_string(), "Shop".to_string());
    /// let mut app = App::new(metadata);
    /// app.add_endpoint(
    ///     Endpoint::new("POST", "/items")
    ///         .with_request_model("Item")
    ///         .with_status_code(201),
    /// );
    /// let doc: serde_json::Value = serde_json::from_str(&app.openapi_json()).unwrap();
    /// assert_eq!(doc["info"]["title"], "Shop");
    /// assert_eq!(doc["info"]["version"], "0.1.0");
    /// assert!(doc["components"]["schemas"]["Item"].is_object());
    /// assert!(doc["paths"]["/items"]["post"]["responses"]["201"].is_object());
    /// ```
    pub fn openapi_json(&self) -> String {
        self.openapi_value().to_string()
    }

    /// Checks a request against the endpoints and returns the result as JSON text.
    ///
    /// This is [`App::preflight_request_json_with_context`] with no query values
    /// and no headers. No handler runs.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::collections::HashMap;
    /// use kit_http::app::{App, Endpoint};
    ///
    /// let mut app = App::new(HashMap::new());
    /// app.add_endpoint(Endpoint::new("GET", "/items").with_dependency_key("db"));
    ///
    /// let mut dependencies = HashMap::new();
    /// dependencies.insert("db".to_string(), "primary".to_string());
    /// let out = app.preflight_request_json("get", "/items", serde_json::Value::Null, dependencies);
    /// let out: serde_json::Value = serde_json::from_str(&out).unwrap();
    /// assert_eq!(out["matched"], true);
    /// assert_eq!(out["status_code"], 200);
    /// assert_eq!(out["dependencies"]["db"], "primary");
    ///
    /// let out = app.preflight_request_json("GET", "/nope", serde_json::Value::Null, HashMap::new());
    /// let out: serde_json::Value = serde_json::from_str(&out).unwrap();
    /// assert_eq!(out["matched"], false);
    /// assert_eq!(out["status_code"], 404);
    /// ```
    pub fn preflight_request_json(
        &self,
        method: &str,
        path: &str,
        body: Value,
        dependencies: HashMap<String, String>,
    ) -> String {
        self.preflight_request_json_with_context(
            method,
            path,
            body,
            dependencies,
            HashMap::new(),
            HashMap::new(),
        )
    }

    /// Checks a request against the endpoints and returns the result as JSON text.
    ///
    /// The method and path are normalized, then matched exactly against the
    /// endpoints. With no match, the result has `matched` false and status code 404.
    ///
    /// With a match, the function checks the body against the request schema,
    /// reads each declared query and header parameter, and looks up each
    /// dependency key. Header names match without regard to case. The status code
    /// is 422 when the body is invalid or a required parameter is missing, 500
    /// when a dependency is missing, and the endpoint status code otherwise.
    /// The function does not check the value of a parameter against its
    /// `schema_json`. That schema is only metadata for the OpenAPI document.
    ///
    /// The body check is a subset of JSON Schema. It reads these keywords:
    /// `anyOf`; a `type` that is one string (`object`, `array`, `string`,
    /// `integer`, `number`, `boolean` or `null`); `properties` and `required`
    /// of an object; `items`, `minItems`, `maxItems` and `uniqueItems` of an
    /// array; `minLength`, `maxLength` and `pattern` of a string; and
    /// `minimum`, `maximum`, `exclusiveMinimum`, `exclusiveMaximum` and
    /// `multipleOf` of a number. Two integers compare exactly, also above
    /// 2^53. A size such as `minLength` that is not an integer of 0 or more is
    /// an error for each body. The check ignores every other keyword without an error. This
    /// includes `enum`, `const`, `allOf`, `oneOf`, `not`, `$ref`,
    /// `additionalProperties` and `patternProperties`. It also ignores a
    /// `type` that is an array, and `properties` or `items` in a schema that
    /// has no `type`. A body that breaks an ignored keyword passes.
    ///
    /// The result is a JSON object with the keys `matched`, `status_code`,
    /// `method`, `path`, `body`, `errors` and, for a match, `request_model`,
    /// `response_model`, `parameters`, `dependencies`, `detail` and
    /// `dependency_errors`.
    pub fn preflight_request_json_with_context(
        &self,
        method: &str,
        path: &str,
        body: Value,
        dependencies: HashMap<String, String>,
        query: HashMap<String, String>,
        headers: HashMap<String, String>,
    ) -> String {
        self.preflight_request_value(method, path, body, dependencies, query, headers)
            .to_string()
    }

    fn preflight_request_value(
        &self,
        method: &str,
        path: &str,
        body: Value,
        dependencies: HashMap<String, String>,
        query: HashMap<String, String>,
        headers: HashMap<String, String>,
    ) -> Value {
        let normalized_method = normalize_method(method);
        let normalized_path = normalize_path(path);
        let Some(endpoint) = self.endpoints().iter().find(|endpoint| {
            normalize_method(&endpoint.method) == normalized_method
                && self.router.endpoint_path(endpoint) == normalized_path
        }) else {
            return json!({
                "matched": false,
                "status_code": 404,
                "method": normalized_method,
                "path": normalized_path,
                "body": body,
                "errors": ["route not found"]
            });
        };

        let mut errors = Vec::new();
        if let Some(schema_json) = &endpoint.request_schema {
            match serde_json::from_str::<Value>(schema_json) {
                Ok(schema) => validate_json_schema_value(&body, &schema, "$", &mut errors),
                Err(err) => errors.push(format!("request schema parse error: {err}")),
            }
        }
        let (parameters, parameter_errors, detail) =
            validate_route_parameters(endpoint, &query, &headers);
        errors.extend(parameter_errors);

        let mut resolved = Map::new();
        let mut dependency_errors = Vec::new();
        for key in &endpoint.dependency_keys {
            match dependencies.get(key) {
                Some(value) => {
                    resolved.insert(key.clone(), json!(value));
                }
                None => dependency_errors.push(format!("dependency not resolved: {key}")),
            }
        }

        let status_code = if !errors.is_empty() {
            422
        } else if !dependency_errors.is_empty() {
            500
        } else {
            endpoint.status_code
        };

        json!({
            "matched": true,
            "status_code": status_code,
            "method": normalized_method,
            "path": normalized_path,
            "request_model": endpoint.request_model,
            "response_model": endpoint.response_model,
            "body": body,
            "parameters": Value::Object(parameters),
            "dependencies": Value::Object(resolved),
            "errors": errors,
            "detail": detail,
            "dependency_errors": dependency_errors
        })
    }

    fn openapi_value(&self) -> Value {
        let title = self
            .metadata
            .get("title")
            .cloned()
            .unwrap_or_else(|| "Kit API".to_string());
        let version = self
            .metadata
            .get("version")
            .cloned()
            .unwrap_or_else(|| "0.1.0".to_string());

        let mut paths = Map::new();
        let mut schemas = Map::new();
        let mut stubs = HashSet::new();

        for endpoint in self.endpoints() {
            let path = self.router.endpoint_path(endpoint);
            let method = normalize_method(&endpoint.method).to_ascii_lowercase();
            // Preflight uses the first endpoint with a method and a path, so the document does too.
            if paths
                .get(&path)
                .is_some_and(|p: &Value| p.get(&method).is_some())
            {
                continue;
            }
            let mut operation = Map::new();
            if let Some(name) = &endpoint.handler_name {
                operation.insert("operationId".to_string(), json!(name));
            }
            if !endpoint.dependency_keys.is_empty() {
                operation.insert(
                    "x-kit-dependencies".to_string(),
                    json!(endpoint.dependency_keys),
                );
            }
            let mut parameters = path_parameters(&path);
            parameters.extend(endpoint.parameters.iter().map(parameter_openapi_value));
            if !parameters.is_empty() {
                operation.insert("parameters".to_string(), Value::Array(parameters));
            }
            if let Some(model) = &endpoint.request_model {
                let schema = endpoint.request_schema.as_deref();
                insert_schema_component(&mut schemas, &mut stubs, model, schema);
                operation.insert(
                    "requestBody".to_string(),
                    json!({
                        "content": {
                            "application/json": {
                                "schema": model_ref(model)
                            }
                        }
                    }),
                );
            }

            let response_status = endpoint.status_code.to_string();
            let mut response = Map::new();
            response.insert(
                "description".to_string(),
                json!(if endpoint.status_code < 400 {
                    "Successful Response"
                } else {
                    "Error Response"
                }),
            );
            if let Some(model) = &endpoint.response_model {
                let schema = endpoint.response_schema.as_deref();
                insert_schema_component(&mut schemas, &mut stubs, model, schema);
                response.insert(
                    "content".to_string(),
                    json!({
                        "application/json": {
                            "schema": model_ref(model)
                        }
                    }),
                );
            }
            let mut responses = Map::new();
            responses.insert(response_status, Value::Object(response));
            operation.insert("responses".to_string(), Value::Object(responses));

            let methods = paths.entry(path).or_insert_with(|| json!({}));
            methods[method] = Value::Object(operation);
        }

        json!({
            "openapi": "3.1.0",
            "info": {
                "title": title,
                "version": version
            },
            "paths": Value::Object(paths),
            "components": {
                "schemas": Value::Object(schemas)
            }
        })
    }
}

/// A middleware entry: a name and string options.
///
/// `Debug` prints the names of the options, not their values.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct Middleware {
    /// Middleware name.
    pub name: String,
    /// Middleware options as string pairs.
    pub options: HashMap<String, String>,
}

impl std::fmt::Debug for Middleware {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Middleware")
            .field("name", &self.name)
            .field("options", &Params::of(&self.options))
            .finish()
    }
}

impl Middleware {
    /// Create a middleware entry with a name and no options.
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            options: HashMap::new(),
        }
    }

    /// Set the options.
    pub fn with_options(mut self, options: HashMap<String, String>) -> Self {
        self.options = options;
        self
    }
}

/// CORS (cross-origin resource sharing) settings for an app.
///
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct CORSMiddleware {
    /// Origins that may call the API.
    pub allow_origins: Vec<String>,
    /// HTTP methods that cross-origin callers may use.
    pub allow_methods: Vec<String>,
    /// Request headers that cross-origin callers may send.
    pub allow_headers: Vec<String>,
    /// True when cross-origin requests may carry credentials.
    pub allow_credentials: bool,
}

impl CORSMiddleware {
    /// Create settings that allow no origin, no method, no header and no
    /// credentials.
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the origins that may call the API.
    pub fn with_allow_origins(mut self, allow_origins: Vec<String>) -> Self {
        self.allow_origins = allow_origins;
        self
    }

    /// Set the methods that cross-origin callers may use.
    pub fn with_allow_methods(mut self, allow_methods: Vec<String>) -> Self {
        self.allow_methods = allow_methods;
        self
    }

    /// Set the request headers that cross-origin callers may send.
    pub fn with_allow_headers(mut self, allow_headers: Vec<String>) -> Self {
        self.allow_headers = allow_headers;
        self
    }

    /// Set whether cross-origin requests may carry credentials.
    pub fn with_allow_credentials(mut self, allow_credentials: bool) -> Self {
        self.allow_credentials = allow_credentials;
        self
    }
}

/// A static file mount.
///
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct StaticFiles {
    /// Directory to serve, if one is set.
    pub directory: Option<String>,
    /// True when the mount serves HTML files for directory paths.
    pub html: bool,
}

impl StaticFiles {
    /// Create a mount with no directory that serves no HTML for directory paths.
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the directory to serve.
    pub fn with_directory(mut self, directory: impl Into<String>) -> Self {
        self.directory = Some(directory.into());
        self
    }

    /// Set whether the mount serves HTML files for directory paths.
    pub fn with_html(mut self, html: bool) -> Self {
        self.html = html;
        self
    }
}

/// Kind of a handler parameter.
///
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum ParameterKind {
    /// The value comes from a dependency.
    Depends,
    /// The value comes from the query string.
    Query,
    /// The value comes from the request body.
    Body,
    /// The value comes from a request header.
    Header,
}

/// Metadata of one handler parameter.
///
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct Parameter {
    /// Where the value comes from.
    pub kind: ParameterKind,
    /// Alternative name used in the request, if any.
    pub alias: Option<String>,
    /// True when the request must supply the value.
    pub required: bool,
}

impl Parameter {
    /// Create the metadata of an optional parameter of `kind` with no alias.
    pub fn new(kind: ParameterKind) -> Self {
        Self {
            kind,
            alias: None,
            required: false,
        }
    }

    /// Set the name used in the request.
    pub fn with_alias(mut self, alias: impl Into<String>) -> Self {
        self.alias = Some(alias.into());
        self
    }

    /// Set whether the request must supply the value.
    pub fn with_required(mut self, required: bool) -> Self {
        self.required = required;
        self
    }
}

/// A task to run after a response is sent.
///
/// `Debug` prints the size of the payload, not the payload.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct BackgroundTask {
    /// Task name, trimmed.
    pub name: String,
    /// Task payload as JSON text, if one is set.
    pub payload_json: Option<String>,
    /// Name of the queue for the task, if one is set.
    pub queue: Option<String>,
}

impl std::fmt::Debug for BackgroundTask {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BackgroundTask")
            .field("name", &self.name)
            .field("payload_json", &json_size(&self.payload_json))
            .field("queue", &self.queue)
            .finish()
    }
}

impl BackgroundTask {
    /// Creates a task with no payload and no queue.
    ///
    /// The name is trimmed.
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into().trim().to_string(),
            payload_json: None,
            queue: None,
        }
    }

    /// Returns the task with a JSON payload.
    ///
    /// The text is trimmed. Empty text clears the payload.
    pub fn payload_json(mut self, payload_json: impl Into<String>) -> Self {
        self.payload_json = non_empty(payload_json.into());
        self
    }

    /// Returns the task with a queue name.
    ///
    /// The name is trimmed. An empty name clears the queue.
    pub fn queue(mut self, queue: impl Into<String>) -> Self {
        self.queue = non_empty(queue.into());
        self
    }

    fn to_value(&self) -> Value {
        let payload = self
            .payload_json
            .as_deref()
            .and_then(|raw| serde_json::from_str::<Value>(raw).ok())
            .unwrap_or(Value::Null);
        json!({
            "name": self.name,
            "payload": payload,
            "queue": self.queue,
        })
    }
}

/// A list of [`BackgroundTask`] values.
///
/// # Examples
///
/// ```
/// use kit_http::app::{BackgroundTask, BackgroundTasks};
///
/// let mut tasks = BackgroundTasks::new();
/// assert!(tasks.add_task(BackgroundTask::new("send_mail").queue("mail")));
/// assert!(!tasks.add_task(BackgroundTask::new("  ")));
/// assert_eq!(tasks.len(), 1);
/// let drained = tasks.drain();
/// assert_eq!(drained.len(), 1);
/// assert!(tasks.is_empty());
/// ```
///
/// The list is serialized as `{"tasks": [...]}`. Deserialization refuses a task with an empty name
/// and ignores any `task_count` key.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "BackgroundTasksWire")]
#[non_exhaustive]
pub struct BackgroundTasks {
    tasks: Vec<BackgroundTask>,
}

#[derive(Deserialize)]
struct BackgroundTasksWire {
    #[serde(default)]
    tasks: Vec<BackgroundTask>,
}

impl TryFrom<BackgroundTasksWire> for BackgroundTasks {
    type Error = String;

    fn try_from(wire: BackgroundTasksWire) -> Result<Self, Self::Error> {
        if wire.tasks.iter().any(|task| task.name.is_empty()) {
            return Err("a background task has an empty name".to_string());
        }
        Ok(Self { tasks: wire.tasks })
    }
}

impl BackgroundTasks {
    /// Creates an empty list.
    pub fn new() -> Self {
        Self { tasks: Vec::new() }
    }

    /// Adds a task.
    ///
    /// Returns `false` and adds nothing when the task name is empty. Returns `true` otherwise.
    pub fn add_task(&mut self, task: BackgroundTask) -> bool {
        if task.name.is_empty() {
            return false;
        }
        self.tasks.push(task);
        true
    }

    /// Builds a task from a name, an optional payload and an optional queue, and adds it.
    ///
    /// Returns the result of [`BackgroundTasks::add_task`].
    pub fn add_named_task(
        &mut self,
        name: impl Into<String>,
        payload_json: Option<String>,
        queue: Option<String>,
    ) -> bool {
        let mut task = BackgroundTask::new(name);
        if let Some(payload_json) = payload_json {
            task = task.payload_json(payload_json);
        }
        if let Some(queue) = queue {
            task = task.queue(queue);
        }
        self.add_task(task)
    }

    /// Returns the number of tasks.
    pub fn len(&self) -> usize {
        self.tasks.len()
    }

    /// Returns the number of tasks. It equals [`BackgroundTasks::len`].
    pub fn task_count(&self) -> usize {
        self.tasks.len()
    }

    /// Returns the tasks, in the order they were added.
    pub fn tasks(&self) -> &[BackgroundTask] {
        &self.tasks
    }

    /// Returns `true` when the list has no tasks.
    pub fn is_empty(&self) -> bool {
        self.tasks.is_empty()
    }

    /// Removes all tasks and returns them in order.
    pub fn drain(&mut self) -> Vec<BackgroundTask> {
        std::mem::take(&mut self.tasks)
    }

    /// Returns the tasks as a JSON array of objects with the keys `name`, `payload` and `queue`.
    ///
    /// A payload that is absent or not valid JSON becomes `null`.
    pub fn tasks_value(&self) -> Value {
        Value::Array(self.tasks.iter().map(BackgroundTask::to_value).collect())
    }

    /// Returns [`BackgroundTasks::tasks_value`] as JSON text.
    pub fn tasks_json(&self) -> String {
        self.tasks_value().to_string()
    }
}

impl Default for BackgroundTasks {
    fn default() -> Self {
        Self::new()
    }
}

/// Marker type for the request context.
///
/// It holds no data.
///
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RequestContext;

/// Metadata of a streaming response.
///
/// `Debug` prints the value of each header that is not a plain one such as `Content-Type` as
/// `[REDACTED]`.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct StreamingResponse {
    /// HTTP status code.
    pub status_code: u16,
    /// Media type of the stream, if one is set.
    pub media_type: Option<String>,
    /// Response headers.
    pub headers: HashMap<String, String>,
}

impl std::fmt::Debug for StreamingResponse {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StreamingResponse")
            .field("status_code", &self.status_code)
            .field("media_type", &self.media_type)
            .field(
                "headers",
                &crate::redact::Headers::of(
                    self.headers.iter().map(|(k, v)| (k.as_str(), v.as_str())),
                ),
            )
            .finish()
    }
}

impl StreamingResponse {
    /// Create the metadata of a stream with a status code, no media type and
    /// no headers.
    pub fn new(status_code: u16) -> Self {
        Self {
            status_code,
            media_type: None,
            headers: HashMap::new(),
        }
    }

    /// Set the media type of the stream.
    pub fn with_media_type(mut self, media_type: impl Into<String>) -> Self {
        self.media_type = Some(media_type.into());
        self
    }

    /// Set the response headers.
    pub fn with_headers(mut self, headers: HashMap<String, String>) -> Self {
        self.headers = headers;
        self
    }
}

fn normalize_prefix(prefix: &str) -> String {
    let trimmed = prefix.trim();
    if trimmed.is_empty() || trimmed == "/" {
        String::new()
    } else {
        normalize_path(trimmed).trim_end_matches('/').to_string()
    }
}

fn normalize_method(method: &str) -> String {
    let trimmed = method.trim();
    if trimmed.is_empty() {
        "GET".to_string()
    } else {
        trimmed.to_ascii_uppercase()
    }
}

fn normalize_path(path: &str) -> String {
    let trimmed = path.trim();
    if trimmed.is_empty() {
        "/".to_string()
    } else if trimmed.starts_with('/') {
        trimmed.to_string()
    } else {
        format!("/{trimmed}")
    }
}

fn non_empty(value: String) -> Option<String> {
    let trimmed = value.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_string())
    }
}

fn normalize_parameter_location(location: &str) -> String {
    match location.trim().to_ascii_lowercase().as_str() {
        "header" => "header".to_string(),
        _ => "query".to_string(),
    }
}

fn model_ref(name: &str) -> Value {
    json!({ "$ref": format!("#/components/schemas/{name}") })
}

/// The parameters of the document for each `{name}` in a path. OpenAPI needs them.
fn path_parameters(path: &str) -> Vec<Value> {
    let mut names: Vec<&str> = Vec::new();
    for part in path.split('{').skip(1) {
        let name = part.split_once('}').map_or("", |(name, _)| name);
        if !name.is_empty() && !names.contains(&name) {
            names.push(name);
        }
    }
    let parameter =
        |name| json!({"name": name, "in": "path", "required": true, "schema": {"type": "string"}});
    names.into_iter().map(parameter).collect()
}

/// The schema of a parameter that has no schema: the type of its default value, or a string.
fn schema_of_default(default: Option<&Value>) -> Value {
    let name = match default {
        Some(Value::Bool(_)) => "boolean",
        Some(Value::Number(n)) if n.is_f64() => "number",
        Some(Value::Number(_)) => "integer",
        Some(Value::Array(_)) => "array",
        Some(Value::Object(_)) => "object",
        Some(Value::Null) => return json!({}),
        Some(Value::String(_)) | None => "string",
    };
    json!({ "type": name })
}

fn parameter_openapi_value(parameter: &RouteParameter) -> Value {
    let mut parameter_doc = Map::new();
    parameter_doc.insert("name".to_string(), json!(parameter.name));
    parameter_doc.insert(
        "in".to_string(),
        json!(normalize_parameter_location(&parameter.location)),
    );
    parameter_doc.insert("required".to_string(), json!(parameter.required));
    if let Some(description) = &parameter.description {
        parameter_doc.insert("description".to_string(), json!(description));
    }

    let parse = |raw: &Option<String>| serde_json::from_str::<Value>(raw.as_deref()?).ok();
    let default = parse(&parameter.default_json);
    let mut schema =
        parse(&parameter.schema_json).unwrap_or_else(|| schema_of_default(default.as_ref()));
    if let (Some(default), Value::Object(schema_object)) = (default, &mut schema) {
        schema_object.insert("default".to_string(), default);
    }
    parameter_doc.insert("schema".to_string(), schema);
    Value::Object(parameter_doc)
}

fn validate_route_parameters(
    endpoint: &Endpoint,
    query: &HashMap<String, String>,
    headers: &HashMap<String, String>,
) -> (Map<String, Value>, Vec<String>, Vec<Value>) {
    let mut values = Map::new();
    let mut errors = Vec::new();
    let mut detail = Vec::new();

    for parameter in &endpoint.parameters {
        let location = normalize_parameter_location(&parameter.location);
        let raw = match location.as_str() {
            "header" => lookup_header(headers, &parameter.name),
            _ => query.get(&parameter.name).cloned(),
        };

        if let Some(value) = raw {
            values.insert(parameter.name.clone(), Value::String(value));
            continue;
        }

        if let Some(default) = parameter
            .default_json
            .as_deref()
            .and_then(|raw| serde_json::from_str::<Value>(raw).ok())
        {
            values.insert(parameter.name.clone(), default);
            continue;
        }

        if parameter.required {
            errors.push(format!(
                "{}.{}: missing required parameter",
                location, parameter.name
            ));
            detail.push(json!({
                "loc": [location, parameter.name],
                "msg": "Field required",
                "type": "missing",
            }));
        }
    }

    (values, errors, detail)
}

fn lookup_header(headers: &HashMap<String, String>, name: &str) -> Option<String> {
    headers.get(name).cloned().or_else(|| {
        headers
            .iter()
            .find(|(key, _)| key.eq_ignore_ascii_case(name))
            .map(|(_, value)| value.clone())
    })
}

/// Adds the component of a model. The first schema that is JSON stays. A model without one has a
/// stub, which `stubs` names, until a schema comes.
fn insert_schema_component(
    schemas: &mut Map<String, Value>,
    stubs: &mut HashSet<String>,
    name: &str,
    schema_json: Option<&str>,
) {
    let schema = schema_json.and_then(|raw| serde_json::from_str::<Value>(raw).ok());
    let is_new = !schemas.contains_key(name);
    match schema {
        Some(schema) if stubs.remove(name) || is_new => {
            schemas.insert(name.to_string(), schema);
        }
        None if is_new => {
            stubs.insert(name.to_string());
            schemas.insert(name.to_string(), json!({ "title": name, "type": "object" }));
        }
        _ => {}
    }
}

fn join_paths(prefix: &str, path: &str) -> String {
    if prefix.is_empty() {
        normalize_path(path)
    } else if path == "/" {
        prefix.to_string()
    } else {
        format!("{}{}", prefix.trim_end_matches('/'), normalize_path(path))
    }
}
