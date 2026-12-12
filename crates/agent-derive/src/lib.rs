//! `#[derive(AgentSchema)]` proc-macro for the pydantic-style typed-I/O
//! track in `agent`.
//!
//! Emits `impl <Struct> { pub fn schema() -> ::agent::Schema { ... } }`
//! describing the struct's fields. Field-type support:
//!
//! - **Primitives** — `String`, `bool`, `f32`/`f64`, `i8..i128`/`u8..u128`,
//!   `isize`/`usize` — map to `Schema::{string, boolean, number, integer}`.
//!   `char` maps to a string of one character.
//! - **`Vec<T>`** — emits `Schema::array(<inner>)` recursively.
//! - **`Option<T>`** — emits `Schema::optional(<inner>)` AND drops the field
//!   from the `required` array.
//! - **Bare path types** (any other path with no generics, e.g.
//!   `struct Foo { addr: Address }`) — emits `<Type>::schema()`, so a
//!   nested user type that *also* derives `AgentSchema` composes
//!   naturally.
//! - **Field metadata** — `#[schema(description = "...", min_length = 2,
//!   max_length = 120, ge = 0, le = 100)]` maps to JSON Schema field
//!   metadata and validation constraints, matching common Pydantic
//!   `Field(...)` usage.
//!
//! - **Serde names** — `#[serde(rename = "...")]` on a field and
//!   `#[serde(rename_all = "...")]` on the struct change the property name
//!   in the schema, so the schema and `Deserialize` agree. The serde
//!   attributes that change the JSON shape (`flatten`, `skip`,
//!   `skip_deserializing`, `with`, `deserialize_with`, `tag`, `content`,
//!   `untagged`, `transparent`, `from`, `try_from`) give a compile error.
//! - **Serde default** — a field with `#[serde(default)]` or
//!   `#[serde(default = "path")]`, and every field of a struct with
//!   `#[serde(default)]`, is not in `required`, as serde accepts a reply
//!   without it.
//! - **Serde alias** — `#[serde(alias = "...")]` does not change the
//!   serialized name, so the schema keeps the primary name. `Deserialize`
//!   also accepts the alias; the schema does not list it.
//!
//! Recursion: each `Vec<T>` / `Option<T>` is unwrapped one layer at a
//! time, so `Vec<Option<Vec<String>>>` is well-defined.
//!
//! Unsupported (compile-time error pointing at the offending field):
//! tuple fields, references, slices, function pointers, trait objects, and
//! generic types other than `Vec<T>` and `Option<T>`, such as
//! `HashMap<K,V>` and `BTreeMap<K,V>`.
//!

#![deny(missing_docs)]
//
// HANDWRITE-BEGIN reason: codegen has no proc-macro generator. Closing
// this gap requires (a) a section type "rust-proc-macro-derive" and
// (b) a generator that emits the `#[proc_macro_derive(...)] pub fn
// <fn_name>(input: TokenStream) -> TokenStream` boilerplate plus a
// per-field-type table (primitive | Vec<T> | Option<T> | bare-path).
// Until that lands, this file is hand-written.

use proc_macro::TokenStream;
use proc_macro2::TokenStream as TokenStream2;
use quote::quote;
use syn::{
    parse_macro_input, Data, DataStruct, DeriveInput, Expr, ExprLit, ExprUnary, Fields,
    GenericArgument, Ident, Lit, Meta, PathArguments, Type, TypePath, UnOp,
};

/// Derives `AgentSchema` for a struct with named fields.
///
/// The macro adds `pub fn schema() -> ::agent::Schema` to the struct. The
/// schema lists each field with its type, and a field of type `Option<T>`
/// is not required. A field can carry `#[schema(description = "...",
/// min_length = 2, max_length = 120, ge = 0, le = 100)]`. The property
/// names follow `#[serde(rename = "...")]` on a field and
/// `#[serde(rename_all = "...")]` on the struct.
///
/// Compile errors: the macro rejects tuple structs, unit structs, enums and
/// unsupported field types (see the crate docs). It also rejects
/// `min_length`/`max_length` on a field that is not a `String`, and `ge`/`le`
/// on a field that is not a number, because the schema checks them only there.
///
/// # Example
///
/// ```text
/// #[derive(AgentSchema)]
/// struct Person {
///     #[schema(description = "Full name", min_length = 2)]
///     name: String,
///     nickname: Option<String>,
/// }
///
/// let schema = Person::schema();
/// ```
#[proc_macro_derive(AgentSchema, attributes(schema))]
pub fn derive_agent_schema(input: TokenStream) -> TokenStream {
    let input = parse_macro_input!(input as DeriveInput);
    match expand(input) {
        Ok(ts) => ts.into(),
        Err(err) => err.into_compile_error().into(),
    }
}

fn expand(input: DeriveInput) -> syn::Result<TokenStream2> {
    let struct_ident = input.ident.clone();

    let fields = match &input.data {
        Data::Struct(DataStruct {
            fields: Fields::Named(named),
            ..
        }) => &named.named,
        Data::Struct(DataStruct {
            fields: Fields::Unnamed(_),
            ..
        }) => {
            return Err(syn::Error::new_spanned(
                &input.ident,
                "AgentSchema can only be derived for structs with named fields (tuple structs are not supported)",
            ));
        }
        Data::Struct(DataStruct {
            fields: Fields::Unit,
            ..
        }) => {
            return Err(syn::Error::new_spanned(
                &input.ident,
                "AgentSchema can only be derived for structs with named fields (unit structs are not supported)",
            ));
        }
        Data::Enum(_) => {
            return Err(syn::Error::new_spanned(
                &input.ident,
                "AgentSchema can only be derived for structs with named fields (enums are not supported)",
            ));
        }
        Data::Union(_) => {
            return Err(syn::Error::new_spanned(
                &input.ident,
                "AgentSchema can only be derived for structs (unions are not supported)",
            ));
        }
    };

    // `#[schema(...)]` has no container keys yet. Silent acceptance would make a later
    // container key a breaking change (#1097).
    if let Some(attr) = input.attrs.iter().find(|a| a.path().is_ident("schema")) {
        return Err(syn::Error::new_spanned(
            attr,
            "AgentSchema: #[schema(...)] applies only to fields",
        ));
    }

    let container_serde = parse_serde_attrs(&input.attrs, UNSUPPORTED_SERDE_CONTAINER_KEYS)?;
    let mut field_inits = Vec::new();
    let mut required_names = Vec::new();
    for field in fields {
        let name = field.ident.as_ref().expect("named field has ident");
        let field_serde = parse_serde_attrs(&field.attrs, UNSUPPORTED_SERDE_FIELD_KEYS)?;
        let name_str = serialized_field_name(name, &field_serde, &container_serde)?;
        let field_attrs = parse_schema_field_attrs(field)?;
        if refers_to_struct(&field.ty, &struct_ident) {
            return Err(syn::Error::new_spanned(
                &field.ty,
                "AgentSchema: a field cannot have the type of its own struct, because the schema has no `$ref` and would recurse without end.",
            ));
        }
        check_constraint_types(field, &field_attrs)?;
        let (mut expr, is_required) = schema_expr_for(&field.ty)?;
        if let Some(description) = field_attrs.description {
            expr = quote! { #expr.description(#description) };
        }
        if let Some(min_length) = field_attrs.min_length {
            expr = quote! { #expr.min_length(#min_length) };
        }
        if let Some(max_length) = field_attrs.max_length {
            expr = quote! { #expr.max_length(#max_length) };
        }
        if let Some(minimum) = field_attrs.minimum {
            let minimum = proc_macro2::Literal::f64_unsuffixed(minimum);
            expr = quote! { #expr.minimum(#minimum) };
        }
        if let Some(maximum) = field_attrs.maximum {
            let maximum = proc_macro2::Literal::f64_unsuffixed(maximum);
            expr = quote! { #expr.maximum(#maximum) };
        }
        field_inits.push(quote! {
            .field(#name_str, #expr)
        });
        if is_required && !field_serde.default && !container_serde.default {
            required_names.push(quote! { #name_str });
        }
    }

    let out = quote! {
        impl #struct_ident {
            /// Auto-generated by `#[derive(AgentSchema)]`. Returns a runtime
            /// `agent::Schema` describing this struct's fields.
            pub fn schema() -> ::agent::Schema {
                ::agent::Schema::object()
                    #(#field_inits)*
                    .required(&[#(#required_names),*])
                    .build()
            }
        }
    };
    Ok(out)
}

/// Container `#[serde(...)]` keys that change the JSON shape in a way the
/// schema cannot show. The derive rejects them.
const UNSUPPORTED_SERDE_CONTAINER_KEYS: &[&str] = &[
    "tag",
    "content",
    "untagged",
    "transparent",
    "from",
    "try_from",
];

/// Field `#[serde(...)]` keys that change the JSON shape in a way the
/// schema cannot show. The derive rejects them.
const UNSUPPORTED_SERDE_FIELD_KEYS: &[&str] = &[
    "flatten",
    "skip",
    "skip_deserializing",
    "with",
    "deserialize_with",
];

/// The `#[serde(...)]` keys that change a field name or presence in the JSON.
#[derive(Default)]
struct SerdeAttrs {
    rename: Option<syn::LitStr>,
    rename_all: Option<syn::LitStr>,
    /// `default` or `default = "path"`: serde fills a missing value.
    default: bool,
}

/// Reads `rename`, `rename_all` and `default` from the `#[serde(...)]` attributes.
/// Returns an error for a key in `unsupported`. Skips all other keys.
fn parse_serde_attrs(attrs: &[syn::Attribute], unsupported: &[&str]) -> syn::Result<SerdeAttrs> {
    let mut out = SerdeAttrs::default();
    for attr in attrs {
        if !attr.path().is_ident("serde") {
            continue;
        }
        attr.parse_nested_meta(|meta| {
            let key = meta
                .path
                .get_ident()
                .map(|i| i.to_string())
                .unwrap_or_default();
            if unsupported.contains(&key.as_str()) {
                return Err(meta.error(format!(
                    "AgentSchema does not support `#[serde({key})]`: the schema cannot show the JSON shape it gives"
                )));
            }
            match key.as_str() {
                "rename" => out.rename = Some(parse_serde_name(&meta, "rename")?),
                "rename_all" => out.rename_all = Some(parse_serde_name(&meta, "rename_all")?),
                "default" => {
                    out.default = true;
                    skip_serde_value(&meta)?;
                }
                _ => skip_serde_value(&meta)?,
            }
            Ok(())
        })?;
    }
    Ok(out)
}

/// Parses the string of `rename = "..."` or `rename_all = "..."`. The form
/// with separate serialize and deserialize names is not supported.
fn parse_serde_name(meta: &syn::meta::ParseNestedMeta<'_>, key: &str) -> syn::Result<syn::LitStr> {
    if !meta.input.peek(syn::Token![=]) {
        return Err(meta.error(format!(
            "AgentSchema supports only `#[serde({key} = \"...\")]`: separate serialize and deserialize names are not supported"
        )));
    }
    meta.value()?.parse()
}

/// Consumes the value of a `#[serde(...)]` key that does not change the
/// schema: `key`, `key = value` or `key(...)`.
fn skip_serde_value(meta: &syn::meta::ParseNestedMeta<'_>) -> syn::Result<()> {
    if meta.input.peek(syn::Token![=]) {
        meta.value()?.parse::<Expr>()?;
    } else if meta.input.peek(syn::token::Paren) {
        let content;
        syn::parenthesized!(content in meta.input);
        content.parse::<TokenStream2>()?;
    }
    Ok(())
}

/// The JSON name of a field, as serde gives it: the field `rename`, else
/// the container `rename_all` rule, else the field name.
fn serialized_field_name(
    name: &Ident,
    field: &SerdeAttrs,
    container: &SerdeAttrs,
) -> syn::Result<String> {
    use syn::ext::IdentExt;
    let plain = name.unraw().to_string();
    if let Some(rename) = &field.rename {
        return Ok(rename.value());
    }
    match &container.rename_all {
        Some(rule) => apply_rename_rule(rule, &plain),
        None => Ok(plain),
    }
}

/// Applies a serde `rename_all` rule to a snake_case field name, with the
/// same result as serde.
fn apply_rename_rule(rule: &syn::LitStr, field: &str) -> syn::Result<String> {
    let pascal = || {
        let mut out = String::new();
        let mut capitalize = true;
        for ch in field.chars() {
            if ch == '_' {
                capitalize = true;
            } else if capitalize {
                out.push(ch.to_ascii_uppercase());
                capitalize = false;
            } else {
                out.push(ch);
            }
        }
        out
    };
    Ok(match rule.value().as_str() {
        "lowercase" | "snake_case" => field.to_owned(),
        "UPPERCASE" | "SCREAMING_SNAKE_CASE" => field.to_ascii_uppercase(),
        "PascalCase" => pascal(),
        "camelCase" => {
            let mut out = pascal();
            if let Some(first) = out.get_mut(..1) {
                first.make_ascii_lowercase();
            }
            out
        }
        "kebab-case" => field.replace('_', "-"),
        "SCREAMING-KEBAB-CASE" => field.to_ascii_uppercase().replace('_', "-"),
        other => {
            return Err(syn::Error::new_spanned(
                rule,
                format!(
                    "unknown rename rule `rename_all = \"{other}\"`, expected one of \"lowercase\", \"UPPERCASE\", \"PascalCase\", \"camelCase\", \"snake_case\", \"SCREAMING_SNAKE_CASE\", \"kebab-case\", \"SCREAMING-KEBAB-CASE\""
                ),
            ));
        }
    })
}

#[derive(Default)]
struct FieldSchemaAttrs {
    description: Option<String>,
    min_length: Option<usize>,
    max_length: Option<usize>,
    minimum: Option<f64>,
    maximum: Option<f64>,
}

fn parse_schema_field_attrs(field: &syn::Field) -> syn::Result<FieldSchemaAttrs> {
    let mut out = FieldSchemaAttrs::default();
    for attr in &field.attrs {
        if !attr.path().is_ident("schema") {
            continue;
        }
        attr.parse_nested_meta(|meta| {
            let key = meta
                .path
                .get_ident()
                .map(|i| i.to_string())
                .unwrap_or_default();
            match key.as_str() {
                "description" => out.description = Some(parse_schema_string_arg(&meta)?),
                "min_length" => out.min_length = Some(parse_schema_usize_arg(&meta)?),
                "max_length" => out.max_length = Some(parse_schema_usize_arg(&meta)?),
                "minimum" | "ge" => out.minimum = Some(parse_schema_f64_arg(&meta)?),
                "maximum" | "le" => out.maximum = Some(parse_schema_f64_arg(&meta)?),
                other => {
                    return Err(meta.error(format!(
                        "unsupported #[schema(...)] key `{other}` — expected `description`, `min_length`, `max_length`, `minimum`/`ge`, or `maximum`/`le`"
                    )));
                }
            }
            Ok(())
        })?;
    }
    Ok(out)
}

/// Gives an error when `min_length`/`max_length` is set on a field that is not
/// a `String`, or `ge`/`le` on a field that is not a number. `agent::Schema`
/// checks these keys only on strings and numbers, so on any other type they
/// would compile and check nothing.
fn check_constraint_types(field: &syn::Field, attrs: &FieldSchemaAttrs) -> syn::Result<()> {
    let mut ty = &field.ty;
    while let Some(inner) = extract_generic_inner(ty, "Option") {
        ty = inner;
    }
    let kind = primitive_for(ty);
    if (attrs.min_length.is_some() || attrs.max_length.is_some()) && kind != Some("string") {
        return Err(syn::Error::new_spanned(
            &field.ty,
            "AgentSchema: `min_length` and `max_length` apply only to `String` fields (or `Option<String>`), because the schema checks them only on JSON strings.",
        ));
    }
    if (attrs.minimum.is_some() || attrs.maximum.is_some())
        && !matches!(kind, Some("number" | "integer"))
    {
        return Err(syn::Error::new_spanned(
            &field.ty,
            "AgentSchema: `ge`, `le`, `minimum` and `maximum` apply only to number fields (or `Option` of a number), because the schema checks them only on JSON numbers.",
        ));
    }
    Ok(())
}

fn parse_schema_string_arg(meta: &syn::meta::ParseNestedMeta<'_>) -> syn::Result<String> {
    let value: Expr = meta.value()?.parse()?;
    match value {
        Expr::Lit(ExprLit {
            lit: Lit::Str(lit), ..
        }) => Ok(lit.value()),
        _ => Err(meta.error("#[schema(...)] `description` must be a string literal")),
    }
}

fn parse_schema_usize_arg(meta: &syn::meta::ParseNestedMeta<'_>) -> syn::Result<usize> {
    let value: Expr = meta.value()?.parse()?;
    match value {
        Expr::Lit(ExprLit {
            lit: Lit::Int(lit), ..
        }) => lit.base10_parse::<usize>(),
        _ => Err(meta.error("#[schema(...)] length constraints must be unsigned integer literals")),
    }
}

fn parse_schema_f64_arg(meta: &syn::meta::ParseNestedMeta<'_>) -> syn::Result<f64> {
    let value: Expr = meta.value()?.parse()?;
    // `-90` is a unary minus on a literal, not a literal.
    let (negative, value) = match value {
        Expr::Unary(ExprUnary {
            op: UnOp::Neg(_),
            expr,
            ..
        }) => (true, *expr),
        other => (false, other),
    };
    let magnitude = match value {
        Expr::Lit(ExprLit {
            lit: Lit::Int(lit), ..
        }) => lit.base10_parse::<f64>()?,
        Expr::Lit(ExprLit {
            lit: Lit::Float(lit),
            ..
        }) => lit.base10_parse::<f64>()?,
        _ => return Err(meta.error("#[schema(...)] numeric constraints must be numeric literals")),
    };
    if !magnitude.is_finite() {
        return Err(meta.error("#[schema(...)] numeric constraints must be finite numbers"));
    }
    Ok(if negative { -magnitude } else { magnitude })
}

/// True when `ty`, after peeling `Vec<T>` and `Option<T>`, is the struct
/// itself (by name, as `Self`, or as `self::Name`). The eager schema tree has no `$ref`,
/// so such a field would make `schema()` call itself without end.
///
/// A path with `crate::` or `super::` is not detected: the macro does not know
/// the module path of the struct, so it cannot tell if the path names the struct.
fn refers_to_struct(ty: &Type, struct_ident: &Ident) -> bool {
    if let Some(inner) =
        extract_generic_inner(ty, "Vec").or_else(|| extract_generic_inner(ty, "Option"))
    {
        return refers_to_struct(inner, struct_ident);
    }
    let Type::Path(TypePath { qself: None, path }) = ty else {
        return false;
    };
    // A longer path, such as `v1::Config`, names another type. `self::Name`
    // names a type of the same module, so it is the struct when the name is.
    let mut segments = path.segments.iter();
    let (Some(first), second, None) = (segments.next(), segments.next(), segments.next()) else {
        return false;
    };
    match second {
        None => first.ident == *struct_ident || first.ident == "Self",
        Some(last) => first.ident == "self" && last.ident == *struct_ident,
    }
}

/// Build the per-field schema expression and decide whether the field
/// belongs in the parent object's `required` list.
///
/// `Option<T>` is the only shape that returns `is_required = false` —
/// every other supported type (primitive, `Vec<T>`, bare path) is
/// required by default, matching the P1 builder behaviour.
fn schema_expr_for(ty: &Type) -> syn::Result<(TokenStream2, bool)> {
    if let Some(inner) = extract_generic_inner(ty, "Option") {
        let inner_expr = inner_schema_expr(inner)?;
        return Ok((quote! { ::agent::Schema::optional(#inner_expr) }, false));
    }
    let expr = inner_schema_expr(ty)?;
    Ok((expr, true))
}

/// Build the schema expression for a non-`Option` type. Recursively
/// unwraps `Vec<T>`, looks up primitives, and falls back to
/// `<Type>::schema()` for nested user-defined types.
fn inner_schema_expr(ty: &Type) -> syn::Result<TokenStream2> {
    if let Some(inner) = extract_generic_inner(ty, "Vec") {
        let inner_expr = inner_schema_expr(inner)?;
        return Ok(quote! { ::agent::Schema::array(#inner_expr) });
    }
    // Nested Option<T> inside Vec<Option<T>> etc. is still meaningful.
    if let Some(inner) = extract_generic_inner(ty, "Option") {
        let inner_expr = inner_schema_expr(inner)?;
        return Ok(quote! { ::agent::Schema::optional(#inner_expr) });
    }
    if let Some(prim) = primitive_for(ty) {
        let prim_ident = Ident::new(prim, proc_macro2::Span::call_site());
        let schema = quote! { ::agent::Schema::#prim_ident() };
        return Ok(if is_char(ty) {
            quote! { #schema.min_length(1).max_length(1) }
        } else {
            schema
        });
    }
    // Bare path (no generic args other than potentially lifetimes) — assume
    // the user type also derives AgentSchema and call its inherent
    // `schema()` method.
    if let Type::Path(TypePath { qself: None, path }) = ty {
        // Reject path types that still have unsupported generic arguments
        // (e.g. `HashMap<K, V>`). Only Vec / Option were unwrapped above —
        // anything else with `<...>` is currently unsupported.
        if let Some(seg) = path.segments.last() {
            if !matches!(seg.arguments, PathArguments::None) {
                return Err(syn::Error::new_spanned(
                    ty,
                    "AgentSchema: generic field types other than `Vec<T>` / `Option<T>` are not supported (this includes HashMap and BTreeMap).",
                ));
            }
        }
        return Ok(quote! { <#path>::schema() });
    }
    Err(syn::Error::new_spanned(
        ty,
        "AgentSchema: unsupported field type. Supported: primitives (String, char, i*, u*, f32, f64, bool), `Vec<T>`, `Option<T>`, and named user-defined types that also derive `AgentSchema`. Unsupported: tuples, references, slices, function pointers, trait objects.",
    ))
}

/// If `ty` is a path whose last segment matches `wrapper` and carries
/// exactly one type argument, return that argument.
///
/// Used to peel `Vec<T>` and `Option<T>`. Matches on the last segment
/// only, so `std::option::Option<T>` works as well as bare `Option<T>`.
fn extract_generic_inner<'a>(ty: &'a Type, wrapper: &str) -> Option<&'a Type> {
    let Type::Path(TypePath { qself: None, path }) = ty else {
        return None;
    };
    let seg = path.segments.last()?;
    if seg.ident != wrapper {
        return None;
    }
    let PathArguments::AngleBracketed(args) = &seg.arguments else {
        return None;
    };
    // Find the first type argument; ignore lifetimes/const generics.
    args.args.iter().find_map(|arg| match arg {
        GenericArgument::Type(inner) => Some(inner),
        _ => None,
    })
}

/// Map a Rust type to the `Schema::<primitive>` constructor name.
///
/// Returns `None` if the type isn't one of the supported primitives —
/// callers fall through to the `Vec` / `Option` / bare-path arms.
fn primitive_for(ty: &Type) -> Option<&'static str> {
    let Type::Path(TypePath { qself: None, path }) = ty else {
        return None;
    };
    let seg = path.segments.last()?;
    // Primitives never carry generic arguments — reject `String<...>`-style
    // nonsense early so it falls through to the bare-path arm and produces
    // a clearer error.
    if !matches!(seg.arguments, PathArguments::None) {
        return None;
    }
    let ident = seg.ident.to_string();
    match ident.as_str() {
        "String" | "char" => Some("string"),
        "bool" => Some("boolean"),
        "f32" | "f64" => Some("number"),
        "i8" | "i16" | "i32" | "i64" | "i128" | "isize" | "u8" | "u16" | "u32" | "u64" | "u128"
        | "usize" => Some("integer"),
        _ => None,
    }
}

/// True for the type `char`.
fn is_char(ty: &Type) -> bool {
    matches!(ty, Type::Path(TypePath { qself: None, path }) if path.is_ident("char"))
}

// ---------------------------------------------------------------------------
// `#[derive(AgentTool)]` (#2031) and `#[derive(AgentOutput)]` (#2032).
//
// Both layer on top of `AgentSchema` — the struct must also derive
// `AgentSchema` (and typically `serde::Deserialize`) so the JSON-Schema and
// the typed deserialization are both available.
//
// HANDWRITE rationale (same as the `AgentSchema` block above): codegen has
// no proc-macro generator. Until it does, the markers stay HANDWRITE and
// this file is the source of truth.
// ---------------------------------------------------------------------------

/// Extract `#[tool(name = "...", description = "...")]` from a struct's
/// outer attributes. Both fields are required.
fn parse_tool_attr(input: &DeriveInput) -> syn::Result<(String, String)> {
    let mut name: Option<String> = None;
    let mut description: Option<String> = None;

    for attr in &input.attrs {
        if !attr.path().is_ident("tool") {
            continue;
        }
        attr.parse_nested_meta(|meta| {
            let key = meta
                .path
                .get_ident()
                .map(|i| i.to_string())
                .unwrap_or_default();
            let value: Expr = meta.value()?.parse()?;
            let s = match value {
                Expr::Lit(ExprLit {
                    lit: Lit::Str(lit), ..
                }) => lit.value(),
                _ => {
                    return Err(meta.error(
                        "#[tool(...)] arguments must be string literals (name = \"...\", description = \"...\")",
                    ));
                }
            };
            match key.as_str() {
                "name" => name = Some(s),
                "description" => description = Some(s),
                other => {
                    return Err(meta.error(format!(
                        "unsupported #[tool(...)] key `{other}` — expected `name` or `description`"
                    )));
                }
            }
            Ok(())
        })?;
    }

    let name = name.ok_or_else(|| {
        syn::Error::new_spanned(
            &input.ident,
            "AgentTool: missing `#[tool(name = \"...\", description = \"...\")]` attribute on the struct",
        )
    })?;
    let description = description.ok_or_else(|| {
        syn::Error::new_spanned(
            &input.ident,
            "AgentTool: missing `description = \"...\"` in `#[tool(...)]`",
        )
    })?;
    Ok((name, description))
}

/// `#[derive(AgentTool)]` — emits typed-tool metadata + an `into_tool_spec`
/// helper that wraps a strongly-typed handler `Fn(Deps, Self) -> Future` into
/// an `agent::ToolSpec<Deps>` whose JSON args are deserialized into `Self`
/// at dispatch time. The struct must also derive `AgentSchema` (for the
/// parameter schema) and `serde::Deserialize` (for arg parsing). The code the
/// macro generates names `::serde_json`, so the crate that uses the macro needs
/// `serde_json` as a direct dependency. `agent` does not re-export it.
#[proc_macro_derive(AgentTool, attributes(tool))]
pub fn derive_agent_tool(input: TokenStream) -> TokenStream {
    let input = parse_macro_input!(input as DeriveInput);
    match expand_agent_tool(input) {
        Ok(ts) => ts.into(),
        Err(err) => err.into_compile_error().into(),
    }
}

fn expand_agent_tool(input: DeriveInput) -> syn::Result<TokenStream2> {
    // Reject non-named-struct shapes so the error message is friendly.
    match &input.data {
        Data::Struct(DataStruct {
            fields: Fields::Named(_),
            ..
        }) => {}
        _ => {
            return Err(syn::Error::new_spanned(
                &input.ident,
                "AgentTool can only be derived for structs with named fields",
            ));
        }
    }
    let (tool_name, tool_description) = parse_tool_attr(&input)?;
    let struct_ident = input.ident;

    let out = quote! {
        impl #struct_ident {
            /// Tool name advertised to the LLM. Source: `#[tool(name = "...")]`.
            pub const TOOL_NAME: &'static str = #tool_name;
            /// Tool description advertised to the LLM. Source: `#[tool(description = "...")]`.
            pub const TOOL_DESCRIPTION: &'static str = #tool_description;

            /// JSON-Schema (draft-07) for this tool's parameters. Sourced
            /// from the companion `#[derive(AgentSchema)]`.
            pub fn tool_parameters_json() -> ::serde_json::Value {
                <Self>::schema().to_json_schema()
            }

            /// Convert a typed handler `Fn(Deps, Self) -> Future` into a
            /// `ToolSpec<Deps>` that the agent runtime can dispatch. The
            /// handler's `Self` argument is parsed from the LLM-supplied
            /// JSON; its return value is serialized back to JSON.
            pub fn into_tool_spec<Deps, F, Fut, R>(
                handler: F,
            ) -> ::agent::ToolSpec<Deps>
            where
                Deps: ::std::clone::Clone + ::std::marker::Send + ::std::marker::Sync + 'static,
                F: ::std::ops::Fn(Deps, Self) -> Fut
                    + ::std::marker::Send
                    + ::std::marker::Sync
                    + 'static,
                Fut: ::std::future::Future<Output = ::agent::AgentResult<R>>
                    + ::std::marker::Send
                    + 'static,
                R: ::serde::Serialize + ::std::marker::Send + 'static,
                Self: ::serde::de::DeserializeOwned + ::std::marker::Send + 'static,
            {
                let handler = ::std::sync::Arc::new(handler);
                ::agent::ToolSpec::new(
                    Self::TOOL_NAME,
                    Self::TOOL_DESCRIPTION,
                    Self::tool_parameters_json(),
                    move |deps: Deps, args: ::serde_json::Value| {
                        let handler = handler.clone();
                        async move {
                            <Self>::schema().validate(&args).map_err(|e| {
                                ::agent::AgentError::InvalidArguments(
                                    ::std::format!("{}: {}", Self::TOOL_NAME, e)
                                )
                            })?;
                            let parsed: Self = ::serde_json::from_value(args)
                                .map_err(|e| ::agent::AgentError::InvalidArguments(
                                    ::std::format!("{}: {}", Self::TOOL_NAME, e)
                                ))?;
                            let result = handler(deps, parsed).await?;
                            ::serde_json::to_value(result)
                                .map_err(::agent::AgentError::SerializationError)
                        }
                    },
                )
            }
        }
    };
    Ok(out)
}

/// `#[derive(AgentOutput)]` — emits a `parse_response(raw)` helper that
/// validates and deserializes the LLM's final JSON reply against the
/// schema produced by `#[derive(AgentSchema)]`. The struct must also
/// derive `AgentSchema` and `serde::Deserialize`. The code the macro generates
/// names `::serde_json`, so the crate that uses the macro needs `serde_json` as
/// a direct dependency. `agent` does not re-export it.
#[proc_macro_derive(AgentOutput)]
pub fn derive_agent_output(input: TokenStream) -> TokenStream {
    let input = parse_macro_input!(input as DeriveInput);
    match expand_agent_output(input) {
        Ok(ts) => ts.into(),
        Err(err) => err.into_compile_error().into(),
    }
}

fn expand_agent_output(input: DeriveInput) -> syn::Result<TokenStream2> {
    match &input.data {
        Data::Struct(DataStruct {
            fields: Fields::Named(_),
            ..
        }) => {}
        _ => {
            return Err(syn::Error::new_spanned(
                &input.ident,
                "AgentOutput can only be derived for structs with named fields",
            ));
        }
    }
    // Reject `#[tool(...)]` on an output type — likely a mix-up between the two
    // derives. Silent acceptance would let stale attributes drift.
    for attr in &input.attrs {
        if attr.path().is_ident("tool") {
            return Err(syn::Error::new_spanned(
                attr.path(),
                "AgentOutput: `#[tool(...)]` does not apply to output types (did you mean #[derive(AgentTool)]?)",
            ));
        }
    }
    let _ = Meta::List; // touch `Meta` to keep the import live across rustc versions

    let struct_ident = input.ident;

    let out = quote! {
        impl #struct_ident {
            /// Same as `Self::schema()` — repeated here so callers can use a
            /// single name (`output_schema`) regardless of whether the type is
            /// being used as a tool param or an agent output.
            pub fn output_schema() -> ::agent::Schema {
                <Self>::schema()
            }

            /// Parse + validate a raw JSON string against this type's
            /// schema. Returns `AgentError::MalformedLLMResponse` for
            /// non-JSON input, `AgentError::ValidationFailed` for shape
            /// mismatches or deserialization failures.
            pub fn parse_response(raw: &str) -> ::agent::AgentResult<Self>
            where
                Self: ::serde::de::DeserializeOwned,
            {
                if raw.trim().is_empty() {
                    return ::std::result::Result::Err(
                        ::agent::AgentError::MalformedLLMResponse(
                            "empty final reply".to_string(),
                        ),
                    );
                }
                let value: ::serde_json::Value = ::serde_json::from_str(raw)
                    .map_err(|e| ::agent::AgentError::MalformedLLMResponse(
                        ::std::format!("final reply is not valid JSON: {}", e),
                    ))?;
                <Self>::schema()
                    .validate(&value)
                    .map_err(|e| ::agent::AgentError::ValidationFailed(e.to_string()))?;
                ::serde_json::from_value(value)
                    .map_err(|e| ::agent::AgentError::ValidationFailed(
                        ::std::format!("structured output deserialization failed: {}", e),
                    ))
            }
        }
    };
    Ok(out)
}

// HANDWRITE-END

#[cfg(test)]
mod tests {
    use super::*;
    use quote::quote;
    use syn::parse_quote;

    fn out(input: DeriveInput) -> String {
        expand(input).unwrap().to_string().replace(' ', "")
    }

    fn err(input: DeriveInput) -> String {
        expand(input).unwrap_err().to_string()
    }

    fn tool_out(input: DeriveInput) -> String {
        expand_agent_tool(input)
            .unwrap()
            .to_string()
            .replace(' ', "")
    }

    fn tool_err(input: DeriveInput) -> String {
        expand_agent_tool(input).unwrap_err().to_string()
    }

    fn output_out(input: DeriveInput) -> String {
        expand_agent_output(input)
            .unwrap()
            .to_string()
            .replace(' ', "")
    }

    fn output_err(input: DeriveInput) -> String {
        expand_agent_output(input).unwrap_err().to_string()
    }

    // --- AgentSchema, `expand` ---

    #[test]
    fn schema_attribute_on_the_struct_errors() {
        // A container `#[schema(...)]` has no meaning yet, so it must not compile (#1097).
        for attr in [
            quote!(#[schema(description = "A person")]),
            quote!(#[schema(bogus_key = 1)]),
        ] {
            let input: DeriveInput = parse_quote! {
                #attr
                struct S { a: String }
            };
            assert!(err(input).contains("applies only to fields"));
        }
    }

    #[test]
    fn schema_self_referential_field_errors() {
        for ty in [
            quote!(Tree),
            quote!(Vec<Tree>),
            quote!(Option<Tree>),
            quote!(Option<Vec<Tree>>),
            quote!(Vec<Self>),
            quote!(self::Tree),
            quote!(Vec<self::Tree>),
            quote!(Option<Vec<self::Tree>>),
        ] {
            let input: DeriveInput = parse_quote! {
                struct Tree { name: String, children: #ty }
            };
            let e = err(input);
            assert!(e.contains("cannot have the type of its own struct"), "{e}");
        }
    }

    #[test]
    fn schema_field_with_same_last_segment_is_not_self_reference() {
        let input: DeriveInput = parse_quote! {
            struct Config { legacy: v1::Config, more: Vec<other::Config>, opt: Option<crate::old::Config> }
        };
        let o = out(input);
        assert!(o.contains("<v1::Config>::schema()"), "{o}");
    }

    #[test]
    fn schema_crate_and_super_paths_to_the_same_struct_are_not_detected() {
        // A limit in docs/limits.md: these paths pass the derive, so `schema()`
        // overflows the stack at run time.
        for ty in [
            quote!(crate::Tree),
            quote!(super::Tree),
            quote!(Vec<crate::Tree>),
        ] {
            let input: DeriveInput = parse_quote! {
                struct Tree { children: #ty }
            };
            assert!(out(input).contains("schema()"));
        }
    }

    #[test]
    fn schema_field_of_another_type_is_not_self_reference() {
        let input: DeriveInput = parse_quote! {
            struct Tree { children: Vec<Leaf> }
        };
        assert!(out(input).contains("Leaf"));
        assert!(!refers_to_struct(
            &parse_quote!((i32, i32)),
            &parse_quote!(Tree)
        ));
    }

    #[test]
    fn schema_primitives_map() {
        let input: DeriveInput = parse_quote! {
            struct S {
                a: String, b: bool, c: f32, d: f64, e: i8, f: i16, g: i32, h: i64,
                i: isize, j: u8, k: u16, l: u32, m: u64, n: usize,
            }
        };
        let s = out(input);
        assert!(s.contains(".field(\"a\",::agent::Schema::string())"), "{s}");
        assert!(
            s.contains(".field(\"b\",::agent::Schema::boolean())"),
            "{s}"
        );
        assert!(s.contains(".field(\"c\",::agent::Schema::number())"), "{s}");
        assert!(
            s.contains(".field(\"e\",::agent::Schema::integer())"),
            "{s}"
        );
        assert!(
            s.contains(".required(&[\"a\",\"b\",\"c\",\"d\",\"e\",\"f\",\"g\",\"h\",\"i\",\"j\",\"k\",\"l\",\"m\",\"n\"])"),
            "{s}"
        );
    }

    #[test]
    fn schema_vec_and_option() {
        let input: DeriveInput = parse_quote! {
            struct S { a: Vec<String>, b: Option<i32>, c: Vec<Option<Vec<u8>>> }
        };
        let s = out(input);
        assert!(
            s.contains("::agent::Schema::array(::agent::Schema::string())"),
            "{s}"
        );
        assert!(
            s.contains(".field(\"b\",::agent::Schema::optional(::agent::Schema::integer()))"),
            "{s}"
        );
        assert!(
            s.contains("::agent::Schema::array(::agent::Schema::optional(::agent::Schema::array(::agent::Schema::integer())))"),
            "{s}"
        );
        assert!(s.contains(".required(&[\"a\",\"c\"])"), "{s}");
    }

    #[test]
    fn schema_std_option_path() {
        let input: DeriveInput = parse_quote! {
            struct S { a: std::option::Option<String> }
        };
        let s = out(input);
        assert!(
            s.contains("::agent::Schema::optional(::agent::Schema::string())"),
            "{s}"
        );
        assert!(s.contains(".required(&[])"), "{s}");
    }

    #[test]
    fn schema_bare_path_calls_schema_method() {
        let input: DeriveInput = parse_quote! {
            struct S { a: Address }
        };
        let s = out(input);
        assert!(s.contains("<Address>::schema()"), "{s}");
        assert!(s.contains(".required(&[\"a\"])"), "{s}");
    }

    #[test]
    fn schema_attrs_emit_calls() {
        let input: DeriveInput = parse_quote! {
            struct S {
                #[schema(description = "hi", min_length = 2, max_length = 9)]
                a: String,
                #[schema(ge = 1, le = 10)]
                b: Option<i32>
            }
        };
        let s = out(input);
        assert!(s.contains(".description(\"hi\")"), "{s}");
        assert!(s.contains(".min_length(2usize)"), "{s}");
        assert!(s.contains(".max_length(9usize)"), "{s}");
        assert!(s.contains(".minimum(1.0)"), "{s}");
        assert!(s.contains(".maximum(10.0)"), "{s}");
    }

    #[test]
    fn length_constraint_on_non_string_is_an_error() {
        let input: DeriveInput = parse_quote! {
            struct S { #[schema(min_length = 1, max_length = 3)] ids: Vec<String> }
        };
        assert!(err(input).contains("apply only to `String` fields"));
        let input: DeriveInput = parse_quote! {
            struct S { #[schema(max_length = 3)] n: i32 }
        };
        assert!(err(input).contains("apply only to `String` fields"));
    }

    #[test]
    fn number_constraint_on_non_number_is_an_error() {
        let input: DeriveInput = parse_quote! {
            struct S { #[schema(ge = 0)] name: String }
        };
        assert!(err(input).contains("apply only to number fields"));
        let input: DeriveInput = parse_quote! {
            struct S { #[schema(le = 5)] xs: Vec<i32> }
        };
        assert!(err(input).contains("apply only to number fields"));
    }

    #[test]
    fn non_finite_numeric_constraint_is_an_error_not_a_panic() {
        let input: DeriveInput = parse_quote! {
            struct S { #[schema(le = 1e999)] x: f64 }
        };
        assert!(err(input).contains("must be finite"));
    }

    #[test]
    fn schema_attrs_minimum_maximum_float_keys() {
        let input: DeriveInput = parse_quote! {
            struct S { #[schema(minimum = 0.5, maximum = 2.5)] a: f64 }
        };
        let s = out(input);
        assert!(s.contains(".minimum(0.5)"), "{s}");
        assert!(s.contains(".maximum(2.5)"), "{s}");
    }

    #[test]
    fn schema_attrs_accept_negative_bounds() {
        let input: DeriveInput = parse_quote! {
            struct S { #[schema(ge = -90, le = 90)] a: f64, #[schema(minimum = -0.5)] b: f64 }
        };
        let s = out(input);
        assert!(s.contains(".minimum(-90.0)"), "{s}");
        assert!(s.contains(".maximum(90.0)"), "{s}");
        assert!(s.contains(".minimum(-0.5)"), "{s}");
    }

    #[test]
    fn schema_rejects_negated_non_literal_bound() {
        let input: DeriveInput = parse_quote! {
            struct S { #[schema(ge = -"x")] a: i32 }
        };
        assert_eq!(
            err(input),
            "#[schema(...)] numeric constraints must be numeric literals"
        );
    }

    #[test]
    fn schema_unrelated_attribute_is_skipped() {
        let input: DeriveInput = parse_quote! {
            struct S { #[doc = "x"] #[schema(description = "d")] a: String }
        };
        let s = out(input);
        assert!(s.contains(".description(\"d\")"), "{s}");
    }

    #[test]
    fn schema_serde_rename_and_rename_all() {
        let input: DeriveInput = parse_quote! {
            #[derive(Debug)]
            #[serde(rename_all = "camelCase", deny_unknown_fields, rename = "Other")]
            struct S {
                user_name: String,
                #[serde(rename = "id")]
                user_id: i64,
                #[serde(default, default = "f", alias = "x", bound(serialize = "T: X"))]
                r#type: Option<String>,
                #[serde(crate::x)]
                last_seen_at: i64,
            }
        };
        let s = out(input);
        assert!(s.contains(".field(\"userName\","), "{s}");
        assert!(s.contains(".field(\"id\","), "{s}");
        assert!(s.contains(".field(\"type\","), "{s}");
        assert!(s.contains(".field(\"lastSeenAt\","), "{s}");
        assert!(
            s.contains(".required(&[\"userName\",\"id\",\"lastSeenAt\"])"),
            "{s}"
        );
    }

    #[test]
    fn schema_without_serde_keeps_raw_identifier_unraw() {
        let input: DeriveInput = parse_quote! { struct S { r#type: String } };
        let s = out(input);
        assert!(s.contains(".field(\"type\","), "{s}");
    }

    #[test]
    fn rename_rules_match_serde() {
        let cases = [
            ("lowercase", "user_name_2", "user_name_2"),
            ("snake_case", "user_name", "user_name"),
            ("UPPERCASE", "user_name", "USER_NAME"),
            ("SCREAMING_SNAKE_CASE", "user_name", "USER_NAME"),
            ("PascalCase", "user_name", "UserName"),
            ("camelCase", "user_name", "userName"),
            ("camelCase", "_user", "user"),
            ("camelCase", "__", ""),
            ("kebab-case", "user_name", "user-name"),
            ("SCREAMING-KEBAB-CASE", "user_name", "USER-NAME"),
        ];
        for (rule, field, want) in cases {
            let lit = syn::LitStr::new(rule, proc_macro2::Span::call_site());
            assert_eq!(apply_rename_rule(&lit, field).unwrap(), want, "{rule}");
        }
    }

    #[test]
    fn schema_rejects_unknown_rename_rule() {
        let input: DeriveInput = parse_quote! {
            #[serde(rename_all = "Train-Case")]
            struct S { a: String }
        };
        assert!(err(input).starts_with("unknown rename rule `rename_all = \"Train-Case\"`"),);
    }

    #[test]
    fn schema_rejects_unsupported_serde_container_key() {
        let input: DeriveInput = parse_quote! {
            #[serde(tag = "kind")]
            struct S { a: String }
        };
        assert_eq!(
            err(input),
            "AgentSchema does not support `#[serde(tag)]`: the schema cannot show the JSON shape it gives"
        );
    }

    #[test]
    fn schema_rejects_unsupported_serde_field_key() {
        let input: DeriveInput = parse_quote! {
            struct S { #[serde(flatten)] a: Address }
        };
        assert_eq!(
            err(input),
            "AgentSchema does not support `#[serde(flatten)]`: the schema cannot show the JSON shape it gives"
        );
    }

    #[test]
    fn schema_rejects_split_serde_rename() {
        let input: DeriveInput = parse_quote! {
            struct S { #[serde(rename(serialize = "a", deserialize = "b"))] a: String }
        };
        assert_eq!(
            err(input),
            "AgentSchema supports only `#[serde(rename = \"...\")]`: separate serialize and deserialize names are not supported"
        );
    }

    #[test]
    fn schema_rejects_non_string_serde_rename() {
        let input: DeriveInput = parse_quote! {
            struct S { #[serde(rename = 5)] a: String }
        };
        assert_eq!(err(input), "expected string literal");
    }

    #[test]
    fn schema_rejects_tuple_struct() {
        let input: DeriveInput = parse_quote! { struct S(i32); };
        assert_eq!(
            err(input),
            "AgentSchema can only be derived for structs with named fields (tuple structs are not supported)"
        );
    }

    #[test]
    fn schema_rejects_unit_struct() {
        let input: DeriveInput = parse_quote! { struct S; };
        assert_eq!(
            err(input),
            "AgentSchema can only be derived for structs with named fields (unit structs are not supported)"
        );
    }

    #[test]
    fn schema_rejects_enum() {
        let input: DeriveInput = parse_quote! { enum E { A } };
        assert_eq!(
            err(input),
            "AgentSchema can only be derived for structs with named fields (enums are not supported)"
        );
    }

    #[test]
    fn schema_rejects_union() {
        let input: DeriveInput = parse_quote! { union U { a: u32 } };
        assert_eq!(
            err(input),
            "AgentSchema can only be derived for structs (unions are not supported)"
        );
    }

    #[test]
    fn schema_rejects_unknown_key() {
        let input: DeriveInput = parse_quote! {
            struct S { #[schema(foo = 1)] a: String }
        };
        assert_eq!(
            err(input),
            "unsupported #[schema(...)] key `foo` — expected `description`, `min_length`, `max_length`, `minimum`/`ge`, or `maximum`/`le`"
        );
    }

    #[test]
    fn schema_rejects_non_string_description() {
        let input: DeriveInput = parse_quote! {
            struct S { #[schema(description = 5)] a: String }
        };
        assert_eq!(
            err(input),
            "#[schema(...)] `description` must be a string literal"
        );
    }

    #[test]
    fn schema_rejects_non_int_length() {
        let input: DeriveInput = parse_quote! {
            struct S { #[schema(min_length = "x")] a: String }
        };
        assert_eq!(
            err(input),
            "#[schema(...)] length constraints must be unsigned integer literals"
        );
    }

    #[test]
    fn schema_rejects_non_numeric_minimum() {
        let input: DeriveInput = parse_quote! {
            struct S { #[schema(ge = "x")] a: i32 }
        };
        assert_eq!(
            err(input),
            "#[schema(...)] numeric constraints must be numeric literals"
        );
    }

    #[test]
    fn schema_rejects_generic_non_vec_option() {
        let input: DeriveInput = parse_quote! {
            struct S { a: HashMap<String, i32> }
        };
        assert_eq!(
            err(input),
            "AgentSchema: generic field types other than `Vec<T>` / `Option<T>` are not supported (this includes HashMap and BTreeMap)."
        );
    }

    #[test]
    fn schema_rejects_tuple_field() {
        let input: DeriveInput = parse_quote! {
            struct S { a: (i32, i32) }
        };
        assert_eq!(
            err(input),
            "AgentSchema: unsupported field type. Supported: primitives (String, char, i*, u*, f32, f64, bool), `Vec<T>`, `Option<T>`, and named user-defined types that also derive `AgentSchema`. Unsupported: tuples, references, slices, function pointers, trait objects."
        );
    }

    #[test]
    fn schema_rejects_reference_field() {
        let input: DeriveInput = parse_quote! {
            struct S { a: &'static str }
        };
        assert_eq!(
            err(input),
            "AgentSchema: unsupported field type. Supported: primitives (String, char, i*, u*, f32, f64, bool), `Vec<T>`, `Option<T>`, and named user-defined types that also derive `AgentSchema`. Unsupported: tuples, references, slices, function pointers, trait objects."
        );
    }

    #[test]
    fn schema_rejects_path_with_qself() {
        let input: DeriveInput = parse_quote! {
            struct S { a: <T as Tr>::X }
        };
        assert_eq!(
            err(input),
            "AgentSchema: unsupported field type. Supported: primitives (String, char, i*, u*, f32, f64, bool), `Vec<T>`, `Option<T>`, and named user-defined types that also derive `AgentSchema`. Unsupported: tuples, references, slices, function pointers, trait objects."
        );
    }

    #[test]
    fn schema_rejects_non_ident_attr_key() {
        let input: DeriveInput = parse_quote! {
            struct S { #[schema(a::b = 1)] a: String }
        };
        assert_eq!(
            err(input),
            "unsupported #[schema(...)] key `` — expected `description`, `min_length`, `max_length`, `minimum`/`ge`, or `maximum`/`le`"
        );
    }

    #[test]
    fn schema_attr_without_arguments_errors() {
        let input: DeriveInput = parse_quote! {
            struct S { #[schema] a: String }
        };
        assert_eq!(
            err(input),
            "expected attribute arguments in parentheses: #[schema(...)]"
        );
    }

    #[test]
    fn extract_generic_inner_cases() {
        let lifetime_only: Type = parse_quote!(Option<'a>);
        assert!(extract_generic_inner(&lifetime_only, "Option").is_none());

        let wrong_wrapper: Type = parse_quote!(Vec<i32>);
        assert!(extract_generic_inner(&wrong_wrapper, "Option").is_none());

        let reference: Type = parse_quote!(&'static str);
        assert!(extract_generic_inner(&reference, "Option").is_none());

        let bare: Type = parse_quote!(Option);
        assert!(extract_generic_inner(&bare, "Option").is_none());

        let wrapped: Type = parse_quote!(Option<String>);
        let inner =
            extract_generic_inner(&wrapped, "Option").expect("Option<String> has an inner type");
        assert_eq!(quote!(#inner).to_string(), "String");
    }

    #[test]
    fn inner_schema_expr_path_without_segments_calls_schema() {
        // The parser never makes this type; a hand-built `syn` tree can.
        let empty: Type = Type::Path(TypePath {
            qself: None,
            path: syn::Path {
                leading_colon: None,
                segments: syn::punctuated::Punctuated::new(),
            },
        });
        let expr = inner_schema_expr(&empty).expect("an empty path is a bare path");
        assert_eq!(expr.to_string().replace(' ', ""), "<>::schema()");
    }

    #[test]
    fn primitive_for_cases() {
        assert_eq!(primitive_for(&parse_quote!(String)), Some("string"));
        assert_eq!(primitive_for(&parse_quote!(bool)), Some("boolean"));
        assert_eq!(primitive_for(&parse_quote!(f64)), Some("number"));
        assert_eq!(primitive_for(&parse_quote!(usize)), Some("integer"));
        assert_eq!(primitive_for(&parse_quote!(u128)), Some("integer"));
        assert_eq!(primitive_for(&parse_quote!(i128)), Some("integer"));
        let schema = |ty: Type| inner_schema_expr(&ty).unwrap().to_string();
        let schema = schema(parse_quote!(char)).replace(' ', "");
        assert_eq!(
            schema,
            "::agent::Schema::string().min_length(1).max_length(1)"
        );
        assert_eq!(primitive_for(&parse_quote!(String<T>)), None);
        assert_eq!(primitive_for(&parse_quote!(Foo)), None);
        assert_eq!(primitive_for(&parse_quote!(&str)), None);
    }

    // --- AgentTool, `expand_agent_tool` ---

    #[test]
    fn tool_ok_emits_constants() {
        let input: DeriveInput = parse_quote! {
            #[tool(name = "n", description = "d")]
            struct S { a: String }
        };
        let s = tool_out(input);
        assert!(s.contains("pubconstTOOL_NAME:&'staticstr=\"n\";"), "{s}");
        assert!(
            s.contains("pubconstTOOL_DESCRIPTION:&'staticstr=\"d\";"),
            "{s}"
        );
        assert!(s.contains("pubfntool_parameters_json()"), "{s}");
    }

    #[test]
    fn tool_ok_attributes_in_either_order_and_other_attrs_skipped() {
        let input: DeriveInput = parse_quote! {
            #[derive(Debug)]
            #[tool(description = "d", name = "n")]
            struct S { a: i32 }
        };
        let s = tool_out(input);
        assert!(s.contains("pubconstTOOL_NAME:&'staticstr=\"n\";"), "{s}");
        assert!(
            s.contains("pubconstTOOL_DESCRIPTION:&'staticstr=\"d\";"),
            "{s}"
        );
        assert!(s.contains("pubfntool_parameters_json()"), "{s}");
    }

    #[test]
    fn tool_rejects_tuple_struct() {
        let input: DeriveInput = parse_quote! {
            #[tool(name = "n", description = "d")]
            struct S(i32);
        };
        assert_eq!(
            tool_err(input),
            "AgentTool can only be derived for structs with named fields"
        );
    }

    #[test]
    fn tool_rejects_enum() {
        let input: DeriveInput = parse_quote! {
            #[tool(name = "n", description = "d")]
            enum E { A }
        };
        assert_eq!(
            tool_err(input),
            "AgentTool can only be derived for structs with named fields"
        );
    }

    #[test]
    fn tool_missing_attribute() {
        let input: DeriveInput = parse_quote! {
            struct S { a: i32 }
        };
        assert_eq!(
            tool_err(input),
            "AgentTool: missing `#[tool(name = \"...\", description = \"...\")]` attribute on the struct"
        );
    }

    #[test]
    fn tool_missing_description() {
        let input: DeriveInput = parse_quote! {
            #[tool(name = "n")]
            struct S { a: i32 }
        };
        assert_eq!(
            tool_err(input),
            "AgentTool: missing `description = \"...\"` in `#[tool(...)]`"
        );
    }

    #[test]
    fn tool_missing_name_only_description_given() {
        let input: DeriveInput = parse_quote! {
            #[tool(description = "d")]
            struct S { a: i32 }
        };
        assert_eq!(
            tool_err(input),
            "AgentTool: missing `#[tool(name = \"...\", description = \"...\")]` attribute on the struct"
        );
    }

    #[test]
    fn tool_rejects_non_string_value() {
        let input: DeriveInput = parse_quote! {
            #[tool(name = 5, description = "d")]
            struct S { a: i32 }
        };
        assert_eq!(
            tool_err(input),
            "#[tool(...)] arguments must be string literals (name = \"...\", description = \"...\")"
        );
    }

    #[test]
    fn tool_rejects_unknown_key() {
        let input: DeriveInput = parse_quote! {
            #[tool(name = "n", description = "d", extra = "x")]
            struct S { a: i32 }
        };
        assert_eq!(
            tool_err(input),
            "unsupported #[tool(...)] key `extra` — expected `name` or `description`"
        );
    }

    // --- AgentOutput, `expand_agent_output` ---

    #[test]
    fn output_ok_emits_parse_response() {
        let input: DeriveInput = parse_quote! {
            struct S { a: String }
        };
        let s = output_out(input);
        assert!(s.contains("pubfnoutput_schema()->::agent::Schema"), "{s}");
        assert!(
            s.contains("pubfnparse_response(raw:&str)->::agent::AgentResult<Self>"),
            "{s}"
        );
        assert!(s.contains("emptyfinalreply"), "{s}");
    }

    #[test]
    fn output_rejects_tuple_struct() {
        let input: DeriveInput = parse_quote! { struct S(i32); };
        assert_eq!(
            output_err(input),
            "AgentOutput can only be derived for structs with named fields"
        );
    }

    #[test]
    fn output_rejects_enum() {
        let input: DeriveInput = parse_quote! { enum E { A } };
        assert_eq!(
            output_err(input),
            "AgentOutput can only be derived for structs with named fields"
        );
    }

    #[test]
    fn output_rejects_tool_attribute() {
        let input: DeriveInput = parse_quote! {
            #[tool(name = "n", description = "d")]
            struct S { a: i32 }
        };
        assert_eq!(
            output_err(input),
            "AgentOutput: `#[tool(...)]` does not apply to output types (did you mean #[derive(AgentTool)]?)"
        );
    }

    #[test]
    fn output_ignores_other_attributes() {
        let input: DeriveInput = parse_quote! {
            #[derive(Debug)]
            struct S { a: i32 }
        };
        assert!(expand_agent_output(input).is_ok());
    }
}
