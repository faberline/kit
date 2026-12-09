//! The option structs are `#[non_exhaustive]`. Code outside the crate builds
//! them with `new()` or `default()` and sets each public field with a setter.

use frame::frame::CsvOptions;
#[cfg(feature = "io-extra")]
use frame::frame::{JsonOptions, JsonOrient};

#[test]
fn csv_options_set_every_field() {
    let options = CsvOptions::new()
        .with_delimiter(';')
        .with_has_header(false)
        .with_quote('\'')
        .with_skip_blank_lines(false);

    assert_eq!(options.delimiter, ';');
    assert!(!options.has_header);
    assert_eq!(options.quote, '\'');
    assert!(!options.skip_blank_lines);
    assert_eq!(
        format!("{:?}", CsvOptions::new()),
        format!("{:?}", CsvOptions::default())
    );
}

#[cfg(feature = "io-extra")]
#[test]
fn json_options_set_every_field() {
    let options = JsonOptions::new()
        .with_orient(JsonOrient::Values)
        .with_pretty(true);

    assert_eq!(options.orient, JsonOrient::Values);
    assert!(options.pretty);
    assert_eq!(
        format!("{:?}", JsonOptions::new()),
        format!("{:?}", JsonOptions::default())
    );
}
