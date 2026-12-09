//! Build a table, filter it, group it, sort it, and write it to CSV and back.
//!
//! Run with `cargo run -p faberline-frame --example sales_report`.

use frame::{DataFrame, Series};

fn main() {
    let sales = DataFrame::from_columns(vec![
        (
            "region",
            Series::new(vec!["north", "south", "north", "east", "south", "east"]),
        ),
        ("units", Series::new(vec![14_i64, 3, 8, 20, 15, 1])),
        ("price", Series::new(vec![2.5, 4.0, 2.5, 1.0, 4.0, 1.0])),
    ])
    .expect("columns have the same length");
    assert_eq!(sales.shape(), (6, 3));

    // Keep the rows with more than 5 units.
    let units = sales.col("units").expect("units column");
    let mask: Vec<bool> = units
        .values()
        .iter()
        .map(|v| v.as_int().expect("integer") > 5)
        .collect();
    let big = sales
        .filter(&mask)
        .expect("mask has one value for each row");
    assert_eq!(big.nrows(), 4);

    // Total units for each region, largest first.
    let totals = big
        .select(&["region", "units"])
        .expect("columns exist")
        .groupby(&["region"])
        .expect("region column")
        .sum()
        .expect("units are numeric")
        .sort_values("units", false)
        .expect("units column");
    let regions: Vec<&str> = totals
        .col("region")
        .expect("region column")
        .values()
        .iter()
        .map(|v| v.as_str().expect("string"))
        .collect();
    let sums: Vec<f64> = totals
        .col("units")
        .expect("units column")
        .values()
        .iter()
        .map(|v| v.as_float().expect("number"))
        .collect();
    assert_eq!(regions, ["north", "east", "south"]);
    println!("units by region: {regions:?} {sums:?}");
    assert_eq!(sums, [22.0, 20.0, 15.0]);

    // Write the result to CSV and read it back.
    let path = std::env::temp_dir().join(format!("kit-sales-report-{}.csv", std::process::id()));
    totals.to_csv(&path).expect("write CSV");
    let back = DataFrame::read_csv(&path).expect("read CSV");
    std::fs::remove_file(&path).expect("remove temp file");
    assert_eq!(back.shape(), totals.shape());
    assert_eq!(back.columns(), totals.columns());

    println!("ok");
}
