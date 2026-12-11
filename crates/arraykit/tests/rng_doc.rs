//! The `KitRng` doc names the real generator: a 128-bit state, not PCG32.

#[test]
fn kit_rng_doc_does_not_claim_a_64_bit_state() {
    let src = include_str!("../src/array/random.rs");
    assert!(
        !src.contains("64-bit state"),
        "the doc names a 64-bit state"
    );
    assert!(
        src.contains("128-bit state"),
        "the doc must name the 128-bit state"
    );
}

#[test]
fn poisson_docs_name_ptrs_and_the_saturation_limit() {
    let coverage = include_str!("../../../docs/reference-coverage.md");
    assert!(
        !coverage.contains("normal approximation in KitRng"),
        "the coverage row names the old normal approximation"
    );
    let reference = include_str!("reference_ndarray.rs");
    assert!(
        !reference.contains("takes the normal approximation"),
        "the test comment names the old normal approximation"
    );
    let src = include_str!("../src/array/random.rs");
    assert!(
        !src.contains("exact for every `lambda`"),
        "the poisson doc claims an exact draw for every lambda"
    );
    assert!(
        src.contains("saturates to `u64::MAX`"),
        "the poisson doc must name the saturation limit"
    );
    assert!(
        !src.contains("`u64::MAX`, the same as an infinite `lambda`"),
        "the poisson doc says that a finite lambda above 2^53 saturates"
    );
}
