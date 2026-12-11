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
