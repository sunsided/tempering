//! Tests of `Reading`.

use temper_san::FixedTemperature;
use temper_san::live::Reading;

/// Every energy and temperature type converts to the value it represents.
#[test]
fn readings_are_exact_for_representable_values() {
    assert_eq!(1.5_f64.reading().to_bits(), 1.5_f64.to_bits());
    assert_eq!(1.5_f32.reading().to_bits(), 1.5_f64.to_bits());
    assert_eq!((-7_i32).reading().to_bits(), (-7.0_f64).to_bits());
    assert_eq!(
        (1_i64 << 40).reading().to_bits(),
        1_099_511_627_776.0_f64.to_bits()
    );
    assert_eq!(
        FixedTemperature::from_integer(3).reading().to_bits(),
        3.0_f64.to_bits()
    );
    assert_eq!(
        FixedTemperature::from_bits(1 << 15).reading().to_bits(),
        0.5_f64.to_bits()
    );
}
