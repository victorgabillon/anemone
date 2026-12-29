//! The R8 structural comparator; integers exact, binary64 scores within 1e-12.
use serde_json::{Number, Value};

fn equal_numbers(x: &Number, y: &Number) -> bool {
    // Converting both sides to f64 loses integer identity above 2^53.
    match (x.is_f64(), y.is_f64()) {
        (false, false) => x == y,
        (true, true) => (x.as_f64().unwrap() - y.as_f64().unwrap()).abs() <= 1e-12,
        _ => {
            let (float, integer) = if x.is_f64() { (x, y) } else { (y, x) };
            let value = float.as_f64().unwrap();
            let exact = integer
                .as_u64()
                .map(i128::from)
                .unwrap_or_else(|| i128::from(integer.as_i64().unwrap()));
            value.fract() == 0.0 && value as i128 == exact
        }
    }
}

pub fn assert_close(a: &Value, b: &Value, path: &str) {
    match (a, b) {
        (Value::Number(x), Value::Number(y)) => {
            assert!(equal_numbers(x, y), "{path}: expected {x}, observed {y}");
        }
        (Value::Array(a), Value::Array(b)) => {
            assert_eq!(a.len(), b.len(), "{path} length");
            for (i, (a, b)) in a.iter().zip(b).enumerate() {
                assert_close(a, b, &format!("{path}[{i}]"));
            }
        }
        (Value::Object(a), Value::Object(b)) => {
            assert_eq!(a.len(), b.len(), "{path} fields");
            for (key, a) in a {
                assert_close(
                    a,
                    b.get(key).unwrap_or_else(|| panic!("{path}.{key} missing")),
                    &format!("{path}.{key}"),
                );
            }
        }
        _ => assert_eq!(a, b, "{path}"),
    }
}
