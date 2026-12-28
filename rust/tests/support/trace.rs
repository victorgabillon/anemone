//! The R8 structural comparator; integers exact, binary64 scores within 1e-12.
use serde_json::Value;

pub fn assert_close(a: &Value, b: &Value, path: &str) {
    match (a, b) {
        (Value::Number(x), Value::Number(y)) => {
            let exact = x.is_i64() || x.is_u64() || y.is_i64() || y.is_u64();
            let a = x.as_f64().unwrap();
            let b = y.as_f64().unwrap();
            assert!(
                if exact {
                    a == b
                } else {
                    (a - b).abs() <= 1e-12
                },
                "{path}: expected {x}, observed {y}"
            );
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
