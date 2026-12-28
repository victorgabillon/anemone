//! JSON-lines differential driver for the optional default entity/relations recipe.
#[path = "support/morpion_entity_features.rs"]
mod features;
use atomheart::morpion::{Line, State, Variant};
use serde_json::{Value, json};
use std::io::{self, BufRead};

fn convert(value: Value) -> Result<Value, String> {
    let variant = match value["variant"].as_str() {
        Some("5T") => Variant::Touching5T,
        Some("5D") => Variant::Disjoint5D,
        _ => return Err("variant must be 5T or 5D".into()),
    };
    let points: Vec<(i32, i32)> =
        serde_json::from_value(value["points"].clone()).map_err(|e| e.to_string())?;
    let raw_lines: Vec<(i32, i32, i32, i32)> =
        serde_json::from_value(value["lines"].clone()).map_err(|e| e.to_string())?;
    let lines = raw_lines
        .into_iter()
        .map(|(x, y, xx, yy)| Line::new((x, y), (xx, yy)))
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| e.to_string())?;
    let state = State::from_geometry(variant, points, lines).map_err(|e| e.to_string())?;
    let maximum = value["max_tokens"].as_u64().unwrap_or(1536);
    let maximum = usize::try_from(maximum).map_err(|e| e.to_string())?;
    let result = features::extract(&state, maximum)?;
    Ok(json!({
        "rows": result.entities.len() / features::WIDTH,
        "entity_bits": result.entities.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        "relations": result.relations,
    }))
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    for line in io::stdin().lock().lines() {
        let value = serde_json::from_str(&line?)?;
        println!("{}", convert(value).map_err(io::Error::other)?);
    }
    Ok(())
}
