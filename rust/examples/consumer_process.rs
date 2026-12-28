//! Small persistent transport for comparing identical Session work with an optional binding.
// The process transport intentionally exposes a subset of the optional bridge API.
#[allow(dead_code)]
#[path = "support/neural_session.rs"]
mod session;
use serde_json::{Value as J, json};
use std::io::{BufRead, Read, Write};
fn main() {
    let mut current: Option<session::Session> = None;
    let mut out = std::io::stdout().lock();
    let mut input = std::io::stdin().lock();
    loop {
        let mut line = String::new();
        match input
            .by_ref()
            .take(16 * 1024 * 1024 + 1)
            .read_line(&mut line)
        {
            Ok(0) => break,
            Ok(_) if line.len() <= 16 * 1024 * 1024 && line.ends_with('\n') => (),
            _ => break,
        }
        let result = (|| -> Result<J, String> {
            if line.len() > 16 * 1024 * 1024 {
                return Err("oversized message".into());
            }
            let c: J = serde_json::from_str(&line).map_err(|e| e.to_string())?;
            if c["op"] == "new" {
                current = Some(session::Session::new(&c)?);
                return Ok(J::Null);
            }
            if c["op"] == "restore" {
                let b: Vec<u8> =
                    serde_json::from_value(c["bytes"].clone()).map_err(|e| e.to_string())?;
                current = Some(session::Session::restore(
                    &b,
                    c["contract"].as_str().ok_or("contract")?,
                    c["session"].as_str().ok_or("session")?,
                )?);
                return Ok(J::Null);
            }
            let s = current.as_mut().ok_or("no session")?;
            match c["op"].as_str().ok_or("op")? {
                "configure"=>{s.configure(&c["draws"])?;Ok(J::Null)},
                "request"=>Ok(s.request()?.map(|r|json!({"token":r.token,"rows":r.rows,"columns":r.columns,"data":r.data,"nodes":r.nodes,"depths":r.depths,"geometry":r.geometry,"entity_offsets":r.entity_offsets,"relations":r.relations,"relation_offsets":r.relation_offsets})).unwrap_or(J::Null)),
                "apply"=>{let scores:Vec<f32>=serde_json::from_value(c["scores"].clone()).map_err(|e|e.to_string())?;let nodes:Vec<u32>=serde_json::from_value(c["nodes"].clone()).map_err(|e|e.to_string())?;s.apply(c["token"].as_str().ok_or("token")?,&scores,&nodes)?;Ok(J::Null)},
                "advance"=>if c["stop_after"].is_null() { s.advance() } else { s.advance_until(Some(c["stop_after"].as_u64().ok_or("stop_after")? as usize)) },
                "cancel_inference"=>{s.cancel_inference();Ok(J::Null)},
                "recommendation"=>s.recommendation(),
                "replace"=>{s.replace(c["contract"].as_str().ok_or("contract")?)?;Ok(J::Null)},
                "refresh"=>{let ids:Vec<u32>=serde_json::from_value(c["nodes"].clone()).map_err(|e|e.to_string())?;s.refresh(c["epoch"].as_str().ok_or("epoch")?,&ids,c["limit"].as_u64().ok_or("limit")? as usize)?;Ok(J::Null)},
                "patch"=>{let ids:Vec<u32>=serde_json::from_value(c["nodes"].clone()).map_err(|e|e.to_string())?;let scores:Vec<f64>=serde_json::from_value(c["scores"].clone()).map_err(|e|e.to_string())?;s.patch(c["epoch"].as_str().ok_or("epoch")?,c["generation"].as_u64().ok_or("generation")?,&ids,&scores)?;Ok(J::Null)},
                "eligible"=>Ok(json!(s.eligible())),"observe"=>Ok(s.observe()),"metrics"=>Ok(s.metrics()),
                "snapshot"=>Ok(json!(s.snapshot()?)),_=>Err("unknown operation".into())
            }
        })();
        let reply = match result {
            Ok(value) => json!({"ok":value}),
            Err(error) => json!({"error":error}),
        };
        serde_json::to_writer(&mut out, &reply).unwrap();
        out.write_all(b"\n").unwrap();
        out.flush().unwrap();
    }
}
