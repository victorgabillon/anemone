//! Optional synchronous JSON-lines example. No Python/Torch linkage or engine change.
#[path = "support/controlled_search.rs"]
mod controlled;
#[path = "support/morpion_features.rs"]
mod features;
#[path = "support/evaluation_frames.rs"]
mod frames;
#[path = "support/mod.rs"]
mod table;
use anemone::{EvaluationBatch, NodeHandle, Search};
use atomheart::morpion::Morpion;
use serde_json::{Value as J, json};
use std::io::{BufRead, Write};
use std::time::Instant;

fn read(input: &mut impl BufRead) -> J {
    // Bounded development protocol, not an unbounded line reader or public RPC server.
    let mut line = String::new();
    let mut limited = std::io::Read::take(&mut *input, 16 * 1024 * 1024 + 1);
    assert!(
        limited.read_line(&mut line).unwrap() > 0,
        "inference peer closed"
    );
    assert!(
        line.len() <= 16 * 1024 * 1024 && line.ends_with('\n'),
        "oversized/incomplete response"
    );
    serde_json::from_str(&line).unwrap()
}
fn send(output: &mut impl Write, value: &J) {
    serde_json::to_writer(&mut *output, value).unwrap();
    output.write_all(b"\n").unwrap();
    output.flush().unwrap();
}
fn main() {
    let stdin = std::io::stdin();
    let stdout = std::io::stdout();
    let mut input = stdin.lock();
    let mut output = stdout.lock();
    let config = read(&mut input);
    assert_eq!(config["profile"], "native-neural-frame-v1");
    let session = config["session"].as_str().unwrap();
    assert!(!session.is_empty());
    let mut frame = frames::Frames::default();
    let mut previous_root: Option<NodeHandle> = None;
    let (mut epoch, mut sequence) = (0_u64, 0_u64);
    let (mut frame_s, mut feature_s, mut conversion_s, mut wire_wait_s) = (0.0, 0.0, 0.0, 0.0);
    let mut predictions = 0;
    let mut provider = |search: &Search<Morpion>, batch: &EvaluationBatch, offset: f64| {
        if previous_root != Some(search.root()) {
            epoch += 1;
            previous_root = Some(search.root());
        }
        sequence += 1;
        let started = Instant::now();
        frame.update(search);
        frame_s += started.elapsed().as_secs_f64();
        let rows: Vec<_> = batch.tickets.iter().map(|t| {
            let n = search.node(t.node()).unwrap();
            let started = Instant::now();
            let physical = frame.state(search, t.node());
            frame_s += started.elapsed().as_secs_f64();
            let started = Instant::now();
            let f = features::extract(&physical);
            feature_s += started.elapsed().as_secs_f64();
            let started = Instant::now();
            let projected = features::subset(config["subset"].as_str().unwrap(), &f).unwrap();
            let row = json!({
                "key": [n.depth(), n.state().played_lines().iter().map(|l| l.tuple()).collect::<Vec<_>>(), n.state().points()],
                "points": physical.points(),
                "lines": physical.played_lines().iter().map(|l| l.tuple()).collect::<Vec<_>>(),
                "features": f.as_slice(), "input": projected,
            });
            conversion_s += started.elapsed().as_secs_f64();
            row
        }).collect();
        predictions += rows.len();
        let identity = json!({
            "session": session, "epoch": epoch, "request": sequence,
            "batch": batch.id(), "generation": search.evaluator_generation(),
            "tickets": batch.tickets.iter().map(|t| [u64::from(t.node().index()), t.revision(), t.generation()]).collect::<Vec<_>>(),
        });
        let request = json!({"kind":"evaluate","identity":identity,"offset":offset,"rows":rows});
        let started = Instant::now();
        send(&mut output, &request);
        let scores = loop {
            let reply = read(&mut input);
            let scores = reply["scores"]
                .as_array()
                .and_then(|v| v.iter().map(J::as_f64).collect::<Option<Vec<_>>>());
            if reply["identity"] != identity
                || scores.as_ref().is_none_or(|v| {
                    v.len() != batch.tickets.len() || v.iter().any(|x| !x.is_finite())
                })
            {
                send(&mut output, &json!({"kind":"rejected","identity":identity}));
                continue;
            }
            break scores.unwrap();
        };
        wire_wait_s += started.elapsed().as_secs_f64();
        scores
    };
    let started = Instant::now();
    let mut timing = controlled::Timings::default();
    let trace = controlled::run_with(
        &config["case"],
        config["restore"] == true,
        &mut provider,
        &mut timing,
    );
    let _shared = (
        controlled::run as fn(&J, bool) -> J,
        controlled::summary as fn(&J) -> J,
        controlled::parallel as fn(&J) -> J,
    );
    let peak_rss_kib = std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|line| line.starts_with("VmHWM:"))
                .and_then(|line| line.split_whitespace().nth(1))
                .and_then(|v| v.parse::<u64>().ok())
        });
    send(
        &mut output,
        &json!({"kind": "done", "trace": trace, "metrics": {
            "total_s": started.elapsed().as_secs_f64(), "search_s": timing.search,
            "apply_backup_s": timing.apply, "snapshot_s": timing.snapshot,
            "restore_s": timing.restore, "frame_s": frame_s, "features_s": feature_s,
            "row_conversion_s": conversion_s, "wire_wait_including_python_s": wire_wait_s,
            "predictions": predictions, "requests": sequence, "peak_rss_kib": peak_rss_kib,
        }}),
    );
}
