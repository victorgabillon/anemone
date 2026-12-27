//! Small declarative game used only by examples and conformance tests.
#![allow(dead_code)]
use anemone::Search;
use std::{collections::BTreeMap, convert::Infallible};
use valanga::{Game, Solo, Status, Transition};

#[derive(Debug)]
pub struct Position {
    pub name: String,
    pub estimate: f64,
    pub terminal: Option<f64>,
}

pub struct TableGame {
    pub rows: BTreeMap<String, serde_json::Value>,
}
impl TableGame {
    pub fn from_fixture(fixture: &serde_json::Value) -> Self {
        Self {
            rows: fixture["nodes"]
                .as_array()
                .unwrap()
                .iter()
                .map(|n| (n["id"].as_str().unwrap().to_owned(), n.clone()))
                .collect(),
        }
    }
    pub fn position(&self, name: &str) -> Position {
        let row = &self.rows[name];
        Position {
            name: name.to_owned(),
            estimate: row["estimate"].as_f64().unwrap_or(0.0),
            terminal: row["terminal"].as_f64(),
        }
    }
}
impl Game for TableGame {
    type State = Position;
    type Action = String;
    type Key = String;
    type Player = Solo;
    type Outcome = ();
    type Error = Infallible;
    fn identity(&self, state: &Position) -> String {
        state.name.clone()
    }
    fn status(&self, state: &Position) -> Status<Solo, ()> {
        if state.terminal.is_some() {
            Status::Terminal(())
        } else {
            Status::Active(Solo)
        }
    }
    fn legal_actions(&self, state: &Position, out: &mut Vec<String>) -> Result<(), Infallible> {
        out.clear();
        if let Some(children) = self.rows[&state.name]["children"].as_array() {
            out.extend(children.iter().map(|e| e[0].as_str().unwrap().to_owned()));
        }
        Ok(())
    }
    fn transition(
        &self,
        state: &Position,
        action: &String,
    ) -> Result<Transition<Position>, Infallible> {
        let row = self.rows[&state.name]["children"]
            .as_array()
            .unwrap()
            .iter()
            .find(|e| e[0].as_str() == Some(action.as_str()))
            .unwrap();
        Ok(Transition {
            state: self.position(row[1].as_str().unwrap()),
        })
    }
}
pub fn fixture(name: &str) -> serde_json::Value {
    serde_json::from_str(match name {
        "seven" => include_str!("../../../specs/fixtures/seven-exact.json"),
        "uniform" => include_str!("../../../specs/fixtures/python-uniform.json"),
        "diamond" => include_str!("../../../specs/fixtures/diamond.json"),
        "parallel" => include_str!("../../../specs/fixtures/parallel-edges.json"),
        _ => panic!("unknown fixture"),
    })
    .unwrap()
}
pub fn search(fixture: &serde_json::Value) -> Search<TableGame> {
    let game = TableGame::from_fixture(fixture);
    let root = game.position("root");
    Search::new(game, root, |s, _| s.terminal.unwrap()).unwrap()
}
pub fn exact(search: &mut Search<TableGame>) {
    search.evaluate_pending(|s, _| s.estimate).unwrap();
}
pub fn python_profile(search: &mut Search<TableGame>) {
    search
        .evaluate_pending(|s, depth| (1.0_f64 / 0.99999999).powf(f64::from(depth)) * s.estimate)
        .unwrap();
}
