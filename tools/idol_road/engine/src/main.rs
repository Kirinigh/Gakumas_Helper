use engine_core::master_pack::{build_pack_file, OPTIONAL_TABLES, REQUIRED_TABLES};
use engine_core::sim::FastEngine;
use engine_core::Master;
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::env;
use std::path::Path;
use std::sync::Arc;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

mod branches;
mod public;
mod replay;
mod search;
mod tower;

#[derive(Clone, Debug, Deserialize, Serialize, Eq, PartialEq, Hash)]
struct Move {
    action: i32,
    #[serde(default)]
    selects: Vec<Vec<usize>>,
}

#[derive(Deserialize)]
struct Request {
    setup: tower::Setup,
    seed: u32,
    command: String,
    #[serde(default)]
    moves: Vec<replay::Command>,
    #[serde(default)]
    candidates: Vec<u32>,
    #[serde(default)]
    observations: Vec<Observation>,
    budget: Option<search::Budget>,
}

#[derive(Deserialize)]
struct Observation {
    attribute: usize,
    hand: Vec<(String, i32)>,
}

fn agrees(tower: &tower::Tower, rows: &[Observation]) -> Result<bool> {
    let mut game: FastEngine = tower.start()?;
    for (index, row) in rows.iter().enumerate() {
        if index > 0 {
            game.step(-1)
                .map_err(|error| format!("采样复演失败 {error:?} {:?}", game.unmodeled()))?;
        }
        if game.is_finished()
            || game.unmodeled_len() > 0
            || game.turn() != (index + 1) as i32
            || tower.attribute(game.turn()) != row.attribute
            || game.hand_len() != row.hand.len()
        {
            return Ok(false);
        }
        for (slot, (id, grade)) in row.hand.iter().enumerate() {
            if game.hand_card_id(slot) != id || game.hand_card_up(slot) != *grade {
                return Ok(false);
            }
        }
    }
    Ok(true)
}

fn run(master: Arc<Master>, mut request: Request) -> Result<()> {
    request.setup.prepare(&master)?;
    match request.command.as_str() {
        "confirm" => {
            let mut matches = Vec::new();
            for seed in request.candidates {
                let tower = request.setup.board(master.clone(), seed)?;
                if agrees(&tower, &request.observations)? {
                    matches.push(seed);
                }
            }
            println!("{}", json!({"matches": matches}));
        }
        "replay" => {
            let tower = request.setup.board(master, request.seed)?;
            println!("{}", replay::trace(&tower, &request.moves)?);
        }
        "skip" => {
            let tower = request.setup.board(master, request.seed)?;
            let mut game: FastEngine = tower.start()?;
            let mut commands = Vec::new();
            while !game.is_finished() && commands.len() < 128 {
                game.step(-1).map_err(|error| {
                    format!(
                        "{} T{} 跳过失败 {error:?} {:?}",
                        request.setup.gimmick,
                        game.turn(),
                        game.unmodeled()
                    )
                })?;
                commands.push(replay::Command {
                    action: -1,
                    targets: Vec::new(),
                    selects: Vec::new(),
                });
            }
            if !game.is_finished() {
                return Err("采样局未正常结束".into());
            }
            println!("{}", replay::trace(&tower, &commands)?);
        }
        "search" => {
            let tower = request.setup.board(master, request.seed)?;
            search::run(&tower, request.budget.ok_or("缺少搜索预算")?)?;
        }
        _ => return Err("未知的引擎操作".into()),
    }
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<_> = env::args().skip(1).collect();
    match args.as_slice() {
        [cmd] if cmd == "tables" => {
            println!(
                "{}",
                json!({"required": REQUIRED_TABLES, "optional": OPTIONAL_TABLES})
            );
        }
        [cmd, source, target] if cmd == "pack" => {
            build_pack_file(Path::new(source), Path::new(target), 5)?;
        }
        [file] => {
            let master = Arc::new(Master::open(Path::new(file))?);
            let input: serde_json::Value = serde_json::from_reader(std::io::stdin().lock())?;
            match input["command"].as_str() {
                Some("capabilities") => {
                    tower::exam_settings(&master)?;
                    if REQUIRED_TABLES.iter().any(|name| master.table(name).is_empty()) {
                        return Err("塔引擎主表不完整".into());
                    }
                    println!("{}", json!({"public": true}));
                }
                Some("public") => println!("{}", public::decide(&master, input)?),
                _ => run(master, serde_json::from_value(input)?)?,
            }
        }
        _ => return Err("Expected a .gkmp path, tables or pack SOURCE TARGET".into()),
    }
    Ok(())
}
