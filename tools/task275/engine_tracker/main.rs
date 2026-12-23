use engine_bench::{seedlock::tracker, BenchMasterIndex};
use engine_core::Master;
use serde_json::json;
use std::io::BufRead;
use std::path::Path;
use std::sync::Arc;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let file = std::env::args().nth(1).ok_or("expected a local master pack")?;
    let master = Arc::new(Master::open(Path::new(&file))?);
    let idx = BenchMasterIndex::build(master);
    for line in std::io::stdin().lock().lines() {
        let request = line?;
        let result = serde_json::from_str(&request).map_err(|e| e.to_string())
            .and_then(|input| tracker::track(&idx, input));
        println!("{}", result.unwrap_or_else(|error| json!({"status":"unavailable","reason":error})));
    }
    Ok(())
}
