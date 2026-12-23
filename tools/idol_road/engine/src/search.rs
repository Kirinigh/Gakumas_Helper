//! Fixed-seed search adapted from the local tower-assistant Rust planner.
//! Split the budget between independent GNRPA runs, full-turn alternatives
//! (including copy targets), and a bounded depth-first endgame.
use crate::branches::{distinct, expand_turn, prefix, Branch, Tail};
use crate::{replay, tower::Tower, Move, Result};
use engine_core::sim::{gnrpa_solve_fast_engine, FastEngine};
use rayon::prelude::*;
use serde::Deserialize;
use serde_json::json;
use std::cmp::Reverse;
use std::collections::HashSet;
use std::io::{self, Write};
use std::time::{Duration, Instant};

#[derive(Deserialize)]
pub struct Budget {
    seconds: u64,
    workers: usize,
    stars: bool,
    salt: u32,
    previous: Vec<Move>,
}

#[derive(Clone)]
struct Line {
    rank: (u8, i32),
    moves: Vec<Move>,
}

struct Planner<'a> {
    tower: &'a Tower,
    root: FastEngine,
    workers: usize,
    stars: bool,
    archive: Vec<Line>,
    published: (u8, i32),
    rollouts: u64,
    checked: u64,
    nodes: u64,
    rejected: u64,
}

fn refinement_slots(jobs: &[Branch], ranked: &[usize], workers: usize) -> Vec<usize> {
    const TOP: usize = 7;
    // The turn batch already verified and retained the completed lines.
    let mut remaining = ranked
        .iter()
        .copied()
        .filter(|&i| !jobs[i].state.is_finished());
    let mut slots: Vec<_> = remaining.by_ref().take(TOP).collect();
    let copy = remaining.clone().find(|&i| {
        jobs[i]
            .moves
            .iter()
            .any(|movement| !movement.selects.is_empty())
    });
    slots.extend(copy);
    // Preserve the original 7 + copy even when it takes multiple waves.
    if slots.is_empty() || slots.len() >= workers {
        return slots;
    }

    // Fill just one wave, in rank order. Only after exhausting the other
    // branches, revisit prefixes with batch's independent per-slot seeds.
    let spare = workers - slots.len();
    let mut seen: HashSet<_> = slots.iter().map(|&i| &jobs[i].moves).collect();
    slots.extend(
        remaining
            .filter(|&i| seen.insert(&jobs[i].moves))
            .take(spare),
    );
    let count = slots.len();
    for slot in count..workers {
        slots.push(slots[slot % count]);
    }
    slots
}

impl Planner<'_> {
    fn rank(&self, state: &FastEngine) -> (u8, i32) {
        let stars = if self.stars {
            self.tower.stars(state)
        } else {
            0
        };
        (stars, state.score_of())
    }

    fn verified(&self, moves: &[Move]) -> Option<Line> {
        if moves.is_empty() || moves.len() > 256 {
            return None;
        }
        let end = prefix(&self.root, moves, i32::MAX)?;
        if !end.state.is_finished() || end.moves.len() != moves.len() {
            return None;
        }
        Some(Line {
            rank: self.rank(&end.state),
            moves: end.moves,
        })
    }

    fn retain(&mut self, line: Line, stage: &str) -> Result<()> {
        if self.archive.iter().any(|other| other.moves == line.moves) {
            return Ok(());
        }
        if line.rank > self.published && line.rank.1 > self.published.1 {
            // The output path must also be executable with explicit menu
            // choices and deterministic card identities in the live runner.
            let commands: Vec<_> = line.moves.iter().map(replay::Command::from).collect();
            let Ok(trace) = replay::trace(self.tower, &commands) else {
                self.rejected += 1;
                return Ok(());
            };
            let end = &trace["frames"][line.moves.len()];
            if end["ended"] != true || end["score"] != line.rank.1 {
                self.rejected += 1;
                return Ok(());
            }
            self.published = line.rank;
            println!(
                "{}",
                json!({"event": "route", "stage": stage, "moves": line.moves,
                "score": line.rank.1, "stars": trace["stars"]})
            );
            io::stdout().flush()?;
        }
        self.archive.push(line);
        self.archive.sort_by_key(|line| Reverse(line.rank));
        self.archive.truncate(104);
        Ok(())
    }

    fn batch(
        &mut self,
        jobs: &[Branch],
        cap: u64,
        stage: &str,
        deadline: Instant,
        seed: u32,
    ) -> Result<Vec<usize>> {
        let waves = jobs.len().div_ceil(self.workers).max(1) as u64;
        let available = deadline
            .saturating_duration_since(Instant::now())
            .as_millis() as u64;
        let budget = cap.min(available / waves);
        if budget < 12 {
            return Ok(Vec::new());
        }
        let candidates: Vec<_> = jobs
            .par_iter()
            .enumerate()
            .filter_map(|(index, job)| {
                let left = deadline
                    .saturating_duration_since(Instant::now())
                    .as_millis() as u64;
                if left < 12 {
                    return None;
                }
                let mut path = job.moves.clone();
                let mut rollouts = 0;
                if !job.state.is_finished() {
                    let level = if index % 4 == 0 { 3 } else { 2 };
                    let worker_seed = seed.wrapping_add((index as u32).wrapping_mul(701));
                    let (rank, actions, selects, count, _) = gnrpa_solve_fast_engine(
                        &job.state,
                        budget.min(left),
                        1,
                        level,
                        12,
                        worker_seed,
                        None,
                    )?;
                    if actions.is_empty() || selects.len() != actions.len() {
                        return None;
                    }
                    rollouts = count;
                    path.extend(
                        actions
                            .into_iter()
                            .zip(selects)
                            .map(|(action, selects)| Move { action, selects }),
                    );
                    let line = self.verified(&path)?;
                    if line.rank != (rank.tower_stars, rank.score) {
                        return None;
                    }
                    return Some((index, line, rollouts));
                }
                Some((index, self.verified(&path)?, rollouts))
            })
            .collect();
        self.checked += candidates.len() as u64;
        let mut ranked = Vec::new();
        for (index, line, count) in candidates {
            ranked.push((index, line.rank));
            self.rollouts += count;
            self.retain(line, stage)?;
        }
        ranked.sort_by_key(|(_, rank)| Reverse(*rank));
        Ok(ranked.into_iter().map(|(index, _)| index).collect())
    }

    fn turn_jobs(&self, turn: i32, sweep: usize, deadline: Instant) -> Vec<Branch> {
        let mut roots = HashSet::new();
        let mut leaves = HashSet::new();
        let mut distinct_roots: Vec<_> = self
            .archive
            .iter()
            .filter_map(|line| prefix(&self.root, &line.moves, turn))
            .filter(|branch| !branch.state.is_finished() && distinct(&branch.state, &mut roots))
            .collect();
        if distinct_roots.len() > 2 {
            let alternate = 1 + sweep % (distinct_roots.len() - 1);
            distinct_roots.swap(1, alternate);
            distinct_roots.truncate(2);
        }
        distinct_roots
            .into_iter()
            .flat_map(|branch| expand_turn(branch, deadline))
            .filter(|branch| distinct(&branch.state, &mut leaves))
            .collect()
    }

    fn refine(&mut self, last: i32, deadline: Instant, salt: u32) -> Result<()> {
        // Sweep separated turns first to avoid spending a short budget on
        // almost identical early prefixes.
        let order = [1, 2, 3]
            .into_iter()
            .flat_map(|start| (start..=last).step_by(3))
            .collect::<Vec<_>>();
        for sweep in 0usize.. {
            let mut evaluated = 0;
            for &turn in &order {
                if deadline.saturating_duration_since(Instant::now()) < Duration::from_millis(35) {
                    return Ok(());
                }
                let jobs = self.turn_jobs(turn, sweep, deadline);
                let seed = (97_315 + turn as u32 * 3_503)
                    .wrapping_add(salt)
                    .wrapping_add((sweep as u32).wrapping_mul(8_219));
                let ranked = self.batch(&jobs, 260, "turn", deadline, seed)?;
                let slots = refinement_slots(&jobs, &ranked, self.workers);
                if slots.is_empty() {
                    continue;
                }
                evaluated += slots.len();
                let promoted: Vec<_> = slots.into_iter().map(|i| jobs[i].clone()).collect();
                self.batch(
                    &promoted,
                    5100,
                    "refine",
                    deadline,
                    seed.wrapping_add(77_751),
                )?;
            }
            if evaluated == 0 {
                break;
            }
        }
        Ok(())
    }

    fn tail(&mut self, turn: i32, deadline: Instant) -> Result<()> {
        let mut jobs = self.turn_jobs(turn, 0, deadline);
        let threshold = self.published;
        let waves = jobs.len().div_ceil(self.workers).max(1) as u32;
        let slice = deadline.saturating_duration_since(Instant::now()) / waves;
        let results: Vec<_> = jobs
            .par_iter_mut()
            .map(|branch| {
                let mut tail = Tail::new(deadline.min(Instant::now() + slice), threshold);
                tail.visit(&mut branch.state, &mut branch.moves, &|state| {
                    self.rank(state)
                });
                (tail.moves, tail.nodes)
            })
            .collect();
        for (moves, nodes) in results {
            self.nodes += nodes;
            if let Some(line) = self.verified(&moves) {
                self.retain(line, "tail")?;
            }
        }
        Ok(())
    }
}

pub fn run(tower: &Tower, options: Budget) -> Result<()> {
    if !(1..=99999).contains(&options.seconds) || !(1..=64).contains(&options.workers) {
        return Err("搜索时间或线程数无效".into());
    }
    rayon::ThreadPoolBuilder::new()
        .num_threads(options.workers)
        .stack_size(16 * 1024 * 1024)
        .build_global()?;
    let mut root: FastEngine = tower.start()?;
    if options.stars {
        tower.objective.enable_stars(&mut root);
    }
    let turns = root.limit_turn();
    let tail_start = turns - (turns / 4 + 1).clamp(2, 6) + 1;
    let mut planner = Planner {
        root,
        tower,
        workers: options.workers,
        stars: options.stars,
        archive: Vec::new(),
        published: (0, -1),
        rollouts: 0,
        checked: 0,
        nodes: 0,
        rejected: 0,
    };
    if !options.previous.is_empty() {
        let line = planner
            .verified(&options.previous)
            .ok_or("缓存路线不能用于搜索")?;
        planner.published = line.rank;
        planner.archive.push(line);
    }
    let start = Instant::now();
    let duration = Duration::from_secs(options.seconds);
    let deadline = start + duration;
    let opening_end = start + duration.mul_f64(0.40);
    let refinement_end = start + duration.mul_f64(0.90);
    let first = Branch {
        state: planner.root.clone(),
        moves: Vec::new(),
    };
    let jobs = vec![first; options.workers * 3];
    let mut seed = 1_143_157u32.wrapping_add(options.salt);
    while opening_end.saturating_duration_since(Instant::now()) > Duration::from_millis(45) {
        let results = planner.batch(&jobs, 11_000, "opening", opening_end, seed)?;
        if results.is_empty() {
            break;
        }
        seed = seed.wrapping_add(8_712_901);
    }
    if planner.archive.is_empty() {
        return Err("未得到可复演的完整路线，已保留今日种子".into());
    }
    planner.refine(tail_start - 1, refinement_end, options.salt)?;
    planner.tail(tail_start, deadline)?;
    if planner.published.1 < 0 {
        return Err("所有路线都未通过逐步选牌复演".into());
    }
    println!(
        "{}",
        json!({"event": "complete", "score": planner.published.1, "checked": planner.checked,
        "rollouts": planner.rollouts, "tail_nodes": planner.nodes, "tail_start": tail_start,
        "rejected": planner.rejected})
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine_core::{data, master_pack::REQUIRED_TABLES, Master};

    fn jobs(count: usize) -> Vec<Branch> {
        let mut tables = data!({});
        for &name in REQUIRED_TABLES {
            tables[name] = data!([]);
        }
        let master =
            Master::from_pack(data!({"version": 2, "rules": {}, "tables": tables})).unwrap();
        let state = FastEngine::from_opening_cell(
            master.into(),
            data!({"startTurn": 1, "limitTurn": 1, "skipInitialTurnStart": true}),
        )
        .unwrap();
        assert!(!state.is_finished());
        (0..count)
            .map(|i| Branch {
                state: state.clone(),
                moves: vec![Move {
                    action: i as i32,
                    selects: Vec::new(),
                }],
            })
            .collect()
    }

    #[test]
    fn refinement_preserves_copy_priority_and_fills_one_wave() {
        let mut jobs = jobs(24);
        jobs[1].moves[0].selects = vec![vec![2]];
        let ranked: Vec<_> = (0..24).rev().collect();
        let original = [23, 22, 21, 20, 19, 18, 17, 1];
        for workers in 1..=8 {
            assert_eq!(refinement_slots(&jobs, &ranked, workers), original);
        }
        let slots = refinement_slots(&jobs, &ranked, 16);
        assert_eq!(slots[..8], original);
        assert_eq!(slots[8..], [16, 15, 14, 13, 12, 11, 10, 9]);
        let all = refinement_slots(&jobs, &ranked, 24);
        assert_eq!(all.len(), 24);
        assert_eq!(all.iter().collect::<HashSet<_>>().len(), 24);
    }

    #[test]
    fn refinement_uses_the_next_rank_before_resampling() {
        let mut jobs = jobs(10);
        let ranked: Vec<_> = (0..10).collect();
        assert_eq!(refinement_slots(&jobs, &ranked, 4), ranked[..7]);
        assert_eq!(refinement_slots(&jobs, &[4, 2], 4), [4, 2, 4, 2]);
        assert_eq!(refinement_slots(&jobs, &ranked, 8), ranked[..8]);
        for workers in 8..=64 {
            let slots = refinement_slots(&jobs, &ranked, workers);
            let expected: Vec<_> = ranked.iter().copied().cycle().take(workers).collect();
            assert_eq!(slots, expected);
        }
        jobs[7].moves = jobs[0].moves.clone();
        assert_eq!(refinement_slots(&jobs, &ranked, 8), [0, 1, 2, 3, 4, 5, 6, 8]);
    }

    #[test]
    fn refinement_does_not_resample_verified_endings() {
        let mut jobs = jobs(3);
        jobs[1].state.step(-1).unwrap();
        assert!(jobs[1].state.is_finished());
        assert!(refinement_slots(&jobs, &[], 16).is_empty());
        assert!(refinement_slots(&jobs, &[1], 16).is_empty());
        assert_eq!(refinement_slots(&jobs, &[1, 2], 4), [2; 4]);
        assert_eq!(refinement_slots(&jobs, &[1, 2], 16), vec![2; 16]);
        assert_eq!(
            refinement_slots(&jobs, &[1, 2, 0], 8),
            [2, 0, 2, 0, 2, 0, 2, 0]
        );
    }
}
