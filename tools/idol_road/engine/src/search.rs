//! Fixed-seed search adapted from the local tower-assistant Rust planner.
//! Split the budget between independent GNRPA runs, full-turn alternatives
//! (including copy targets), and a bounded depth-first endgame.
//! Edit complete lines, then reorder adjacent turns of several different finalists.
mod beam;
mod edits;
mod review;

use crate::branches::{distinct, expand_turn, prefix, rank, Branch, Tail};
use crate::{
    replay,
    tower::{Objective, Tower},
    Move, Result,
};
use engine_core::sim::{gnrpa::gnrpa_solve_tower, FastEngine};
use rayon::prelude::*;
use serde::Deserialize;
use serde_json::json;
use std::cmp::Reverse;
use std::collections::HashSet;
use std::io::{self, Write};
use std::time::{Duration, Instant};

// Allow slower machines to finish a pass. No improvement ends this phase early.
const REORDER_LIMIT: Duration = Duration::from_secs(1);
const FINALISTS: usize = 4;

fn edit_budget(duration: Duration) -> Duration {
    // Reserve part of the final tenth, never shorten the independent runs
    // or the first refinement sweeps. Five seconds caps the cost on re-runs.
    duration.mul_f64(0.03).min(Duration::from_secs(5))
}

#[derive(Clone, Copy, Default, Deserialize)]
#[serde(rename_all = "lowercase")]
enum Opening {
    #[default]
    Deep,
    Mixed,
    Legacy,
}

impl Opening {
    fn level(self, stage: &str, index: usize) -> u8 {
        // The short branch jobs and anchored re-searches keep their original policy.
        match (stage, self) {
            ("opening", Self::Deep) => 4,
            ("opening", Self::Mixed) => [4, 3][index % 2],
            _ => [3, 2, 2, 2][index % 4],
        }
    }
}

#[derive(Deserialize)]
pub struct Budget {
    seconds: u64,
    workers: usize,
    stars: bool,
    salt: u32,
    previous: Vec<Move>,
    #[serde(default)]
    opening: Opening,
    #[serde(default)]
    mechanic: beam::Mechanic,
}

#[derive(Clone)]
struct Line {
    rank: (u8, i32),
    moves: Vec<Move>,
}

// Keep the published route even if it left the archive. Equivalent scores
// often share most of their moves, so sample different scores first.
fn finalists<'a>(winner: &'a Line, archive: &'a [Line]) -> Vec<&'a Line> {
    let mut lines = vec![winner];
    let mut ranks = HashSet::from([winner.rank]);
    for line in archive {
        if ranks.insert(line.rank) {
            lines.push(line);
            if lines.len() == FINALISTS {
                return lines;
            }
        }
    }
    for line in archive {
        if !lines.iter().any(|other| other.moves == line.moves) {
            lines.push(line);
            if lines.len() == FINALISTS {
                break;
            }
        }
    }
    lines
}

struct Planner<'a> {
    tower: &'a Tower,
    root: FastEngine,
    workers: usize,
    opening: Opening,
    mechanic: beam::Mechanic,
    stars: bool,
    archive: Vec<Line>,
    orders: beam::Orders,
    // Star-first ranking can evict the published line from the 104 candidates
    // without improving its score. Retain the exact moves that passed replay.
    published: Line,
    rollouts: u64,
    checked: u64,
    nodes: u64,
    rejected: u64,
}

/// Cost of the retained branches at one turn. A completed pass is not proof
/// of global optimality: expand_turn still limits the number of alternatives.
struct TailPass {
    nodes: u64,
    elapsed: Duration,
    timed_out: bool,
}

impl TailPass {
    fn fits_earlier_turn(&self, previous: Option<u64>, remaining: Duration) -> bool {
        if self.timed_out || self.nodes == 0 {
            return false;
        }
        // First projection uses the measured T14 -> T13 time ratio (~13.8).
        // Thereafter project node growth at this pass's effective throughput,
        // including branch setup, parallel scheduling and replay overhead.
        let growth = match previous {
            Some(n) if n > 0 => (self.nodes as f64 / n as f64).max(2.0),
            _ => 14.0,
        };
        let seconds = self.elapsed.as_secs_f64().max(0.001);
        seconds * growth <= remaining.as_secs_f64()
    }
}

/// Resume the same spaced sweep after the endgame. Its index determines
/// both the alternate starting position and the per-turn solver seed.
struct TurnOrder {
    turns: Vec<i32>,
    position: usize,
}

impl TurnOrder {
    fn new(last: i32) -> Self {
        // Space the first turns apart so a short search explores different prefixes.
        let turns = [1, 2, 3]
            .into_iter()
            .flat_map(|start| (start..=last).step_by(3))
            .collect();
        Self { turns, position: 0 }
    }
}

impl Iterator for TurnOrder {
    type Item = (usize, i32);

    fn next(&mut self) -> Option<Self::Item> {
        let n = self.turns.len();
        if n == 0 {
            return None;
        }
        let item = (self.position / n, self.turns[self.position % n]);
        self.position += 1;
        Some(item)
    }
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
            .turn_moves()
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
    fn objective(&self) -> Option<&Objective> {
        self.stars.then_some(&self.tower.objective)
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
            rank: rank(&end.state, self.objective()),
            moves: end.moves,
        })
    }

    fn retain(&mut self, line: Line, stage: &str) -> Result<()> {
        if self.archive.iter().any(|other| other.moves == line.moves) {
            return Ok(());
        }
        if line.rank > self.published.rank && line.rank.1 > self.published.rank.1 {
            // The output path must also be executable with explicit menu
            // choices and deterministic card identities in the live runner.
            let mut commands: Vec<_> = line.moves.iter().map(replay::Command::from).collect();
            let Ok(trace) = replay::trace(self.tower, &commands) else {
                self.rejected += 1;
                return Ok(());
            };
            let end = &trace["frames"][line.moves.len()];
            if end["ended"] != true
                || end["score"] != line.rank.1
                || (self.stars && trace["stars"] != line.rank.0)
                || (matches!(stage, "edit" | "beam")
                    && replay::same_targets(self.tower, &mut commands, &trace).is_none())
            {
                self.rejected += 1;
                return Ok(());
            }
            self.published.clone_from(&line);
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
        let guided = stage == "opening" && !self.stars && self.mechanic.supports(self.root.plan_code());
        let compound = guided && self.mechanic == beam::Mechanic::Review && beam::compounds(&self.root);
        let (budget, reserve) = if compound {
            beam::split(available, cap, waves)
        } else {
            (cap.min(available / waves), 0)
        };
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
                    let level = self.opening.level(stage, index);
                    let worker_seed = seed.wrapping_add((index as u32).wrapping_mul(701));
                    let ms = budget.min(left);
                    let stop = deadline.min(Instant::now() + Duration::from_millis(ms));
                    let share = if guided && !compound {
                        beam::continuation(index, ms)
                    } else {
                        0
                    };
                    let (rank, actions, selects, count, _) = gnrpa_solve_tower(
                        &job.state,
                        ms - share,
                        1,
                        level,
                        12,
                        worker_seed,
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
                    if share != 0 && Instant::now() < stop {
                        let (trial, count) = beam::continue_line(
                            &job.state, &line, self.mechanic, worker_seed, stop,
                        );
                        rollouts += count;
                        if let Some(trial) = trial.filter(|t| t.rank > line.rank) {
                            if let Some(better) = self.verified(&trial.moves).filter(|b| b.rank == trial.rank) {
                                return Some((index, better, rollouts, "beam"));
                            }
                        }
                    }
                    return Some((index, line, rollouts, stage));
                }
                Some((index, self.verified(&path)?, rollouts, stage))
            })
            .collect();
        self.checked += candidates.len() as u64;
        let mut ranked = Vec::new();
        for (index, line, count, source) in candidates {
            ranked.push((index, line.rank));
            self.rollouts += count;
            self.retain(line, source)?;
        }
        if reserve != 0 && Instant::now() < deadline {
            let stop = deadline.min(Instant::now() + Duration::from_millis(reserve));
            let trials: Vec<_> = (0..self.workers)
                .into_par_iter()
                .map(|lane| {
                    let key = seed.wrapping_add((lane as u32).wrapping_mul(701));
                    beam::explore(&self.root, key, lane, stop, &self.orders)
                })
                .collect();
            for (trial, count) in trials {
                self.rollouts += count;
                if let Some(trial) = trial {
                    if let Some(line) = self.verified(&trial.moves).filter(|b| b.rank == trial.rank) {
                        self.checked += 1;
                        self.retain(line, "beam")?;
                    }
                }
            }
        }
        ranked.sort_by_key(|(_, rank)| Reverse(*rank));
        Ok(ranked.into_iter().map(|(index, _)| index).collect())
    }

    fn turn_jobs(&self, turn: i32, sweep: Option<usize>, deadline: Instant) -> Vec<Branch> {
        let mut roots = HashSet::new();
        let mut leaves = HashSet::new();
        let mut distinct_roots: Vec<_> = self
            .archive
            .iter()
            .take_while(|_| Instant::now() < deadline)
            .filter_map(|line| {
                let branch = prefix(&self.root, &line.moves, turn)?;
                // The tail keeps the original enumeration without a route guide.
                let guide = if sweep.is_some() {
                    &line.moves[branch.moves.len()..]
                } else {
                    &[]
                };
                Some((branch, guide))
            })
            .filter(|(branch, _)| !branch.state.is_finished() && distinct(&branch.state, &mut roots))
            .collect();
        if distinct_roots.len() > 2 {
            let alternate = 1 + sweep.unwrap_or(0) % (distinct_roots.len() - 1);
            distinct_roots.swap(1, alternate);
            distinct_roots.truncate(2);
        }
        distinct_roots
            .into_iter()
            .flat_map(|(branch, guide)| expand_turn(branch, guide, deadline))
            .filter(|branch| distinct(&branch.state, &mut leaves))
            .collect()
    }

    fn refine(&mut self, order: &mut TurnOrder, deadline: Instant, salt: u32) -> Result<()> {
        let diversify = !self.stars && self.mechanic == beam::Mechanic::Review
            && self.workers > 8 && beam::compounds(&self.root);
        let mut empty = 0;
        while deadline.saturating_duration_since(Instant::now()) >= Duration::from_millis(35) {
            let Some((sweep, turn)) = order.next() else {
                break;
            };
            let jobs = self.turn_jobs(turn, Some(sweep), deadline);
            // Snapshot the verified alternatives before the short screen can
            // crowd the archive with siblings from its two expanded roots.
            let alternatives = if diversify {
                review::anchors(&self.root, &self.archive, turn, self.workers, deadline)
            } else {
                Vec::new()
            };
            let seed = (97_315 + turn as u32 * 3_503)
                .wrapping_add(salt)
                .wrapping_add((sweep as u32).wrapping_mul(8_219));
            let ranked = self.batch(&jobs, 260, "turn", deadline, seed)?;
            let slots = refinement_slots(&jobs, &ranked, self.workers);
            if slots.is_empty() {
                empty += 1;
                if empty == order.turns.len() {
                    break;
                }
                continue;
            }
            empty = 0;
            let mut promoted: Vec<_> = slots.into_iter().map(|i| jobs[i].clone()).collect();
            if diversify {
                review::diversify(&mut promoted, &alternatives, &jobs, &ranked, deadline);
            }
            self.batch(
                &promoted,
                5100,
                "refine",
                deadline,
                seed.wrapping_add(77_751),
            )?;
        }
        Ok(())
    }

    fn tail_pass(&mut self, turn: i32, deadline: Instant) -> Result<TailPass> {
        let started = Instant::now();
        let nodes_before = self.nodes;
        let mut timed_out = false;
        let mut jobs = self.turn_jobs(turn, None, deadline);
        let threshold = self.published.rank;
        let waves = jobs.len().div_ceil(self.workers).max(1) as u32;
        let slice = deadline.saturating_duration_since(Instant::now()) / waves;
        let results: Vec<_> = jobs
            .par_iter_mut()
            .map(|branch| {
                let mut tail = Tail::new(deadline.min(Instant::now() + slice), threshold);
                tail.visit(&mut branch.state, &mut branch.moves, self.objective());
                (tail.moves, tail.nodes, Instant::now() >= tail.deadline)
            })
            .collect();
        for (moves, nodes, hit_limit) in results {
            timed_out |= hit_limit;
            self.nodes += nodes;
            if let Some(line) = self.verified(&moves) {
                self.retain(line, "tail")?;
            }
        }
        Ok(TailPass {
            nodes: self.nodes - nodes_before,
            elapsed: started.elapsed(),
            timed_out,
        })
    }

    fn edit(&mut self, deadline: Instant) -> Result<()> {
        let mut radius = 1;
        while radius <= edits::MAX_EDITS && Instant::now() < deadline {
            let previous = self.published.rank;
            if let Some(line) = edits::improve(
                &self.root,
                &self.published,
                self.objective(),
                radius,
                deadline,
            ) {
                self.retain(line, "edit")?;
            }
            // A change of route opens a different neighborhood.
            radius = if self.published.rank != previous { 1 } else { radius + 1 };
        }
        Ok(())
    }

    // One shared deadline, not one second per finalist. Finish all search
    // phases before changing the archive used to seed the turn sweeps.
    fn reorder_published(&mut self) -> Result<()> {
        let deadline = Instant::now() + REORDER_LIMIT;
        let best = finalists(&self.published, &self.archive)
            .into_par_iter()
            .filter_map(|line| {
                let candidate = replay::reorder::improve(
                    self.tower,
                    &line.moves,
                    line.rank.1,
                    self.stars,
                    deadline,
                )?;
                let expected = (if self.stars { candidate.stars } else { 0 }, candidate.score);
                if expected <= self.published.rank || candidate.score <= self.published.rank.1 {
                    return None;
                }
                self.verified(&candidate.moves).filter(|v| v.rank == expected)
            })
            .max_by_key(|line| line.rank);
        if let Some(line) = best {
            self.retain(line, "reorder")?;
        }
        Ok(())
    }

    fn tail(&mut self, start: i32, deadline: Instant) -> Result<()> {
        let mut previous = None;
        for turn in (1..=start).rev() {
            if Instant::now() >= deadline {
                break;
            }
            let pass = self.tail_pass(turn, deadline)?;
            let remaining = deadline.saturating_duration_since(Instant::now());
            if !pass.fits_earlier_turn(previous, remaining) {
                break;
            }
            previous = Some(pass.nodes);
        }
        Ok(())
    }
}

// Spread one wave over the saved line, including cuts inside a combo.
// Omit both the empty prefix and the terminal position. On short routes
// multiple workers can explore the same cut with independent solver seeds.
fn cached_cuts(steps: usize, workers: usize, salt: u32) -> Vec<usize> {
    let gaps = steps.saturating_sub(1);
    if gaps == 0 {
        return Vec::new();
    }
    let offset = salt as usize % gaps;
    (0..workers)
        .map(|i| 1 + (offset + i * gaps / workers) % gaps)
        .collect()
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
        opening: options.opening,
        mechanic: options.mechanic,
        stars: options.stars,
        archive: Vec::new(),
        orders: beam::Orders::default(),
        published: Line { rank: (0, -1), moves: Vec::new() },
        rollouts: 0,
        checked: 0,
        nodes: 0,
        rejected: 0,
    };
    if !options.previous.is_empty() {
        let line = planner
            .verified(&options.previous)
            .ok_or("缓存路线不能用于搜索")?;
        planner.published.clone_from(&line);
        planner.archive.push(line);
    }
    let start = Instant::now();
    let duration = Duration::from_secs(options.seconds);
    let deadline = start + duration;
    let opening_end = start + duration.mul_f64(0.40);
    let refinement_end = start + duration.mul_f64(0.90);
    let first = Branch {
        state: planner.root.clone(),
        turn_start: 0,
        moves: Vec::new(),
    };
    let jobs = vec![first; options.workers * 3];
    let mut seed = 1_143_157u32.wrapping_add(options.salt);
    if let Some(saved) = planner.archive.first() {
        // Spend at most one refinement wave inside the opening allocation.
        // At least two thirds remain available to entirely fresh starts.
        let warm_end = start + (opening_end - start) / 3;
        let suffixes: Vec<_> = cached_cuts(saved.moves.len(), options.workers, options.salt)
            .into_iter()
            .filter_map(|cut| prefix(&planner.root, &saved.moves[..cut], i32::MAX))
            .collect();
        if !suffixes.is_empty() {
            planner.batch(&suffixes, 5100, "refine", warm_end, seed.wrapping_add(77_751))?;
        }
    }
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
    let mut order = TurnOrder::new(tail_start - 1);
    planner.refine(&mut order, refinement_end, options.salt)?;
    let before_edits = deadline - edit_budget(duration);
    planner.tail(tail_start, before_edits)?;
    planner.refine(&mut order, before_edits, options.salt)?;
    if planner.published.rank.1 < 0 {
        return Err("所有路线都未通过逐步选牌复演".into());
    }
    planner.edit(deadline)?;
    // A small or already exhausted neighborhood returns its unused time.
    planner.refine(&mut order, deadline, options.salt)?;
    planner.reorder_published()?;
    println!(
        "{}",
        json!({"event": "complete", "score": planner.published.rank.1, "checked": planner.checked,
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
                turn_start: 0,
                moves: vec![Move {
                    action: i as i32,
                    selects: Vec::new(),
                }],
            })
            .collect()
    }

    #[test]
    fn reorder_uses_the_published_line_even_after_archive_eviction() {
        let tower = replay::reorder::tests::simple(1);
        let mut root: FastEngine = tower.start().unwrap();
        tower.objective.enable_stars(&mut root);
        let hit = (0..root.hand_len()).find(|&i| root.hand_card_id(i) == "hit").unwrap();
        let original = [hit as i32, 0].map(|action| Move { action, selects: vec![] });
        let mut planner = Planner {
            tower: &tower,
            root,
            workers: 1,
            opening: Opening::default(),
            mechanic: beam::Mechanic::default(),
            stars: true,
            archive: Vec::new(),
            orders: beam::Orders::default(),
            published: Line { rank: (0, -1), moves: vec![] },
            rollouts: 0,
            checked: 0,
            nodes: 0,
            rejected: 0,
        };
        let first = planner.verified(&original).unwrap();
        planner.retain(first, "opening").unwrap();
        assert_eq!(planner.published.rank, (3, 30));
        planner.archive.clear();
        planner.reorder_published().unwrap();
        assert_eq!(planner.published.rank, (3, 38));
        let best = planner.published.moves.clone();
        planner.reorder_published().unwrap();
        assert_eq!(planner.published.moves, best);
        assert_eq!((planner.rollouts, planner.nodes, planner.rejected), (0, 0, 0));
    }

    #[test]
    fn edit_reserve_stays_inside_the_existing_last_tenth() {
        for (seconds, ms) in [(1, 30), (24, 720), (45, 1350), (300, 5000), (1500, 5000)] {
            let duration = Duration::from_secs(seconds);
            let reserve = edit_budget(duration);
            assert_eq!(reserve, Duration::from_millis(ms));
            assert!(duration - reserve > duration.mul_f64(0.90));
        }
    }

    #[test]
    fn finalists_prefer_different_scores_and_fill_remaining_slots_with_ties() {
        let line = |points, slot| Line {
            rank: (0, points),
            moves: vec![Move { action: slot, selects: vec![] }],
        };
        let winner = line(40, 0);
        let archive = vec![
            winner.clone(), line(40, 1), line(39, 2), line(39, 3), line(38, 4), line(37, 5),
        ];
        let chosen = |lines: &[Line]| {
            finalists(&winner, lines).iter().map(|l| l.moves[0].action).collect::<Vec<_>>()
        };
        assert_eq!(chosen(&archive), [0, 2, 4, 5]);
        assert_eq!(chosen(&archive[..4]), [0, 2, 1, 3]);
        assert_eq!(chosen(&[]), [0]);
    }

    #[test]
    fn another_finalist_can_improve_a_winner_that_cannot_be_reordered() {
        let tower = replay::reorder::tests::simple(1);
        let root: FastEngine = tower.start().unwrap();
        let hit = (0..root.hand_len()).find(|&i| root.hand_card_id(i) == "hit").unwrap() as i32;
        let mut planner = Planner {
            tower: &tower,
            root,
            workers: 1,
            opening: Opening::default(),
            mechanic: beam::Mechanic::default(),
            stars: false,
            archive: Vec::new(),
            orders: beam::Orders::default(),
            published: Line { rank: (0, -1), moves: vec![] },
            rollouts: 0,
            checked: 0,
            nodes: 0,
            rejected: 0,
        };
        let path = |last| [hit, last].map(|action| Move { action, selects: vec![] });
        planner.published = planner.verified(&path(-1)).unwrap();
        planner.reorder_published().unwrap();
        assert_eq!(planner.published.rank.1, 30);
        planner.archive.push(planner.verified(&path(0)).unwrap());
        planner.reorder_published().unwrap();
        assert_eq!(planner.published.rank.1, 38);
    }

    #[test]
    fn presets_only_change_fresh_whole_game_jobs() {
        let mut request = json!({"seconds":2,"workers":2,"stars":false,"salt":0,"previous":[]});
        let levels = |stage, mode: Opening| [0, 1, 2, 3].map(|i| mode.level(stage, i));
        let old: Budget = serde_json::from_value(request.clone()).unwrap();
        assert_eq!(levels("opening", old.opening), [4; 4]);
        for (value, expected) in [
            ("deep", [4; 4]),
            ("mixed", [4, 3, 4, 3]),
            ("legacy", [3, 2, 2, 2]),
        ] {
            request["opening"] = json!(value);
            let mode: Budget = serde_json::from_value(request.clone()).unwrap();
            assert_eq!(levels("opening", mode.opening), expected);
            for stage in ["turn", "refine"] {
                assert_eq!(levels(stage, mode.opening), [3, 2, 2, 2]);
            }
        }
        request["opening"] = json!("invalid");
        assert!(serde_json::from_value::<Budget>(request).is_err());
    }

    #[test]
    fn cached_cuts_keep_an_actual_prefix_and_leave_a_suffix() {
        assert!(cached_cuts(0, 2, 0).is_empty());
        assert!(cached_cuts(1, 2, 0).is_empty());
        assert_eq!(cached_cuts(2, 3, u32::MAX), [1, 1, 1]);
        assert_eq!(cached_cuts(9, 4, 0), [1, 3, 5, 7]);
        assert_eq!(cached_cuts(9, 4, 7), [8, 2, 4, 6]);
        for workers in [1, 2, 16, 64] {
            let cuts = cached_cuts(54, workers, u32::MAX);
            assert_eq!(cuts.len(), workers);
            assert!(cuts.iter().all(|n| (1..54).contains(n)));
            assert_eq!(cuts.iter().collect::<HashSet<_>>().len(), workers.min(53));
        }
    }

    #[test]
    fn tail_projection_uses_completed_work_and_remaining_time() {
        let first = TailPass {
            nodes: 100,
            elapsed: Duration::from_millis(500),
            timed_out: false,
        };
        assert!(first.fits_earlier_turn(None, Duration::from_secs(7)));
        assert!(!first.fits_earlier_turn(None, Duration::from_millis(6999)));

        let next = TailPass {
            nodes: 500,
            elapsed: Duration::from_secs(2),
            timed_out: false,
        };
        assert!(next.fits_earlier_turn(Some(first.nodes), Duration::from_secs(10)));
        assert!(!next.fits_earlier_turn(Some(first.nodes), Duration::from_secs(9)));
        // A smaller set of retained roots must not predict a cost near zero.
        assert!(!next.fits_earlier_turn(Some(1000), Duration::from_secs(3)));
    }

    #[test]
    fn incomplete_tail_never_starts_an_earlier_turn() {
        let mut pass = TailPass {
            nodes: 1,
            elapsed: Duration::from_millis(20),
            timed_out: true,
        };
        let spare = Duration::from_secs(60);
        assert!(!pass.fits_earlier_turn(None, spare));
        pass.timed_out = false;
        pass.nodes = 0;
        assert!(!pass.fits_earlier_turn(Some(1), spare));
    }

    #[test]
    fn refinement_resumes_next_turn_and_rotates_the_alternate_root() {
        let mut order = TurnOrder::new(13);
        let before_tail: Vec<_> = order.by_ref().take(5).collect();
        assert_eq!(before_tail, [(0, 1), (0, 4), (0, 7), (0, 10), (0, 13)]);
        let after_tail: Vec<_> = order.take(10).collect();
        assert_eq!(
            after_tail,
            [(0, 2), (0, 5), (0, 8), (0, 11), (0, 3), (0, 6), (0, 9), (0, 12), (1, 1), (1, 4)]
        );
        assert_eq!(TurnOrder::new(0).next(), None);
        assert_eq!(TurnOrder::new(1).take(2).collect::<Vec<_>>(), [(0, 1), (1, 1)]);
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
    fn refinement_copy_slot_only_uses_prompts_from_the_expanded_turn() {
        let mut jobs = jobs(12);
        let ranked: Vec<_> = (0..jobs.len()).collect();
        for job in &mut jobs {
            job.moves.insert(0, Move { action: 0, selects: vec![vec![1]] });
            job.turn_start = 1;
        }
        // Historical menus alone never add the optional eighth job.
        assert_eq!(refinement_slots(&jobs, &ranked, 4), ranked[..7]);
        jobs[10].moves.push(Move { action: 1, selects: vec![vec![2]] });
        let expected = [0, 1, 2, 3, 4, 5, 6, 10];
        assert_eq!(refinement_slots(&jobs, &ranked, 4), expected);
        assert_eq!(refinement_slots(&jobs, &ranked, 8), expected);
        assert_eq!(&refinement_slots(&jobs, &ranked, 16)[..8], &expected);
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
