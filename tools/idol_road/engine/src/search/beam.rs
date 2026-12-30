//! Alternative openings for score search. Never use estimated scores to
//! publish, merge game states, or make a choice on a live screen.
mod features;
mod projection;
#[cfg(test)]
mod tests;

use super::{FastEngine, Instant, Line, Move};
use crate::branches::{action_children, distinct};
use features::{Features, Priority};
use std::collections::HashSet;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

pub(super) use features::compounds;

/// The saved formation's validated stage mechanic is more specific than
/// the plan. Older requests without it keep their independent searches.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Deserialize)]
pub(super) enum Mechanic {
    #[serde(rename = "exam_parameter_buff")]
    Condition,
    #[serde(rename = "exam_lesson_buff")]
    Focus,
    #[serde(rename = "exam_review")]
    Review,
    #[serde(rename = "exam_card_play_aggressive")]
    Energy,
    #[serde(rename = "exam_concentration")]
    Stance,
    #[serde(rename = "exam_full_power")]
    FullPower,
    #[default]
    #[serde(other)]
    Unknown,
}

impl Mechanic {
    pub(super) fn supports(self, plan: u8) -> bool {
        matches!((self, plan),
            (Self::Condition | Self::Focus, 1)
            | (Self::Review | Self::Energy, 2)
            | (Self::Stance | Self::FullPower, 3))
    }
}

/// Give every fresh start the same time. Pool the fifth reserved for
/// compounding effects so the beam can finish a wide pass even in short jobs.
pub(super) fn split(available: u64, cap: u64, waves: u64) -> (u64, u64) {
    let normal = cap.min(available / waves);
    if normal < 150 {
        return (normal, 0);
    }
    let independent = cap.min(available * 4 / 5 / waves);
    (independent, independent * waves / 4)
}

/// Interleave untouched starts with guided continuations on other decks.
/// The stride covers both depth schedules (periods 2 and 4).
pub(super) fn continuation(index: usize, ms: u64) -> u64 {
    if ms < 150 || index % 3 == 0 { 0 } else { (ms / 5).min(500) }
}

struct Candidate<K> {
    state: Box<FastEngine>,
    path: Vec<Move>,
    key: K,
}

// One search-local policy stream. Never advance or replace the game's RNG.
struct Policy(u32);

impl Policy {
    fn next(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 17;
        self.0 ^= self.0 << 5;
        self.0
    }
}

struct Beam {
    features: Features,
    rng: Policy,
    stop: Instant,
    finishes: u64,
}

impl Beam {
    fn new(root: &FastEngine, seed: u32, stop: Instant) -> Self {
        Self {
            features: Features::new(root),
            rng: Policy(seed.max(1)),
            stop,
            finishes: 0,
        }
    }

    fn expand(
        &mut self,
        root: &FastEngine,
        width: usize,
        noise: f32,
        best: &mut Option<Line>,
    ) {
        let mut current = vec![Candidate {
            state: Box::new(root.clone()),
            path: Vec::new(),
            key: self.features.investment(root, 0.),
        }];
        let mut seen = HashSet::new();
        let mut legal = Vec::with_capacity(8);
        while !current.is_empty() && Instant::now() < self.stop {
            let mut advanced = Vec::new();
            seen.clear();
            let turn = current[0].state.turn();
            // Keep short turns (including SKIP) separate from long combos.
            // Every branch crossing the turn boundary competes for the same slots.
            while !current.is_empty() {
                let mut deeper = Vec::new();
                for mut node in current {
                    if Instant::now() >= self.stop {
                        return;
                    }
                    if node.path.len() >= 256 {
                        continue;
                    }
                    legal.clear();
                    node.state.legal_actions(|a| legal.push(a), None);
                    for &action in &legal {
                        for (child, movement) in action_children(&node.state, action, self.stop) {
                            if child.is_finished() {
                                self.finishes += 1;
                                let score = child.score_of();
                                if best.as_ref().is_none_or(|b| score > b.rank.1) {
                                    let mut moves = node.path.clone();
                                    moves.push(movement);
                                    *best = Some(Line { rank: (0, score), moves });
                                }
                            } else if distinct(&child, &mut seen) {
                                let group = if child.turn() == turn { &mut deeper } else { &mut advanced };
                                let jitter = self.rng.next() as f32 / u32::MAX as f32 * noise;
                                let key = self.features.investment(&child, jitter);
                                let mut path = node.path.clone();
                                path.push(movement);
                                group.push(Candidate { state: Box::new(child), path, key });
                                if group.len() >= width * 4 {
                                    trim(group, width * 2);
                                }
                            }
                        }
                    }
                }
                trim(&mut deeper, width);
                current = deeper;
            }
            trim(&mut advanced, width);
            current = advanced;
        }
    }
}

fn trim(nodes: &mut Vec<Candidate<Priority>>, width: usize) {
    if nodes.len() <= width {
        return;
    }
    let mut order: Vec<usize> = (0..nodes.len()).collect();
    let mut keep = vec![false; nodes.len()];
    let mut groups = HashSet::new();
    let mut used = 0;
    // Reserve up to a quarter for distinct inventories, then use estimated
    // value and payout timing. Fill any spare seats by estimated value.
    for (lane, end) in [(1, width / 4), (0, width * 3 / 4), (2, width), (0, width)] {
        groups.clear();
        order.sort_unstable_by(|&a, &b| {
            nodes[b].key.rank[lane].total_cmp(&nodes[a].key.rank[lane]).then(a.cmp(&b))
        });
        for &i in &order {
            if used >= end {
                break;
            }
            let p = nodes[i].key;
            let group = match lane {
                1 => (p.group, 0, 0),
                2 => (0, p.hand, p.interval),
                _ => (p.group, p.hand, 0),
            };
            if !keep[i] && ((lane == 0 && end == width) || groups.insert(group)) {
                keep[i] = true;
                used += 1;
            }
        }
        if used >= width {
            break;
        }
    }
    let mut it = keep.into_iter();
    nodes.retain(|_| it.next().unwrap());
}

const LIMIT: usize = 3072;
const ALTERNATE_NOISE: f32 = 0.025;

/// All opening passes in one planner start from the same immutable root.
/// With zero noise the width alone determines the entire expansion, even
/// across batches. Reserve that order once and vary only redundant passes.
pub(super) struct Orders(Box<[AtomicBool]>);

impl Default for Orders {
    fn default() -> Self {
        Self((0..=LIMIT).map(|_| AtomicBool::new(false)).collect())
    }
}

impl Orders {
    fn noise(&self, width: usize, requested: f32) -> f32 {
        if requested == 0. && self.0[width].swap(true, Ordering::Relaxed) {
            ALTERNATE_NOISE
        } else {
            requested
        }
    }
}

fn pilot(lane: usize) -> (usize, f32, f32) {
    let width = [64, 48, 80, 96][lane % 4];
    let offset = [0., 0.015, 0., 0.035][lane % 4];
    // Keep the original first four lanes independent of worker start order.
    let initial = if lane >= 4 && offset == 0. { ALTERNATE_NOISE } else { offset };
    (width, offset, initial)
}

/// Start with a small, complete search and scale the next frontier to
/// measured throughput. Bound storage per worker even for very long budgets.
pub(super) fn explore(
    root: &FastEngine, seed: u32, lane: usize, stop: Instant, orders: &Orders,
) -> (Option<Line>, u64) {
    let mut beam = Beam::new(root, seed, stop);
    let mut best = None;
    let (mut width, offset, mut noise) = pilot(lane);
    while stop.saturating_duration_since(Instant::now()) >= Duration::from_millis(10) {
        let start = Instant::now();
        let previous = beam.finishes;
        beam.expand(root, width, orders.noise(width, noise), &mut best);
        if previous == beam.finishes {
            break;
        }
        let left = stop.saturating_duration_since(Instant::now()).as_secs_f64();
        let forecast = width as f64 * left / start.elapsed().as_secs_f64().max(0.001);
        let next = (forecast * 0.6) as usize;
        if next < 32 {
            break;
        }
        noise = if next <= width || width == LIMIT { 0.04 } else { offset };
        width = next.min(LIMIT);
    }
    (best, beam.finishes)
}

pub(super) fn continue_line(
    root: &FastEngine,
    line: &Line,
    mechanic: Mechanic,
    seed: u32,
    stop: Instant,
) -> (Option<Line>, u64) {
    let mut beam = Beam::new(root, seed, stop);
    let best = beam.project(root, line, mechanic);
    (best, beam.finishes)
}
