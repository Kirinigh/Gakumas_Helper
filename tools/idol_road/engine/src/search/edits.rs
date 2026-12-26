//! Search the neighborhood of a verified route by card identity, not slot.
//! The distance is a search constraint only. Every edge is a real legal
//! command, and the winner still needs both forms of the normal replay.
use super::{rank, FastEngine, Instant, Line, Move, Objective};
use crate::branches::action_children;
use engine_core::sim::{AutoSelect, ExplicitQueueSelect};
use rayon::prelude::*;

pub(super) const MAX_EDITS: usize = 5;
const WIDTH: usize = 2 * MAX_EDITS + 1;
const OUTSIDE: u8 = (MAX_EDITS + 1) as u8;

enum Action {
    Card(String, i32),
    Other(i32), // skip or a drink slot
}

impl Action {
    fn matches(&self, state: &FastEngine, action: i32) -> bool {
        match self {
            Self::Other(value) => action == *value,
            Self::Card(id, grade) => {
                action >= 0
                    && state.hand_card_id(action as usize) == id
                    && state.card_up_of(state.hand_card_handle(action as usize)) == *grade
            }
        }
    }
}

/// Only columns within the edit radius of the diagonal can still qualify.
/// This also handles routes longer than a machine word and extra turns.
struct Band {
    start: usize,
    costs: [u8; WIDTH],
}

impl Band {
    fn exact(prefix: usize, radius: usize) -> Self {
        let start = prefix.saturating_sub(radius);
        Self {
            start,
            costs: std::array::from_fn(|j| prefix.abs_diff(start + j) as u8),
        }
    }

    fn get(&self, column: usize) -> u8 {
        self.costs.get(column.wrapping_sub(self.start)).copied().unwrap_or(OUTSIDE)
    }

    fn extend(
        &self,
        length: usize,
        reference_len: usize,
        radius: usize,
        matches: impl Fn(usize) -> bool,
    ) -> Option<Self> {
        let start = length.saturating_sub(radius);
        let mut next = Self { start, costs: [OUTSIDE; WIDTH] };
        let mut min = OUTSIDE;
        for j in start..=reference_len.min(length + radius) {
            let mut cost = self.get(j) + 1;
            if j > 0 {
                cost = cost.min(next.get(j - 1) + 1)
                    .min(self.get(j - 1) + u8::from(!matches(j - 1)));
            }
            min = min.min(cost);
            next.costs[j - start] = cost.min(OUTSIDE);
        }
        (min as usize <= radius).then_some(next)
    }
}

struct Neighborhood<'a> {
    guide: Vec<Action>,
    objective: Option<&'a Objective>,
    threshold: (u8, i32),
    radius: usize,
    deadline: Instant,
}

impl Neighborhood<'_> {
    fn walk(
        &self,
        state: &mut FastEngine,
        path: &mut Vec<Move>,
        band: &Band,
        exclude: Option<&Move>,
        best: &mut Option<Line>,
    ) {
        if path.len() >= 256 || Instant::now() >= self.deadline {
            return;
        }
        let mut legal = Vec::new();
        state.legal_actions(|a| legal.push(a), None);
        for action in legal {
            let Some(next) = band.extend(path.len() + 1, self.guide.len(), self.radius, |j| {
                self.guide[j].matches(state, action)
            }) else {
                continue;
            };
            for (mut child, movement) in action_children(state, action, self.deadline) {
                if exclude == Some(&movement) {
                    continue;
                }
                path.push(movement);
                if child.is_finished() {
                    let value = rank(&child, self.objective);
                    if next.get(self.guide.len()) as usize <= self.radius
                        && value.1 > self.threshold.1 && value.0 >= self.threshold.0
                        && best.as_ref().is_none_or(|other| value > other.rank)
                    {
                        *best = Some(Line { rank: value, moves: path.clone() });
                    }
                } else {
                    self.walk(&mut child, path, &next, None, best);
                }
                path.pop();
                if Instant::now() >= self.deadline {
                    return;
                }
            }
        }
    }
}

pub(super) fn improve(
    root: &FastEngine,
    source: &Line,
    objective: Option<&Objective>,
    radius: usize,
    deadline: Instant,
) -> Option<Line> {
    let mut state = root.clone_with_selector(ExplicitQueueSelect::default());
    let mut guide = Vec::with_capacity(source.moves.len());
    let mut starts = Vec::with_capacity(source.moves.len());
    for m in &source.moves {
        if state.is_finished() || Instant::now() >= deadline {
            return None;
        }
        let token = if m.action < 0 {
            Action::Other(m.action)
        } else {
            let slot = m.action as usize;
            if slot >= state.hand_len() {
                return None;
            }
            Action::Card(state.hand_card_id(slot).into(), state.card_up_of(state.hand_card_handle(slot)))
        };
        guide.push(token);
        starts.push(state.clone_with_selector(AutoSelect));
        state.step_with_selects(m.action, m.selects.clone()).ok()?;
    }
    if !state.is_finished() || state.unmodeled_len() != 0 || rank(&state, objective) != source.rank {
        return None;
    }
    let search = Neighborhood { guide, objective, threshold: source.rank, radius, deadline };
    // Partition at the first different command (including a new target for
    // the same card). A later shift of hand slots need not cost another edit.
    starts.par_iter_mut().enumerate().filter_map(|(i, board)| {
        let mut best = None;
        let mut path = source.moves[..i].to_vec();
        search.walk(board, &mut path, &Band::exact(i, radius), Some(&source.moves[i]), &mut best);
        best
    }).max_by_key(|candidate| candidate.rank)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::replay;
    use std::time::Duration;

    #[test]
    fn band_matches_full_edit_distance_including_long_lines_and_shifted_slots() {
        for n in [1, 5, 33, 64, 200, 256] {
            let guide: Vec<_> = (0..n).map(|i| i % 7).collect();
            for pivot in [0, n / 2, n - 1] {
                for (removed, inserted) in [(0, vec![9]), (1, vec![]), (1, vec![8]), (0, vec![1, 2, 3, 4, 5, 6])] {
                    let mut path = guide.clone();
                    path.splice(pivot..pivot + removed, inserted);
                    for radius in 1..=MAX_EDITS {
                        let mut full: Vec<_> = (0..=n).map(|j| pivot.abs_diff(j)).collect();
                        let mut band = Some(Band::exact(pivot, radius));
                        for (i, a) in path.iter().enumerate().skip(pivot) {
                            let mut row = vec![i + 1];
                            for (j, b) in guide.iter().enumerate() {
                                row.push((row[j] + 1).min(full[j + 1] + 1).min(full[j] + usize::from(a != b)));
                            }
                            full = row;
                            band = band.and_then(|prev| prev.extend(i + 1, n, radius, |j| *a == guide[j]));
                            let bound = band.as_ref().map_or(OUTSIDE as usize, |b| b.get(n) as usize);
                            assert_eq!(bound.min(radius + 1), full[n].min(radius + 1));
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn edits_rebuild_legal_commands_and_reject_unfinished_or_expired_input() {
        let tower = replay::reorder::tests::simple(1);
        let root: FastEngine = tower.start().unwrap();
        let focus = (0..2).find(|&i| root.hand_card_id(i) == "focus").unwrap() as i32;
        let path = [focus, -1].map(|action| Move { action, selects: vec![] }).to_vec();
        let mut source = Line { rank: (0, 0), moves: path };
        let limit = Instant::now() + Duration::from_secs(2);
        assert!(improve(&root, &source, None, 1, Instant::now()).is_none());
        let better = improve(&root, &source, None, 1, limit).unwrap();
        assert_eq!(better.rank, (0, 38));
        let mut commands: Vec<_> = better.moves.iter().map(replay::Command::from).collect();
        let trace = replay::trace(&tower, &commands).unwrap();
        replay::same_targets(&tower, &mut commands, &trace).unwrap();
        assert_eq!(trace["frames"][2]["score"], 38);
        source.moves.pop();
        assert!(improve(&root, &source, None, 1, limit).is_none());
    }
}
