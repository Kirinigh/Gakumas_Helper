//! Full-turn expansion and explicit Select branching adapted from tower-assistant.
use crate::{tower::Objective, Move};
use engine_core::sim::{
    AutoSelect, CapturedSelect, EndgameCaptureSelect, ExplicitQueueSelect, FastEngine, FastErr,
    NoopObserver, SelectDriver, SimCore,
};
use std::cmp::Reverse;
use std::collections::{HashMap, HashSet, VecDeque};
use std::time::Instant;

const MAX_FRONTIER: usize = 3072;
const MAX_LEAVES: usize = 112;
const MAX_VARIANTS: usize = 256;

#[derive(Clone)]
pub struct Branch {
    pub state: FastEngine,
    pub moves: Vec<Move>,
    /// Start of this expansion, excluding choices inherited from earlier turns.
    pub turn_start: usize,
}

impl Branch {
    pub fn turn_moves(&self) -> &[Move] {
        &self.moves[self.turn_start..]
    }
}

pub fn prefix(root: &FastEngine, route: &[Move], until: i32) -> Option<Branch> {
    let mut state = root.clone_with_selector(ExplicitQueueSelect::default());
    let mut length = 0;
    for movement in route {
        if state.turn() >= until || state.is_finished() {
            break;
        }
        state
            .step_with_selects(movement.action, movement.selects.clone())
            .ok()?;
        length += 1;
    }
    if state.unmodeled_len() != 0 {
        return None;
    }
    Some(Branch {
        state: state.clone_with_selector(AutoSelect),
        moves: route[..length].to_vec(),
        turn_start: length,
    })
}

pub fn distinct(state: &FastEngine, seen: &mut HashSet<(u64, u64, i32)>) -> bool {
    state_key(state).is_none_or(|key| seen.insert(key))
}

fn state_key(state: &FastEngine) -> Option<(u64, u64, i32)> {
    state.exact_tt_key(true).map(|(a, b)| (a, b, state.score_of()))
}

fn combinations(
    start: usize,
    len: usize,
    min: usize,
    max: usize,
    current: &mut Vec<usize>,
    out: &mut Vec<Vec<usize>>,
) {
    if out.len() >= MAX_VARIANTS {
        return;
    }
    if current.len() >= min {
        out.push(current.clone());
    }
    if current.len() < max {
        for index in start..len {
            current.push(index);
            combinations(index + 1, len, min, max, current, out);
            current.pop();
            if out.len() >= MAX_VARIANTS {
                break;
            }
        }
    }
}

type CapturedState = SimCore<NoopObserver, EndgameCaptureSelect>;

fn variants<T>(
    state: &FastEngine,
    action: i32,
    selections: &mut Vec<Vec<usize>>,
    children: &mut Vec<(T, Move)>,
    project: &mut impl FnMut(&CapturedState) -> T,
    deadline: Instant,
) {
    if selections.len() > 12 || children.len() >= MAX_VARIANTS || Instant::now() >= deadline {
        return;
    }
    // Start again at the same command boundary for each choice. The number
    // and order of later prompts can change with the selected copy target.
    let mut child = state.clone_with_selector(EndgameCaptureSelect::new(None));
    child.selector_mut().arm_slice(selections);
    match child.step(action) {
        Ok(()) if child.unmodeled_len() == 0 => {
            let movement = Move {
                action,
                selects: selections.clone(),
            };
            children.push((project(&child), movement));
        }
        Err(FastErr::SelectRequired) => {
            let mut options = Vec::new();
            match child.selector_mut().take_captured() {
                Some(CapturedSelect::Menu { len, min, max }) => {
                    combinations(0, len, min, max, &mut Vec::new(), &mut options);
                }
                Some(CapturedSelect::Fixed(choice)) => options.push(choice),
                None => return,
            }
            for choice in options {
                selections.push(choice);
                variants(state, action, selections, children, project, deadline);
                selections.pop();
                if children.len() >= MAX_VARIANTS || Instant::now() >= deadline {
                    break;
                }
            }
        }
        // A failed or unmodeled branch can never become a replay candidate.
        _ => {}
    }
}

/// The edit search filters by action first. Regenerate every prompt from
/// the resulting position, including choices that change later menus.
pub(crate) fn action_children(
    state: &FastEngine,
    action: i32,
    deadline: Instant,
) -> Vec<(FastEngine, Move)> {
    let mut results = Vec::new();
    variants(
        state,
        action,
        &mut Vec::new(),
        &mut results,
        &mut |child| child.clone_with_selector(AutoSelect),
        deadline,
    );
    results
}

fn children<T>(
    state: &mut FastEngine,
    deadline: Instant,
    mut project: impl FnMut(&CapturedState) -> T,
) -> Vec<(T, Move)> {
    let mut actions = Vec::new();
    state.legal_actions(|action| actions.push(action), None);
    let mut results = Vec::new();
    for action in actions {
        variants(
            state,
            action,
            &mut Vec::new(),
            &mut results,
            &mut project,
            deadline,
        );
    }
    results
}

/// A different copy of the same card can produce an equivalent child.
/// Put the recorded answer first only within that exact state, before
/// deduplication. Keep other choices and their solver slots in order.
fn prefer_recorded_copy(next: &mut [(FastEngine, Move)], recorded: &Move) {
    let Some(i) = next.iter().position(|(_, m)| m == recorded) else {
        return;
    };
    let Some(key) = state_key(&next[i].0) else {
        return;
    };
    if let Some(j) = next[..i].iter().position(|(state, movement)| {
        movement.action == recorded.action && state_key(state) == Some(key)
    }) {
        next.swap(i, j);
    }
}

pub fn expand_turn(start: Branch, guide: &[Move], deadline: Instant) -> Vec<Branch> {
    let turn_start = start.moves.len();
    let turn = start.state.turn();
    let mut queue = VecDeque::from([start]);
    let mut seen = HashSet::new();
    let mut leaves = Vec::new();
    let mut visited = 0;
    while visited < MAX_FRONTIER && Instant::now() < deadline {
        let Some(mut branch) = queue.pop_front() else {
            break;
        };
        if !distinct(&branch.state, &mut seen) {
            continue;
        }
        visited += 1;
        if branch.state.turn() > turn || branch.state.is_finished() {
            leaves.push(branch);
            continue;
        }
        if branch.moves.len() >= 256 {
            continue;
        }
        let mut next = children(&mut branch.state, deadline, |child| {
            child.clone_with_selector(AutoSelect)
        });
        // Near the visit limit, also finish alternatives that changed
        // only a menu answer. Generate legal moves from each actual state.
        // Only an exact prefix can prioritize a recorded command.
        let path = &branch.moves[turn_start..];
        let depth = path.len();
        let on_route = depth < guide.len() && guide.starts_with(path);
        let urgent = depth < guide.len()
            && visited + queue.len() + next.len() > MAX_FRONTIER - MAX_LEAVES
            && path.iter().zip(guide).all(|(a, b)| a.action == b.action);
        if urgent && on_route {
            // Pushed last so it is first in the deque.
            next.sort_by_key(|(_, movement)| movement == &guide[depth]);
        } else if on_route && !guide[depth].selects.is_empty() {
            prefer_recorded_copy(&mut next, &guide[depth]);
        }
        for (state, movement) in next {
            let mut moves = branch.moves.clone();
            moves.push(movement);
            let child = Branch {
                state,
                moves,
                turn_start,
            };
            if urgent {
                if queue.len() == MAX_FRONTIER {
                    queue.pop_back();
                }
                queue.push_front(child);
            } else {
                queue.push_back(child);
                if queue.len() >= MAX_FRONTIER {
                    break;
                }
            }
        }
    }
    if leaves.len() <= MAX_LEAVES {
        return leaves;
    }
    // Preserve a spread of alternatives as well as the strongest immediate
    // states. Review is only a tie breaker outside the original Plan2 tower.
    leaves.sort_by_key(|branch| {
        Reverse((
            branch.state.score_of(),
            branch.state.remaining_plays(),
            branch.state.review(),
        ))
    });
    let half = MAX_LEAVES / 2;
    let mut slots: Vec<_> = (0..half)
        .chain((0..half).map(|i| half + i * (leaves.len() - half) / half))
        .collect();
    if !guide.is_empty() {
        reserve_alternatives(leaves.iter().map(Branch::turn_moves), guide, &mut slots[half..]);
    }
    slots.into_iter().map(|i| leaves[i].clone()).collect()
}

/// Keep the strongest half untouched. Cover both different first moves
/// and late deviations without expanding the number of solver jobs.
fn reserve_alternatives<'a>(
    moves: impl Iterator<Item = &'a [Move]>,
    guide: &[Move],
    spread: &mut [usize],
) {
    // Distinguish each opening action, then each deviation point. A new
    // answer to the same menu gets its own group alongside changing cards.
    let groups: Vec<_> = moves
        .map(|path| {
            let shared = path.iter().zip(guide).take_while(|(a, b)| a == b).count();
            let first = (shared == 0).then_some(path[0].action);
            let menu = path.get(shared).zip(guide.get(shared))
                .is_some_and(|(a, b)| a.action == b.action);
            (shared, first, menu)
        })
        .collect();
    let half = MAX_LEAVES / 2;
    let mut seen: HashSet<_> = groups[..half].iter().copied().collect();
    let mut keep: Vec<_> = spread.iter().map(|&i| seen.insert(groups[i])).collect();
    for (rank, &group) in groups.iter().enumerate().skip(half) {
        if !seen.insert(group) {
            continue;
        }
        let Some(slot) = (0..spread.len())
            .filter(|&i| !keep[i])
            .min_by_key(|&i| spread[i].abs_diff(rank))
        else {
            break;
        };
        spread[slot] = rank;
        keep[slot] = true;
    }
}

pub fn rank<S: SelectDriver>(
    state: &SimCore<NoopObserver, S>,
    objective: Option<&Objective>,
) -> (u8, i32) {
    (
        objective.map_or(0, |goal| goal.stars(state)),
        state.score_of(),
    )
}

struct Candidate {
    order: Reverse<(i32, i32)>,
    next: Successor,
}

// Rust 1.93 uses insertion sort through 20 entries. For longer menus,
// shrinking each entry can change how the unstable sort breaks ties.
fn needs_full_order(entries: &[(Candidate, Move)]) -> bool {
    entries.len() > 20
        && entries
            .windows(2)
            .any(|pair| pair[0].0.order == pair[1].0.order)
}

enum Successor {
    Finished((u8, i32)),
    Live(usize),
}

pub struct Tail {
    pub deadline: Instant,
    pub nodes: u64,
    pub best: (u8, i32),
    pub moves: Vec<Move>,
    seen: HashMap<(u64, u64), i32>,
}

impl Tail {
    pub fn new(deadline: Instant, best: (u8, i32)) -> Self {
        Self {
            deadline,
            nodes: 0,
            best,
            moves: Vec::new(),
            seen: HashMap::new(),
        }
    }

    fn enter(&mut self, depth: usize) -> bool {
        if depth > 256 || Instant::now() >= self.deadline {
            return false;
        }
        self.nodes += 1;
        true
    }

    fn finish(&mut self, path: &[Move], candidate: (u8, i32)) {
        if candidate > self.best && candidate.1 > self.best.1 {
            self.best = candidate;
            path.clone_into(&mut self.moves);
        }
    }

    pub fn visit(
        &mut self,
        state: &mut FastEngine,
        path: &mut Vec<Move>,
        objective: Option<&Objective>,
    ) {
        if !self.enter(path.len()) {
            return;
        }
        if state.is_finished() {
            self.finish(path, rank(state, objective));
            return;
        }
        if let Some(key) = state.exact_tt_key(true) {
            if self
                .seen
                .get(&key)
                .is_some_and(|&score| score >= state.score_of())
            {
                return;
            }
            if self.seen.len() < 100_000 {
                self.seen.insert(key, state.score_of());
            }
        }
        // Sort the move and rank for each terminal without carrying its whole simulator.
        // Keep the original traversal order, including ties and menu choices.
        let mut live = Vec::new();
        let mut next = children(state, self.deadline, |child| {
            let order = Reverse((child.score_of(), child.review()));
            let next = if child.is_finished() {
                Successor::Finished(rank(child, objective))
            } else {
                let slot = live.len();
                live.push(child.clone_with_selector(AutoSelect));
                Successor::Live(slot)
            };
            Candidate { order, next }
        });
        next.sort_unstable_by_key(|(candidate, _)| candidate.order);
        if needs_full_order(&next) {
            // A large tied menu can have a different unstable permutation
            // with small records. Use the original simulator-sized ordering.
            let mut full = children(state, self.deadline, |child| {
                child.clone_with_selector(AutoSelect)
            });
            full.sort_unstable_by_key(|(game, _)| Reverse((game.score_of(), game.review())));
            for (mut child, movement) in full {
                path.push(movement);
                self.visit(&mut child, path, objective);
                path.pop();
                if Instant::now() >= self.deadline {
                    break;
                }
            }
            return;
        }
        for (candidate, movement) in next {
            path.push(movement);
            match candidate.next {
                Successor::Finished(rank) => {
                    if self.enter(path.len()) {
                        self.finish(path, rank);
                    }
                }
                Successor::Live(i) => self.visit(&mut live[i], path, objective),
            }
            path.pop();
            if Instant::now() >= self.deadline {
                break;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finished_branches_respect_rank_depth_and_deadline() {
        let now = Instant::now();
        let play = |action| Move {
            action,
            selects: vec![vec![1]],
        };
        let mut past = Tail::new(now, (2, 80));
        assert!(!past.enter(1));
        assert_eq!(past.nodes, 0);

        let mut tail = Tail::new(now + std::time::Duration::from_secs(5), (2, 80));
        assert!(!tail.enter(257));
        assert!(tail.enter(256));
        tail.finish(&[play(1)], (1, 100));
        tail.finish(&[play(2)], (3, 80));
        assert!(tail.moves.is_empty());
        tail.finish(&[play(3)], (3, 81));
        tail.finish(&[play(4)], (3, 81));
        assert_eq!(tail.best, (3, 81));
        assert_eq!(tail.moves, [play(3)]);
        assert_eq!(tail.nodes, 1);
    }

    #[test]
    fn tied_menu_keeps_the_original_sort_when_record_size_changes_order() {
        let choices: Vec<_> = (0..21)
            .map(|i| {
                let movement = Move {
                    action: 1,
                    selects: vec![vec![i]],
                };
                let choice = Candidate {
                    order: Reverse((8, 1)),
                    next: Successor::Finished((2, 8)),
                };
                (choice, movement)
            })
            .collect();
        assert!(!needs_full_order(&choices[..20]));
        assert!(needs_full_order(&choices));
    }

    #[test]
    fn spread_keeps_new_openings_late_choices_and_the_recorded_target() {
        let play = |action| Move { action, selects: vec![] };
        let copy = |slot| Move { action: 2, selects: vec![vec![0], vec![slot]] };
        let guide = [play(0), copy(1), play(3)];
        let half = MAX_LEAVES / 2;
        let mut ranked = vec![vec![play(1)]; half * 3];
        // Even ranks in the spread are already sampled. Keep the only
        // representative of a new opening as well as the strong half.
        ranked[half] = vec![play(4)];
        ranked[half + 1] = vec![play(0), copy(2), play(3)];
        ranked[half + 3] = vec![play(0), play(3)];
        ranked[half + 5] = vec![play(0), copy(1), play(4)];
        ranked[half + 7] = guide.to_vec();
        let mut slots: Vec<_> = (half..ranked.len()).step_by(2).collect();
        reserve_alternatives(ranked.iter().map(Vec::as_slice), &guide, &mut slots);
        for offset in [0, 1, 3, 5, 7] {
            assert!(slots.contains(&(half + offset)));
        }
        assert_eq!(slots.iter().collect::<HashSet<_>>().len(), half);
        assert!(slots.into_iter().all(|slot| slot >= half));
    }
}
