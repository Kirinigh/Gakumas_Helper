//! Full-turn expansion and explicit Select branching adapted from tower-assistant.
use crate::Move;
use engine_core::sim::{
    AutoSelect, CapturedSelect, EndgameCaptureSelect, ExplicitQueueSelect, FastEngine, FastErr,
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
    })
}

pub fn distinct(state: &FastEngine, seen: &mut HashSet<(u64, u64, i32)>) -> bool {
    state
        .exact_tt_key(true)
        .is_none_or(|(a, b)| seen.insert((a, b, state.score_of())))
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

fn variants(
    state: &FastEngine,
    action: i32,
    selections: &mut Vec<Vec<usize>>,
    children: &mut Vec<(FastEngine, Move)>,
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
            children.push((child.clone_with_selector(AutoSelect), movement));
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
                variants(state, action, selections, children, deadline);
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

fn children(state: &mut FastEngine, deadline: Instant) -> Vec<(FastEngine, Move)> {
    let mut actions = Vec::new();
    state.legal_actions(|action| actions.push(action), None);
    let mut results = Vec::new();
    for action in actions {
        variants(state, action, &mut Vec::new(), &mut results, deadline);
    }
    results
}

pub fn expand_turn(start: Branch, deadline: Instant) -> Vec<Branch> {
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
        for (state, movement) in children(&mut branch.state, deadline) {
            let mut moves = branch.moves.clone();
            moves.push(movement);
            queue.push_back(Branch { state, moves });
            if queue.len() >= MAX_FRONTIER {
                break;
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
    let mut retained = leaves[..half].to_vec();
    for index in 0..half {
        retained.push(leaves[half + index * (leaves.len() - half) / half].clone());
    }
    retained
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

    pub fn visit(
        &mut self,
        state: &mut FastEngine,
        path: &mut Vec<Move>,
        rank: &impl Fn(&FastEngine) -> (u8, i32),
    ) {
        if Instant::now() >= self.deadline || path.len() > 256 {
            return;
        }
        self.nodes += 1;
        if state.is_finished() {
            let candidate = rank(state);
            if candidate > self.best && candidate.1 > self.best.1 {
                self.best = candidate;
                self.moves.clone_from(path);
            }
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
        let mut next = children(state, self.deadline);
        next.sort_unstable_by_key(|(game, _)| Reverse((game.score_of(), game.review())));
        for (mut child, movement) in next {
            path.push(movement);
            self.visit(&mut child, path, rank);
            path.pop();
            if Instant::now() >= self.deadline {
                break;
            }
        }
    }
}
