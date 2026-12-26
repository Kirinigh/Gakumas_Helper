//! Use a completed rollout as an anchor, retaining alternative setups
//! alongside the best finished continuations. All menu choices are local.
use super::{action_children, distinct, Beam, Candidate, FastEngine, Instant, Line, Mechanic, Move};
use engine_core::sim::ExplicitQueueSelect;
use std::collections::HashSet;
use std::rc::Rc;

// The form includes the upgrade. Customization level is a search hint;
// it never establishes a physical card's identity for replay.
#[derive(Clone, Copy, PartialEq)]
enum Hint {
    Card(u16, i32),
    Other(i32),
}

type Guide = Vec<Vec<Hint>>;

fn guide(root: &FastEngine, line: &Line) -> Option<Guide> {
    let mut turns = Guide::new();
    let mut state = root.clone_with_selector(ExplicitQueueSelect::default());
    for m in &line.moves {
        if state.is_finished() || m.action >= state.hand_len() as i32 {
            return None;
        }
        let turn = state.turn() as usize;
        if turns.len() <= turn {
            turns.resize_with(turn + 1, Vec::new);
        }
        turns[turn].push(if m.action < 0 {
            Hint::Other(m.action)
        } else {
            let card = state.hand_card_handle(m.action as usize);
            Hint::Card(state.tower_form(card), state.card_cust_of(card))
        });
        state.step_with_selects(m.action, m.selects.clone()).ok()?;
    }
    (state.is_finished() && state.unmodeled_len() == 0 && state.score_of() == line.rank.1)
        .then_some(turns)
}

fn matches(state: &FastEngine, hint: Hint, action: i32) -> bool {
    if action < 0 {
        return hint == Hint::Other(action);
    }
    let card = state.hand_card_handle(action as usize);
    hint == Hint::Card(state.tower_form(card), state.card_cust_of(card))
}

struct Continuation {
    line: Rc<Line>,
    cursor: usize,
    setup: f32,
}

impl Beam {
    fn finish(
        &mut self,
        child: &FastEngine,
        prefix: &[Move],
        mut cursor: usize,
        hints: &Guide,
    ) -> Option<Line> {
        let mut state = child.clone();
        let mut moves = prefix.to_vec();
        let mut actions = Vec::with_capacity(8);
        while !state.is_finished() {
            if moves.len() >= 256 || Instant::now() >= self.stop {
                return None;
            }
            actions.clear();
            state.legal_actions(|a| actions.push(a), None);
            if actions.is_empty() {
                return None;
            }
            let turn = state.turn();
            let mut chosen = None;
            if let Some(hints) = hints.get(turn as usize) {
                for (i, &hint) in hints.iter().enumerate().skip(cursor) {
                    if let Some(&a) = actions.iter().find(|&&a| matches(&state, hint, a)) {
                        chosen = Some(a);
                        cursor = i + 1;
                        break;
                    }
                }
            }
            let action = chosen.unwrap_or_else(|| actions[self.rng.next() as usize % actions.len()]);
            let mut selects = Vec::new();
            state.step_recording_selects(action, &mut selects).ok()?;
            if state.unmodeled_len() != 0 {
                return None;
            }
            moves.push(Move { action, selects });
            if state.turn() != turn {
                cursor = 0;
            }
        }
        self.finishes += 1;
        Some(Line { rank: (0, state.score_of()), moves })
    }

    pub(super) fn project(&mut self, root: &FastEngine, line: &Line, mechanic: Mechanic) -> Option<Line> {
        let mut best = Rc::new(line.clone());
        let mut legal = Vec::with_capacity(8);
        while Instant::now() < self.stop {
            let Some(hints) = guide(root, &best) else { break };
            let mut current = vec![Candidate {
                state: Box::new(root.clone()),
                path: Vec::new(),
                key: Continuation { line: best.clone(), cursor: 0, setup: 0. },
            }];
            let initial = self.finishes;
            let mut seen = HashSet::new();
            while !current.is_empty() && Instant::now() < self.stop {
                let mut next = Vec::new();
                seen.clear();
                for mut node in current {
                    if Instant::now() >= self.stop {
                        break;
                    }
                    if node.path.len() >= 256 {
                        continue;
                    }
                    legal.clear();
                    node.state.legal_actions(|a| legal.push(a), None);
                    for &a in &legal {
                        for (mut child, m) in action_children(&node.state, a, self.stop) {
                            if !distinct(&child, &mut seen) {
                                continue;
                            }
                            let cursor = if child.turn() == node.state.turn() {
                                node.key.cursor + 1
                            } else {
                                0
                            };
                            // The parent path is an exact prefix of its witness.
                            let reuse = node.key.line.moves.get(node.path.len()) == Some(&m);
                            let mut path = node.path.clone();
                            path.push(m);
                            let line = if reuse {
                                node.key.line.clone()
                            } else if let Some(line) = self.finish(&child, &path, cursor, &hints) {
                                Rc::new(line)
                            } else {
                                continue;
                            };
                            if line.rank.1 > best.rank.1 {
                                best = line.clone();
                            }
                            if !child.is_finished() {
                                let setup = self.features.setup(&mut child, mechanic);
                                let key = Continuation { line, cursor, setup };
                                next.push(Candidate { state: Box::new(child), path, key });
                                if next.len() >= 512 {
                                    select(&mut next, 128);
                                }
                            }
                        }
                    }
                }
                select(&mut next, 64);
                current = next;
            }
            if initial == self.finishes {
                break;
            }
        }
        (best.rank.1 > line.rank.1).then(|| Rc::unwrap_or_clone(best))
    }
}

fn select(nodes: &mut Vec<Candidate<Continuation>>, width: usize) {
    if nodes.len() <= width {
        return;
    }
    nodes.sort_by_key(|n| std::cmp::Reverse(n.key.line.rank.1));
    let mut keep = vec![false; nodes.len()];
    let mut seen = HashSet::new();
    let mut count = 0;
    for (i, n) in nodes.iter().enumerate() {
        let s = &n.state;
        let mut hand: Vec<_> = (0..s.hand_len()).map(|slot| {
            let c = s.hand_card_handle(slot);
            (s.tower_form(c), s.card_cust_of(c))
        }).collect();
        hand.sort_unstable();
        let novel = seen.insert((s.turn(), s.remaining_plays(), hand));
        if i < width / 2 || novel {
            keep[i] = true;
            count += 1;
            if count == width * 3 / 4 {
                break;
            }
        }
    }
    // Give a quarter of the seats to prepared resources. Compare setups
    // within each turn so extra plays cannot artificially advance a branch.
    let mut rest: Vec<_> = (0..nodes.len()).filter(|&i| !keep[i]).collect();
    rest.sort_by(|&a, &b| nodes[b].key.setup.total_cmp(&nodes[a].key.setup));
    let mut turns = HashSet::new();
    while count < width {
        turns.clear();
        for &i in &rest {
            if !keep[i] && turns.insert(nodes[i].state.turn()) {
                keep[i] = true;
                count += 1;
                if count == width {
                    break;
                }
            }
        }
    }
    let mut it = keep.into_iter();
    nodes.retain(|_| it.next().unwrap());
}
