//! Reorder two adjacent turns of a finished line, keeping the same physical
//! cards and secondary targets. This never supplies a root to the main search.
use super::*;
use std::time::Instant;

const WINDOW_NODES: usize = 4096;

// A generated number alone is not an identity. Compare every allocation with
// the original action that caused it, including duplicates of generated cards.
#[derive(Clone, PartialEq)]
pub(super) enum Birth {
    Copy(u16, u16, Option<String>, Option<String>),
    Generated(u16, u16, bool, Option<String>),
}

impl Instances {
    fn known(&self, handle: u16) -> bool {
        self.cards.contains_key(&handle)
            || self.births.iter().any(|birth| match birth {
                Birth::Copy(_, dest, ..) | Birth::Generated(dest, ..) => *dest == handle,
            })
    }
}

#[derive(Clone, PartialEq)]
struct Target {
    id: String,
    handle: u16,
    form: u16,
    up: i8,
    custom: i8,
    growth: Option<String>,
    zone: &'static str,
}

#[derive(Clone, PartialEq)]
pub(super) struct Prompt {
    effect: String,
    bounds: (i32, i32),
    targets: Vec<Target>,
}

impl Prompt {
    pub(super) fn capture(
        state: &Instances,
        zones: &HashMap<u16, &'static str>,
        bounds: (i32, i32),
        cards: &[SelectCand],
        slots: &[usize],
    ) -> std::result::Result<Self, FastErr> {
        let mut targets = Vec::new();
        for &slot in slots {
            let card = cards.get(slot).ok_or(FastErr::InvalidSelect)?;
            let handle = card.handle;
            if handle == u16::MAX || !state.known(handle) {
                return Err(FastErr::InvalidSelect);
            }
            let id = state.id(handle);
            if cards
                .iter()
                .filter(|c| c.handle != u16::MAX && state.id(c.handle) == id)
                .count()
                != 1
            {
                return Err(FastErr::InvalidSelect);
            }
            targets.push(Target {
                id,
                handle,
                form: card.form_idx,
                up: card.up,
                custom: card.cust_count,
                growth: state.identities.get(&handle).cloned(),
                zone: *zones.get(&handle).ok_or(FastErr::InvalidSelect)?,
            });
        }
        Ok(Self {
            effect: state.effects.last().ok_or(FastErr::InvalidSelect)?.clone(),
            bounds,
            targets,
        })
    }
}

#[derive(PartialEq)]
struct Played {
    handle: u16,
    form: String,
    up: i32,
    custom: i32,
    growth: Option<String>,
    cost: i32,
}

impl Played {
    fn at(state: &Board, slot: usize) -> Option<Self> {
        if slot >= state.hand_len() {
            return None;
        }
        let handle = state.hand_card_handle(slot);
        let ids = state.observer().0.borrow();
        ids.known(handle).then(|| Self {
            handle,
            form: state.card_id_of(handle).to_owned(),
            up: state.card_up_of(handle),
            custom: state.card_cust_of(handle),
            growth: ids.identities.get(&handle).cloned(),
            cost: state.tower_panic_cost(slot),
        })
    }
}

struct Step {
    turn: i32,
    card: Option<Played>,
    menus: Vec<Prompt>,
    births: Vec<Birth>,
}

fn advance(state: &mut Board, command: Command) -> Option<Step> {
    if !legal(state, command.action) {
        return None;
    }
    let card = match command.action {
        -1 => None,
        n => Some(Played::at(state, usize::try_from(n).ok()?)?),
    };
    let turn = state.turn();
    let instances = state.observer().0.clone();
    let before = instances.borrow().births.len();
    let zones = if command.targets.is_empty() && command.selects.is_empty() {
        HashMap::new()
    } else {
        card_zones(state)
    };
    *state.selector_mut() = Choices {
        instances: instances.clone(),
        zones,
        requested: command.targets,
        explicit: ExplicitQueueSelect::new(command.selects),
        bindings: Some(Vec::new()),
        menus: Vec::new(),
    };
    state.step(command.action).ok()?;
    if state.unmodeled_len() != 0 {
        return None;
    }
    let births = instances.borrow().births.get(before..)?.to_vec();
    let menus = state.selector_mut().bindings.take()?;
    Some(Step {
        turn,
        card,
        menus,
        births,
    })
}

impl Step {
    fn locate(&self, state: &Board) -> Option<i32> {
        let Some(card) = &self.card else {
            return Some(-1);
        };
        let mut slots = (0..state.hand_len()).filter(|&i| state.hand_card_handle(i) == card.handle);
        let slot = slots.next()?;
        slots.next().is_none().then_some(slot as i32)
    }

    fn play(&self, state: &mut Board, action: i32) -> Option<Move> {
        let targets = self
            .menus
            .iter()
            .map(|menu| menu.targets.iter().map(|c| c.id.clone()).collect())
            .collect();
        let command = Command {
            action,
            targets,
            selects: Vec::new(),
        };
        let result = advance(state, command)?;
        if result.card != self.card || result.menus != self.menus || result.births != self.births {
            return None;
        }
        let selects = state
            .selector_mut()
            .menus
            .iter()
            .map(|menu| serde_json::from_value(menu["slots"].clone()).ok())
            .collect::<Option<_>>()?;
        Some(Move { action, selects })
    }
}

// SimCore clones share their observer by default. Isolate each attempted
// ordering so that a discarded copy or growth cannot leak into a sibling.
fn fork(state: &Board) -> Board {
    let mut new = state.clone_with_selector(Choices::default());
    *new.observer_mut() = Monitor(Rc::new(RefCell::new(state.observer().0.borrow().clone())));
    new
}

pub(crate) struct Outcome {
    pub score: i32,
    pub stars: u8,
    pub moves: Vec<Move>,
}

impl Outcome {
    fn accepts(&self, score: i32, stars: u8, prioritize_stars: bool) -> bool {
        score > self.score && (!prioritize_stars || stars >= self.stars)
    }
}

struct Window<'a> {
    tower: &'a Tower,
    steps: &'a [Step],
    start: usize,
    end: usize,
    deadline: Instant,
    visits: usize,
    prioritize_stars: bool,
    winner: &'a mut Outcome,
}

impl Window<'_> {
    fn visit(&mut self, state: &Board, used: u32, moves: &mut Vec<Move>, changed: bool) {
        if moves.len() == self.end {
            if changed {
                self.finish(state, moves);
            }
            return;
        }
        if state.is_finished() || state.turn() > self.steps[self.end - 1].turn {
            return;
        }
        for i in self.start..self.end {
            if self.visits == 0 || Instant::now() >= self.deadline {
                return;
            }
            let bit = 1 << (i - self.start);
            if used & bit != 0 {
                continue;
            }
            let step = &self.steps[i];
            let Some(action) = step.locate(state) else {
                continue;
            };
            self.visits -= 1;
            let mut child = fork(state);
            let Some(next) = step.play(&mut child, action) else {
                continue;
            };
            let different = changed || i != moves.len();
            moves.push(next);
            self.visit(&child, used | bit, moves, different);
            moves.pop();
        }
    }

    // Outside the window, preserve the turn, order and every target.
    // Slot numbers can change even when the surviving cards do not.
    fn finish(&mut self, state: &Board, prefix: &[Move]) -> Option<()> {
        let mut game = fork(state);
        let mut candidate = prefix.to_vec();
        for step in &self.steps[self.end..] {
            if Instant::now() >= self.deadline || game.turn() != step.turn {
                return None;
            }
            let action = step.locate(&game)?;
            candidate.push(step.play(&mut game, action)?);
        }
        if game.is_finished() && game.score_of() > self.winner.score {
            let stars = self.tower.stars(&game);
            if self.winner.accepts(game.score_of(), stars, self.prioritize_stars) {
                *self.winner = Outcome {
                    score: game.score_of(),
                    stars,
                    moves: candidate,
                };
            }
        }
        Some(())
    }
}

fn pass(
    tower: &Tower,
    original: &[Move],
    score: i32,
    prioritize_stars: bool,
    deadline: Instant,
) -> Option<Outcome> {
    let mut state = opening(tower).ok()?;
    let mut turns = Vec::new();
    let mut steps = Vec::<Step>::new();
    for (i, m) in original.iter().enumerate() {
        if Instant::now() >= deadline {
            return None;
        }
        if steps.last().is_none_or(|s| s.turn != state.turn()) {
            turns.push((i, fork(&state)));
        }
        steps.push(advance(&mut state, Command::from(m))?);
    }
    if !state.is_finished() || state.score_of() != score {
        return None;
    }
    let mut winner = Outcome {
        score,
        stars: tower.stars(&state),
        moves: Vec::new(),
    };
    for (j, (start, root)) in turns.iter().enumerate() {
        if Instant::now() >= deadline {
            break;
        }
        let end = turns.get(j + 2).map_or(steps.len(), |p| p.0);
        // Bound both stack depth and work on long combos. Missing a window
        // never invalidates the existing record or a completed improvement.
        if !(2..=u32::BITS as usize).contains(&(end - start)) {
            continue;
        }
        let mut window = Window {
            tower,
            steps: &steps,
            start: *start,
            end,
            deadline,
            visits: WINDOW_NODES,
            prioritize_stars,
            winner: &mut winner,
        };
        window.visit(root, 0, &mut original[..*start].to_vec(), false);
    }
    (winner.score > score).then_some(winner)
}

// The worker emits menu slots, while the saved route reopens by instance ID.
// Require both projections to reproduce the same full trace before promotion.
fn confirmed(tower: &Tower, candidate: &Outcome) -> Option<()> {
    let mut commands: Vec<_> = candidate.moves.iter().map(Command::from).collect();
    let by_slot = trace(tower, &commands).ok()?;
    let last = &by_slot["frames"][commands.len()];
    if last["ended"] != true
        || last["score"] != candidate.score
        || by_slot["stars"] != candidate.stars
    {
        return None;
    }
    for (i, m) in commands.iter_mut().enumerate() {
        let menus = by_slot["menus"][i].as_array()?;
        if menus.len() != m.selects.len() {
            return None;
        }
        for (menu, slots) in menus.iter().zip(&m.selects) {
            if menu["slots"] != json!(slots) {
                return None;
            }
            m.targets.push(serde_json::from_value(menu["targets"].clone()).ok()?);
        }
        m.selects.clear();
    }
    (trace(tower, &commands).ok()? == by_slot).then_some(())
}

pub(crate) fn improve(
    tower: &Tower,
    original: &[Move],
    score: i32,
    prioritize_stars: bool,
    deadline: Instant,
) -> Option<Outcome> {
    let mut best: Option<Outcome> = None;
    while Instant::now() < deadline {
        let (moves, points) = best
            .as_ref()
            .map_or((original, score), |line| (&line.moves, line.score));
        let Some(next) = pass(tower, moves, points, prioritize_stars, deadline) else {
            break;
        };
        if confirmed(tower, &next).is_none() {
            break;
        }
        best = Some(next);
    }
    best
}

#[cfg(test)]
pub(crate) mod tests;
