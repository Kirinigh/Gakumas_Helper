//! Replay selected lines with observers. Search batches stay on FastEngine.
use crate::tower::Tower;
use crate::{Move, Result};
use engine_core::sim::{
    AuditFrame, ExplicitQueueSelect, FastErr, SelectCand, SelectDriver, SelectMeta, SelectOutcome,
    SimCore, SimObserver,
};
use serde::Deserialize;
use serde_json::{json, Value};
use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;
use std::sync::Arc;

pub(crate) mod reorder;

#[derive(Deserialize)]
pub struct Command {
    pub action: i32,
    #[serde(default)]
    pub selects: Vec<Vec<usize>>,
    #[serde(default)]
    pub targets: Vec<Vec<String>>,
}

impl From<&Move> for Command {
    fn from(value: &Move) -> Self {
        Self {
            action: value.action,
            selects: value.selects.clone(),
            targets: Vec::new(),
        }
    }
}

#[derive(Default, Clone)]
struct Instances {
    births: Vec<reorder::Birth>,
    effects: Vec<String>,
    cards: HashMap<u16, Arc<str>>,
    identities: HashMap<u16, String>,
}

impl Instances {
    fn id(&self, handle: u16) -> String {
        match self.cards.get(&handle) {
            Some(id) => id.to_string(),
            // Cards are allocated monotonically. The opening deck already has
            // stable IDs. Preserve the numbering of generated cards in archives.
            None => format!(
                "gen-{:06}",
                (handle as usize + 1).saturating_sub(self.cards.len())
            ),
        }
    }
}

#[derive(Default, Clone)]
struct Monitor(Rc<RefCell<Instances>>);

impl SimObserver for Monitor {
    const ENABLED: bool = true;
    type PlayGuard = ();
    type EffectPre = ();

    fn wire_enabled(&self) -> bool {
        true
    }

    fn set_opening_card_meta(
        &mut self,
        handle: u16,
        guid: Option<Arc<str>>,
        _: i32,
        _: Vec<Arc<str>>,
    ) {
        if let Some(name) = guid {
            self.0.borrow_mut().cards.insert(handle, name);
        }
    }

    fn on_generated_card(&mut self, card: u16, form: u16, by_id: bool) {
        let mut state = self.0.borrow_mut();
        let effect = state.effects.last().cloned();
        state
            .births
            .push(reorder::Birth::Generated(card, form, by_id, effect));
    }

    fn on_card_dup(&mut self, source: u16, dest: u16) {
        let mut state = self.0.borrow_mut();
        let effect = state.effects.last().cloned();
        let growth = state.identities.get(&source).cloned();
        state
            .births
            .push(reorder::Birth::Copy(source, dest, growth.clone(), effect));
        if let Some(identity) = growth {
            state.identities.insert(dest, identity);
        }
    }

    fn on_grow_applied(&mut self, handle: u16, grow: u16, _: bool) {
        let mut state = self.0.borrow_mut();
        let identity = state.identities.entry(handle).or_default();
        identity.push_str(&format!("/{grow}"));
    }

    fn on_effect_id(&mut self, id: &str) {
        self.0.borrow_mut().effects.push(id.to_owned());
    }

    fn on_effect_pre<F: FnOnce() -> AuditFrame>(&mut self, _: i32, _: F) {}

    fn on_effect_post(&mut self, _: (), _: bool, _: bool, _: bool) {
        self.0.borrow_mut().effects.pop();
    }
}

#[derive(Clone, Default)]
struct Choices {
    instances: Rc<RefCell<Instances>>,
    requested: Vec<Vec<String>>,
    explicit: ExplicitQueueSelect,
    zones: HashMap<u16, &'static str>,
    menus: Vec<Value>,
    // Only the local reorder pass needs the in-memory target evidence.
    bindings: Option<Vec<reorder::Prompt>>,
}

impl SelectDriver for Choices {
    const HAS_HOOK: bool = true;
    type SavedTargets = ();

    fn has_active_hook(&self) -> bool {
        self.explicit.has_active_hook()
    }

    fn select_indexes(
        &mut self,
        candidates: &[SelectCand],
        minimum: i32,
        maximum: i32,
        meta: SelectMeta,
        forms: &[Arc<str>],
    ) -> std::result::Result<SelectOutcome, FastErr> {
        let state = self.instances.borrow();
        let effect = state.effects.last().ok_or(FastErr::InvalidSelect)?;
        let mut ids = Vec::new();
        let mut cards = Vec::new();
        for (slot, card) in candidates.iter().enumerate() {
            let guid = if card.handle == u16::MAX {
                format!("candidate-{slot}")
            } else {
                state.id(card.handle)
            };
            let name = forms
                .get(card.form_idx as usize)
                .ok_or(FastErr::InvalidSelect)?;
            cards.push(json!([
                guid,
                name.as_ref(),
                card.up,
                self.zones.get(&card.handle)
            ]));
            ids.push(guid);
        }
        if !self.requested.is_empty() {
            let wanted = self
                .requested
                .get(self.menus.len())
                .ok_or(FastErr::InvalidSelect)?;
            let mut slots = Vec::new();
            for id in wanted {
                let index = ids
                    .iter()
                    .position(|item| item == id)
                    .ok_or(FastErr::InvalidSelect)?;
                slots.push(index);
            }
            self.explicit
                .choices
                .as_mut()
                .ok_or(FastErr::InvalidSelect)?
                .push(slots);
        }
        let pick = self
            .explicit
            .select_indexes(candidates, minimum, maximum, meta, forms)?;
        if let SelectOutcome::Picked(slots) = &pick {
            if let Some(bindings) = &mut self.bindings {
                bindings.push(reorder::Prompt::capture(
                    &state,
                    &self.zones,
                    (minimum, maximum),
                    candidates,
                    slots,
                )?);
            }
            let targets: Vec<_> = slots.iter().map(|&index| &ids[index]).collect();
            self.menus.push(json!({
                "effect": effect, "minimum": minimum, "maximum": maximum,
                "cards": cards, "targets": targets, "slots": slots
            }));
        }
        Ok(pick)
    }

    fn verify_choices(&mut self) -> std::result::Result<(), FastErr> {
        if !self.requested.is_empty() && self.requested.len() != self.menus.len() {
            return Err(FastErr::InvalidSelect);
        }
        self.explicit.verify_choices()
    }
}

type Board = SimCore<Monitor, Choices>;

fn frame(tower: &Tower, state: &Board) -> Value {
    let mut hand = Vec::new();
    let instances = state.observer().0.borrow();
    for slot in 0..state.hand_len() {
        let card = state.hand_card_handle(slot);
        hand.push(json!([
            instances.id(card),
            state.card_id_of(card),
            state.card_up_of(card),
            state.card_cust_of(card),
            instances.identities.get(&card),
            state.tower_panic_cost(slot)
        ]));
    }
    json!({
        "turn": state.turn(), "remaining": state.limit_turn() - state.turn() + 1,
        "attribute": tower.attribute(state.turn()), "hand": hand,
        "score": state.score_of(), "stamina": state.stamina(), "block": state.block(),
        "review": state.review(), "aggressive": state.aggressive(), "plays": state.remaining_plays(),
        "ended": state.is_finished()
    })
}

fn opening(tower: &Tower) -> Result<Board> {
    let state: Board = tower.start()?;
    let instances = state.observer().0.clone();
    let opening_cards = instances.borrow().cards.clone();
    for (handle, guid) in opening_cards {
        if let Some(identity) = tower.identity(&guid) {
            instances.borrow_mut().identities.insert(handle, identity);
        }
    }
    Ok(state)
}

fn legal(state: &mut Board, action: i32) -> bool {
    let mut found = false;
    state.legal_actions(|a| found |= a == action, None);
    !state.is_finished() && found
}

fn card_zones(state: &Board) -> HashMap<u16, &'static str> {
    let mut zones = HashMap::new();
    for (pool, zone) in ["hand", "deck", "grave", "lost", "hold"]
        .into_iter()
        .enumerate()
    {
        for index in 0..state.pool_len(pool) {
            zones.insert(state.pool_card_at(pool, index), zone);
        }
    }
    zones
}

/// Reopen by recorded instance IDs. Reject a different menu, state or finish.
pub(crate) fn same_targets(tower: &Tower, commands: &mut [Command], by_slot: &Value) -> Option<()> {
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
    (trace(tower, commands).ok()? == *by_slot).then_some(())
}

pub fn trace(tower: &Tower, commands: &[Command]) -> Result<Value> {
    if commands.len() > 256 {
        return Err("路线超出 256 步".into());
    }
    let mut state = opening(tower)?;
    let instances = state.observer().0.clone();
    let mut frames = vec![frame(tower, &state)];
    let mut menus = Vec::new();
    for (step, command) in commands.iter().enumerate() {
        if !legal(&mut state, command.action) {
            return Err(format!("第 {} 步动作不可用", step + 1).into());
        }
        let zones = card_zones(&state);
        *state.selector_mut() = Choices {
            instances: instances.clone(),
            requested: command.targets.clone(),
            explicit: ExplicitQueueSelect::new(command.selects.clone()),
            zones,
            menus: Vec::new(),
            bindings: None,
        };
        state.step(command.action).map_err(|error| {
            format!(
                "第 {} 步复演失败 {error:?} {:?}",
                step + 1,
                state.unmodeled()
            )
        })?;
        if state.unmodeled_len() != 0 {
            return Err(format!("第 {} 步含未支持的效果", step + 1).into());
        }
        menus.push(std::mem::take(&mut state.selector_mut().menus));
        frames.push(frame(tower, &state));
    }
    Ok(json!({"frames": frames, "menus": menus, "stars": tower.stars(&state)}))
}
