//! Spread the existing refinement wave across different scoring opportunities.
//! These profiles only allocate work. They are never state or card identities.
use super::{prefix, Branch, FastEngine, Instant, Line};
use engine_core::sim::EffectOp;
use std::collections::HashSet;

#[derive(Eq, Hash, Ord, PartialEq, PartialOrd)]
enum Effect {
    ExtraPayout(i32, i32),
    Multiplier(i32, i32),
    Growth(i32, i32),
    Trigger(i32, i32, i32),
    Copy(i32, i32),
}

#[derive(Default, Eq, Hash, PartialEq)]
struct Profile {
    effects: Vec<Effect>,
    reserve: Vec<(u16, i32)>,
}

fn profile(s: &FastEngine) -> Profile {
    use EffectOp::*;
    let mut key = Profile::default();
    let left = (s.limit_turn() + 1 - s.turn()).max(1);
    s.tower_review(|count, value, duration| {
        let span = duration.min(left);
        key.effects.push(if count {
            Effect::ExtraPayout(value, span)
        } else {
            Effect::Multiplier(value, span)
        });
    });
    s.tower_active_effects(|op, value, turns, charges, progress, periodic| {
        let n = if charges < 0 { turns } else { turns.min(charges) };
        match op {
            ExamReviewValueMultiple if periodic && left > 1 => {
                key.effects.push(Effect::Growth(value, n.min(left - 1)));
            }
            ExamReviewCountAdd => key.effects.push(Effect::Trigger(value, n.min(left), progress)),
            ExamCardDuplicate => key.effects.push(Effect::Copy(n.min(left), progress)),
            _ => {}
        }
    });
    // A spent one-shot is no longer an option. Ignore incidental hand order
    // here, but keep actual forms, customizations and multiplicity.
    for pool in [0, 1, 2, 4] {
        for i in 0..s.pool_len(pool) {
            let card = s.pool_card_at(pool, i);
            let mut useful = false;
            s.tower_card_effects(card, |op, _, _, _, _| {
                useful |= matches!(op, ExamReviewValueMultiple | ExamReviewMultiple
                    | ExamReviewCountAdd | ExamCardDuplicate | ExamCardCreateSearch
                    | ExamCardDraw | ExamHandGraveCountCardDraw | ExamCardMove);
            });
            if useful {
                key.reserve.push((s.tower_form(card), s.card_cust_of(card)));
            }
        }
    }
    key.effects.sort_unstable();
    key.reserve.sort_unstable();
    key
}

/// Take the strongest recorded continuation of each kind at the same
/// boundary as the expanded jobs. Recreate all choices using the real seed.
pub(super) fn anchors(
    root: &FastEngine, archive: &[Line], turn: i32, workers: usize, deadline: Instant,
) -> Vec<Branch> {
    let mut seen = HashSet::new();
    archive.iter()
        .take_while(|_| Instant::now() < deadline)
        .filter_map(|line| prefix(root, &line.moves, turn + 1))
        .filter(|b| b.state.turn() == turn + 1 && !b.state.is_finished() && seen.insert(profile(&b.state)))
        .take(workers)
        .collect()
}

pub(super) fn diversify(
    promoted: &mut [Branch], anchors: &[Branch], jobs: &[Branch], ranked: &[usize], deadline: Instant,
) {
    // Keep the seven leading slots and the reserved menu slot intact. Never
    // move a unique incumbent to a different slot (and hence a different seed).
    let first = (promoted.len() - promoted.len() / 4).max(8);
    if first >= promoted.len() {
        return;
    }
    let mut seen = HashSet::new();
    let mut spare = Vec::new();
    for (i, branch) in promoted.iter().enumerate() {
        if !seen.insert(profile(&branch.state)) && i >= first {
            spare.push(i);
        }
    }
    let mut old = anchors.iter();
    let mut new = ranked.iter().map(|&i| &jobs[i]).filter(|b| !b.state.is_finished());
    for (i, slot) in spare.into_iter().enumerate() {
        let mut different = |b: &&Branch| Instant::now() < deadline && seen.insert(profile(&b.state));
        let replacement = if i % 2 == 0 {
            old.find(&mut different).or_else(|| new.find(&mut different))
        } else {
            new.find(&mut different).or_else(|| old.find(&mut different))
        };
        let Some(branch) = replacement else { break };
        promoted[slot] = branch.clone();
    }
}
