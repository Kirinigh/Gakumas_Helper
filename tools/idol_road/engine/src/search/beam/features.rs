//! Read the actual compiled cards, live enchantments and remaining durations.
//! Estimates here only allocate beam slots. The simulator owns all scoring.
use super::Mechanic;
use engine_core::sim::{EffectOp, FastEngine};

#[derive(Clone, Copy, Default)]
struct Form {
    growth: f32,
    window: i32,
    payout: f32,
    duration: i32,
    excellent: i32,
    draw: bool,
    another: bool,
    creates: bool,
    block_gains: i32,
    recover: f32,
}

impl Form {
    fn read(state: &FastEngine, card: u16) -> Self {
        use EffectOp::*;
        let mut form = Self::default();
        state.tower_card_effects(card, |op, value, turns, nested, periodic| match op {
            ExamReviewValueMultiple if periodic && value > 0 => {
                form.growth = (value as f32 / 1000.).ln_1p();
                form.window = turns;
            }
            ExamReviewMultiple if !nested && value > 0 => {
                form.payout = value as f32 / 1000.;
                form.duration = turns;
            }
            ExamParameterBuffMultiplePerTurn if !nested => form.excellent = turns.max(1),
            ExamReviewDependReviewConsumptionSum if !nested => form.recover = value as f32 / 1000.,
            ExamBlock | ExamBlockAddMultipleAggressive | ExamBlockPerUseCardCount
            | ExamBlockDependBlockConsumptionSum | ExamBlockDependExamReview if !nested => {
                form.block_gains += 1;
            }
            ExamCardCreateId => form.creates = true,
            ExamCardDraw | ExamHandGraveCountCardDraw | ExamCardCreateSearch
            | ExamCardMove | ExamCardDuplicate if !nested => form.draw = true,
            ExamPlayableValueAdd if !nested => form.another = true,
            _ => {}
        });
        form
    }
}

#[derive(Default)]
struct Inventory {
    persistent: f32,
    active: f32,
    stored: f32,
    copies: f32,
    payout: f32,
    recurring: f32,
    in_hand: f32,
    capacity: f32,
    retired: f32,
    utility: f32,
    extra_actions: f32,
    creates: f32,
    group: u64,
    interval: i32,
}

fn card_count(s: &FastEngine) -> usize {
    (0..5).map(|zone| s.pool_len(zone)).sum()
}

pub(in crate::search) fn compounds(s: &FastEngine) -> bool {
    s.plan_code() == 2 && [0, 1, 2, 4].into_iter().any(|zone| {
        (0..s.pool_len(zone)).any(|i| Form::read(s, s.pool_card_at(zone, i)).growth > 0.)
    })
}

pub(super) struct Features {
    forms: Vec<Option<Form>>,
    opening_size: usize,
    opening_turns: i32,
    mean_rate: f32,
}

impl Features {
    pub(super) fn new(root: &FastEngine) -> Self {
        let turns = root.limit_turn().max(1);
        let total: f32 = (1..=turns).map(|t| root.nn_permil_for_turn(t) as f32 / 1000.).sum();
        Self {
            forms: Vec::new(),
            opening_size: card_count(root),
            opening_turns: turns,
            mean_rate: total / turns as f32,
        }
    }

    fn form(&mut self, s: &FastEngine, card: u16) -> Form {
        // Form indexes are local to this master and include the upgrade.
        // Cache only base roles, never legal actions, costs or menu targets.
        let i = s.tower_form(card) as usize;
        if i >= self.forms.len() {
            self.forms.resize(i + 1, None);
        }
        *self.forms[i].get_or_insert_with(|| Form::read(s, card))
    }

    fn inventory(&mut self, s: &FastEngine, left: i32) -> Inventory {
        use EffectOp::*;
        let mut p = Inventory::default();
        let future = left - 1;
        s.tower_active_effects(|op, value, turns, charges, progress, periodic| {
            let n = if charges < 0 { turns } else { charges.min(turns) };
            let count = n.clamp(0, future) as f32;
            if turns >= left && charges < 0
                && matches!(op, ExamReview | ExamReviewCountAdd | ExamLessonDependExamReview)
            {
                p.persistent += 1.;
            }
            match op {
                ExamReviewValueMultiple if periodic && value > 0 => {
                    p.active += (value as f32 / 1000.).ln_1p() * count;
                }
                ExamReview if value > 0 => p.recurring += value as f32 * count,
                ExamReviewCountAdd => {
                    p.recurring += count;
                    // Use actual qualifying play progress for diversity. It is
                    // not an additional payout before the trigger really fires.
                    p.interval += progress;
                }
                ExamLessonDependExamReview => p.recurring += count * value as f32 / 1000.,
                ExamCardDuplicate => p.copies += n.min(left) as f32,
                _ => {}
            }
        });
        let mut copy_value = 0.0_f32;
        for pool in 0..5 {
            for i in 0..s.pool_len(pool) {
                let card = s.pool_card_at(pool, i);
                let f = self.form(s, card);
                let window = if f.window < 0 { future } else { f.window };
                let capacity = (window as f32 * f.growth).min(1.);
                p.capacity += capacity;
                if pool == 3 {
                    // Removed cards are no longer available to play or copy.
                    p.retired += capacity;
                    continue;
                }
                // A multiset bucket for diversity only. Never merge game states by it.
                let tag = (s.tower_form(card) as u64 + 1).wrapping_mul(0x9e3779b97f4a7c15);
                p.group = p.group.wrapping_add(tag ^ (tag >> 27));
                p.extra_actions += u8::from(f.another) as f32;
                p.creates += u8::from(f.creates) as f32;
                if pool == 0 {
                    p.utility += (u8::from(f.draw) + u8::from(f.another)) as f32;
                    p.in_hand += u8::from(f.growth > 0.) as f32;
                }
                let availability = match pool {
                    0 => 1.,
                    1 => 0.95,
                    _ => 0.65,
                };
                p.stored += availability * f.growth * window.min(future) as f32;
                copy_value = copy_value.max(f.growth * window.min(future) as f32);
                if f.payout > 0. {
                    let duration = if f.duration < 0 { left } else { f.duration.min(left) };
                    p.payout += f.payout * (0.5 + 0.5 * duration as f32 / left as f32);
                }
            }
        }
        // Copy charges provide an option, not a guaranteed new card.
        p.copies *= copy_value.min(1.) * 0.5;
        p
    }

    pub(super) fn investment(&mut self, s: &FastEngine, noise: f32) -> Priority {
        let left = (s.limit_turn() + 1 - s.turn()).max(1);
        let p = self.inventory(s, left);
        let turns = left as f32;
        let remain = turns / s.limit_turn().max(1) as f32;
        let mut amp: f32 = 1.;
        let mut hits = 1.;
        s.tower_review(|count, value, duration| {
            let coverage = (duration as f32 / turns).min(1.);
            // Later ticks can pay on a larger base. A short-lived multiplier
            // cannot cover the same future payouts as a permanent one.
            if count {
                hits += value as f32 * coverage;
            } else {
                amp += value as f32 / 1000. * coverage * coverage;
            }
        });
        let pool = (p.payout + amp).max(0.1);
        let stock = p.stored + p.active;
        let strength = s.review() as f32 + p.recurring + 5. * turns;
        let growth = (stock + 0.75 * p.copies).min(12.).exp();
        let timing = if left == 1 { 1. } else { 0.15 / turns };
        let review = strength * growth * pool.powf(1.45) * (1. + (hits - 1.) * timing);
        let energy = s.aggressive() as f32 * turns + s.block() as f32;
        let rate = (s.parameter_multiplier() / 1000.).max(0.1);
        let score = s.score_of() as f32;
        let future = self.mean_rate * turns * rate.powf(0.7) * (review + 0.05 * energy).max(1.) * 3.;
        let hand = (0.025 * p.utility + 0.05 * p.in_hand + 0.02 * s.remaining_plays() as f32) * remain;
        let prep = (0.2 * p.persistent + 0.25 * (s.limit_turn() - self.opening_turns) as f32) * remain;
        let stamina = s.stamina() as f32 / s.max_stamina().max(1) as f32;
        let cost = (card_count(s) as f32 - self.opening_size as f32) * 0.1;
        let options = remain * (p.copies + 0.18 * p.persistent - cost + 0.12 * p.creates
            + 0.05 * s.hand_len() as f32 + 0.5 * p.capacity + 0.3 * p.retired);
        // Balance converted score, future growth and access to further plays.
        let base = (score + future + 1.).ln() + hand + noise + prep
            + (0.025 * s.lost_len() as f32 + 0.05 * stamina) * remain + 1.5 * options;
        let reserve = stock + p.copies + pool.ln() + hand + noise + prep + options
            + remain * (0.1 * p.creates + 0.03 * p.extra_actions);
        let converted = (score + future * 0.1 + 1.).ln() + noise + prep + options
            + 0.5 * ((1. + s.review() as f32).ln() - p.active);
        Priority { rank: [base, reserve, converted], group: p.group, hand: s.hand_len(), interval: p.interval }
    }
}

#[derive(Clone, Copy)]
pub(super) struct Priority {
    pub rank: [f32; 3],
    pub group: u64,
    pub hand: usize,
    pub interval: i32,
}

// With excellent condition the engine adds a term for *every* turn of
// good condition still stacked. Only cap the coverage, never the stack.
fn condition(good: i32, excellent: i32, reserve: i32, rate: i32, per: i32, left: i32) -> f32 {
    if good <= 0 {
        return 1.;
    }
    let span = good.min(left);
    let live = excellent.clamp(0, span);
    let stored = reserve.min(span - live);
    let layers = |n: i32| (good as f32 - (n - 1) as f32 * 0.5) * n as f32;
    let units = layers(live) + 0.7 * (layers(live + stored) - layers(live));
    1. + ((rate - 1000) as f32 * span as f32 + per as f32 * units) / (1000. * left as f32)
}

// A narrow estimate for the remaining setup seats. A conditional effect,
// unearned charge or unavailable card cannot supply immediate hits.
#[derive(Default)]
struct Effects {
    hits: f32,
    focus_hits: f32,
    good_damage: f32,
    review_damage: f32,
    block_damage: f32,
    drive_damage: f32,
    cumulative_power: f32,
}

impl Effects {
    fn card(&mut self, s: &FastEngine, card: u16) {
        use EffectOp::*;
        s.tower_attacks(card, |op, value, second, hits| {
            let count = hits as f32;
            let rate = count * value as f32 / 1000.;
            self.hits += count;
            self.focus_hits += count;
            match op {
                ExamMultipleLessonBuffLesson => self.focus_hits += count * second as f32 / 1000.,
                ExamLessonDependParameterBuff => self.good_damage += rate,
                ExamLessonDependExamReview => self.review_damage += rate,
                ExamLessonDependBlock | ExamLessonDependExamCardPlayAggressive => {
                    let conversion = if op == ExamLessonDependBlock {
                        &mut self.block_damage
                    } else {
                        &mut self.drive_damage
                    };
                    // A spending conversion gets one use of this stock.
                    // Alternative, mutually exclusive spenders do not stack.
                    if second > 0 {
                        *conversion = conversion.max(rate);
                    } else {
                        *conversion += rate;
                    }
                }
                ExamLessonFullPowerPoint => self.cumulative_power += count * second as f32 / 1000.,
                _ => {}
            }
        });
    }
}

impl Features {
    pub(super) fn setup(&mut self, s: &mut FastEngine, mechanic: Mechanic) -> f32 {
        let left = (s.limit_turn() + 1 - s.turn()).max(1);
        let future = left - 1;
        let mut legal = Effects::default();
        let mut later = Effects::default();
        let mut plays = s.remaining_plays();
        let mut draws = 0;
        let mut excellent = 0;
        let mut recovery = 0.0_f32;
        let mut gains = 0;
        let mut hits = Vec::new();
        for pool in [0, 1, 2, 4] {
            if pool != 0 && future == 0 {
                continue;
            }
            for i in 0..s.pool_len(pool) {
                let card = s.pool_card_at(pool, i);
                let ready = pool == 0 && s.can_play_card(i);
                if !ready && future == 0 {
                    continue;
                }
                let f = self.form(s, card);
                if ready {
                    let before = legal.focus_hits;
                    legal.card(s, card);
                    if legal.focus_hits > before {
                        hits.push(legal.focus_hits - before);
                    }
                    plays += i32::from(f.another);
                    draws += i32::from(f.draw);
                } else if matches!(mechanic, Mechanic::Energy | Mechanic::FullPower | Mechanic::Review) {
                    later.card(s, card);
                }
                gains += f.block_gains;
                if future > 0 || s.remaining_plays() > 1 || f.another {
                    excellent += f.excellent;
                }
                recovery = recovery.max(f.recover);
            }
        }
        let rate = s.parameter_multiplier().max(0.) / 1000.;
        hits.sort_unstable_by(|a, b| b.total_cmp(a));
        let reachable: f32 = hits.into_iter().take(plays as usize).sum();
        let resource = match mechanic {
            Mechanic::Condition => {
                let good = s.param_buff_turns();
                let (live, normal, per) = s.tower_condition();
                // A layer earned from a floor threshold is already in live.
                // A held excellent card is still only a future possibility.
                let carry = condition(good, live, excellent, normal, per, left);
                // Excellent already in force benefits every remaining hit
                // this turn, even when no future turn is available.
                (carry + rate * reachable) * (1. + s.tower_focus())
                    + rate * legal.good_damage * good as f32
            }
            Mechanic::Focus => {
                // A multi-hit lesson uses focus on every hit. Extra plays
                // increase capacity, a delayed enchant is not an attack.
                rate * s.tower_focus() * (1. + reachable)
            }
            Mechanic::Review => {
                let review = s.review() as f32 + recovery * s.tower_review_spent() as f32;
                let cash = legal.review_damage + later.review_damage.min(future as f32);
                rate * review * (1. + cash)
            }
            Mechanic::Energy => {
                let drive = s.aggressive() as f32;
                let stock = s.block() as f32;
                let earned = drive * gains.min(future + (plays - 1).max(0)) as f32;
                rate * (stock * legal.block_damage + drive * legal.drive_damage)
                    + (stock + earned) * later.block_damage + drive * later.drive_damage
            }
            Mechanic::Stance => {
                // The simulator has already applied the stance multiplier
                // and granted any extra plays on release from preservation.
                rate * (1. + legal.hits * (1. + s.tower_zeal() as f32))
            }
            Mechanic::FullPower => {
                // Current points fund entry on a later boundary. The payoff
                // cards use total earned points, even after a spend.
                let stock = s.tower_power_threshold()
                    .map_or(0, |gate| s.full_power_point().min(gate));
                let total = s.full_power_point_sum() as f32;
                stock as f32 + rate * (legal.hits + total * legal.cumulative_power)
                    + total * later.cumulative_power
            }
            Mechanic::Unknown => return 0.,
        };
        resource.max(0.).ln_1p() + ((plays + draws) as f32).ln_1p()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn excellent_uses_all_stacked_good_turns_even_on_the_last_play() {
        let factor = |good, excellent, reserve, left| {
            condition(good, excellent, reserve, 1500, 100, left)
        };
        assert_eq!(factor(0, 3, 0, 1), 1.);
        assert_eq!(factor(20, 0, 0, 1), 1.5);
        assert_eq!(factor(5, 1, 0, 1), 2.);
        assert_eq!(factor(20, 1, 0, 1), 3.5);
        assert_eq!(factor(11, 3, 0, 3), 2.5);
        assert!(factor(11, 3, 0, 3) > factor(11, 1, 0, 3));
        assert!(factor(11, 0, 3, 3) > factor(5, 0, 3, 3));
        assert!(factor(11, 0, 3, 3) < factor(11, 3, 0, 3));
        assert_eq!(condition(10, 1, 0, 1200, 50, 1), 1.7);
    }
}
