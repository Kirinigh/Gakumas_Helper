//! Ordinary tower strategy. Only the observed board crosses the process boundary.
//! A sampled continuation is discarded after voting for its first legal action.
use crate::branches::prefix;
use crate::tower::{base_turns, exam_settings, Objective};
use crate::{Move, Result};
use engine_core::search::open::OpenBoardSnapshot;
use engine_core::sim::{gnrpa_solve_fast_engine, FastEngine};
use engine_core::{Engine, Master};
use engine_corpus::capture::compile_gimmick_group;
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::{BTreeMap, HashSet};
use std::sync::Arc;
use std::time::{Duration, Instant};

const ATTRS: [&str; 3] = ["vocal", "dance", "visual"];

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Stage {
    gimmick: String,
    order: [usize; 3],
    counts: [usize; 3],
    objective: Objective,
}

#[derive(Deserialize)]
struct Position {
    #[serde(flatten)]
    board: OpenBoardSnapshot,
    #[serde(rename = "playedGuids")]
    played: Vec<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    command: String,
    snapshot: Position,
    stage: Stage,
    legal: Vec<i32>,
    budget_ms: u64,
    worlds: u32,
}

impl Stage {
    // Remove every observed occurrence first, including turns after a gap on resume.
    // Only the last three turns (and extensions) have a prescribed order.
    fn sample_targets(&self, seen: &[String], limit: usize, rng: &mut u32) -> Result<Vec<String>> {
        let base = base_turns(self.order, self.counts)?;
        if !(base..=64).contains(&limit) || seen.len() > limit {
            return Err("塔日程与已观察回合不符".into());
        }
        let mut pool = Vec::new();
        for (kind, count) in self.order.iter().zip(self.counts) {
            pool.extend(std::iter::repeat_n(ATTRS[kind - 1], count));
        }
        let mut targets = seen.to_vec();
        targets.resize(limit, String::new());
        let (early, last) = targets.split_at_mut(base - 3);
        for target in early.iter().filter(|t| !t.is_empty()) {
            let index = pool.iter().position(|&t| t == target)
                .ok_or("塔已知属性超出楼层分配")?;
            pool.remove(index);
        }
        for target in early.iter_mut().filter(|t| t.is_empty()) {
            let i = Engine::next_rand_u32(rng, pool.len() as u32);
            *target = pool.remove(i as usize).to_owned();
        }
        for (i, target) in last.iter_mut().enumerate() {
            let attr = ATTRS[self.order[2usize.saturating_sub(i)] - 1];
            if !target.is_empty() && target != attr {
                return Err("塔已知属性不符合固定末段".into());
            }
            *target = attr.to_owned();
        }
        Ok(targets)
    }
}

impl Request {
    fn check(&self, master: &Master) -> Result<()> {
        if self.command != "public" || !(1..=32).contains(&self.worlds)
            || !(20 * self.worlds as u64..=5000).contains(&self.budget_ms)
        {
            return Err("塔搜索预算无效".into());
        }
        let s = &self.snapshot.board;
        let stage = &self.stage;
        let settings = exam_settings(master)?;
        stage.objective.validate()?;
        let count = master.table("ProduceExamGimmickEffectGroup").iter()
            .filter(|r| r["id"].as_str() == Some(stage.gimmick.as_str())).count();
        if !stage.gimmick.starts_with("p_exam_gimmick-tower_") || count == 0
            || compile_gimmick_group(master, &stage.gimmick).len() != count
            || s.gimmick_ids != [stage.gimmick.as_str()] || s.setting_id != "p_exam_setting-1"
            || s.produce_id != "tower" || s.idol_card_id.is_empty()
            || !matches!(s.plan_type.as_str(),
                "ProducePlanType_Plan1" | "ProducePlanType_Plan2" | "ProducePlanType_Plan3")
            || s.current_turn < 1 || s.current_turn > s.limit_turn || s.limit_border != 0
            || s.current_turn as usize != s.turn_targets.len()
            || s.turn_targets.last().is_none_or(String::is_empty)
            || s.vocal_bonus_permil <= 0 || s.dance_bonus_permil <= 0 || s.visual_bonus_permil <= 0
            || s.max_stamina <= 0 || !(0..=s.max_stamina).contains(&s.stamina)
            || !s.status_effects_captured || s.turn_card_play_count < 0 || s.playable_value_add_count < 0
        {
            return Err("楼层、回合或公开考试状态不完整".into());
        }
        let mut ids = HashSet::new();
        for card in s.hand.iter().chain(&s.deck).chain(&s.grave).chain(&s.lost).chain(&s.hold) {
            let guid = card.guid.as_deref().ok_or("缺少卡牌实例")?;
            if guid.is_empty() || !ids.insert(guid) || card.upgrade_count < 0
                || master.card(&card.id, card.upgrade_count).is_null()
            {
                return Err("塔牌区实例重复或卡牌未绑定".into());
            }
        }
        if ids.is_empty() || self.snapshot.played.iter().any(|id| !ids.contains(id.as_str()))
            || s.hand.len() > settings["handLimit"].as_i64().unwrap_or(0) as usize
            || s.items.iter().any(|x| master.row("ProduceItem", &x.id).is_null() || x.fire_count < 0)
            || s.drinks.iter().any(|x| master.row("ProduceDrink", &x.id).is_null())
        {
            return Err("塔牌组或道具未绑定".into());
        }
        let allowed: HashSet<_> = self.legal.iter().copied().collect();
        if allowed.is_empty() || allowed.len() != self.legal.len()
            || allowed.iter().any(|&a| a < -1 - s.drinks.len() as i32 || a >= s.hand.len() as i32)
            || s.hand.iter().enumerate().any(|(i, c)| {
                c.playable != Some(allowed.contains(&(i as i32)))
                    || (s.is_turn_card_play_end && c.playable == Some(true))
            })
            || s.drinks.iter().enumerate().any(|(i, d)| d.can_use != allowed.contains(&(-2 - i as i32)))
        {
            return Err("塔可选动作与可见槽位不一致".into());
        }
        Ok(())
    }

    fn sample(&self, rng: &mut u32) -> Result<OpenBoardSnapshot> {
        let mut world = self.snapshot.board.clone();
        world.turn_targets = self.stage.sample_targets(
            &world.turn_targets, world.limit_turn as usize, rng,
        )?;
        // Canonicalize again at the native boundary. Never sample the observed hand or grave.
        world.deck.sort_by(|a, b| a.guid.cmp(&b.guid));
        for n in (2..=world.deck.len()).rev() {
            let i = Engine::next_rand_u32(rng, n as u32);
            world.deck.swap(n - 1, i as usize);
        }
        // All unseen randomness, including Panic costs, belongs to this world only.
        Engine::next_rand_u32(rng, 1);
        world.random_state = *rng;
        Ok(world)
    }
}

fn live_action(action: i32, slots: &[usize]) -> Result<i32> {
    if action >= -1 {
        return Ok(action);
    }
    let slot = slots.get((-2 - action) as usize).ok_or("塔饮料没有对应的实机槽位")?;
    Ok(-2 - *slot as i32)
}

fn root(
    master: &Arc<Master>,
    world: &OpenBoardSnapshot,
    played: &[String],
) -> Result<(FastEngine, Vec<usize>)> {
    let (board, slots) = world.build_engine(master)?;
    let mut game = FastEngine::try_from_engine_diag(&board)?;
    game.restore_tower_plays(&board, played)?;
    if game.is_finished() || game.is_unsupported() || game.unmodeled_len() != 0
        || game.turn() != world.current_turn || game.limit_turn() != world.limit_turn
        || game.score_of() != world.score || game.stamina() != world.stamina
        || game.max_stamina() != world.max_stamina || game.block() != world.block
        || game.remaining_plays() != world.live_remaining_plays()
        || game.hand_len() != world.hand.len() || game.deck_len() != world.deck.len()
        || game.grave_len() != world.grave.len() || game.lost_len() != world.lost.len()
        || game.hold_len() != world.hold.len() || game.drinks_len() != slots.len()
        || world.hand.iter().enumerate().any(|(i, card)| {
            game.hand_card_id(i) != card.id || game.hand_card_up(i) != card.upgrade_count
        })
    {
        return Err("塔引擎恢复的回合、数值或牌区与当前局面不符".into());
    }
    Ok((game, slots))
}

type Votes = BTreeMap<i32, (u32, u32, i64)>;

fn winner(votes: Votes) -> Result<i32> {
    // Prefer agreement between worlds, then the tower conditions and score.
    let best = votes.values().max().ok_or("塔公开搜索没有可用动作")?;
    let mut tied = votes.iter().filter(|(_, rank)| *rank == best);
    let (&action, _) = tied.next().unwrap();
    if tied.next().is_some() {
        return Err("塔公开搜索结果并列".into());
    }
    Ok(action)
}

pub fn decide(master: &Arc<Master>, input: Value) -> Result<Value> {
    let snapshot = &input["snapshot"];
    if snapshot.get("randomState").is_some() || snapshot.get("seed").is_some() {
        return Err("普通塔搜索不接受固定局的随机状态".into());
    }
    let request: Request = serde_json::from_value(input)?;
    request.check(master)?;
    let mut votes = Votes::new();
    let mut rollouts = 0u64;
    let mut rng = 0x794b_8235;
    let deadline = Instant::now() + Duration::from_millis(request.budget_ms);
    for i in 0..request.worlds {
        let world = request.sample(&mut rng)?;
        let (mut game, slots) = root(master, &world, &request.snapshot.played)?;
        request.stage.objective.enable_stars(&mut game);
        let mut filter = world.build_root_filter(&slots);
        if !request.legal.contains(&-1) {
            filter.retain(|&a| a != -1);
        }
        let mut legal = Vec::new();
        game.legal_actions(|a| legal.push(a), Some(&filter));
        if legal.is_empty() || game.is_unsupported() || game.unmodeled_len() != 0
            || (filter.iter().any(|&a| a != -1) && legal.iter().all(|&a| a == -1))
        {
            return Err("塔候选局面没有可验证的合法动作".into());
        }
        let left = deadline.saturating_duration_since(Instant::now()).as_millis() as u64;
        let budget = left / u64::from(request.worlds - i);
        if budget < 10 {
            return Err("塔搜索时间不足，未完成全部抽样".into());
        }
        Engine::next_rand_u32(&mut rng, 1);
        let (rank, actions, selects, count, _) =
            gnrpa_solve_fast_engine(&game, budget, 1, 2, 12, rng, Some(&legal))
                .ok_or("塔公开搜索命中未实现的规则")?;
        let first = *actions.first().ok_or("塔公开搜索无动作")?;
        let action = live_action(first, &slots)?;
        if count == 0 || !legal.contains(&first) || !request.legal.contains(&action)
            || actions.len() != selects.len() || actions.len() > 256
        {
            return Err("塔搜索结果不符合当前动作约束".into());
        }
        let path: Vec<_> = actions.into_iter().zip(selects)
            .map(|(action, selects)| Move { action, selects }).collect();
        let end = prefix(&game, &path, i32::MAX).ok_or("塔搜索路线无法复演")?;
        if !end.state.is_finished() || end.state.is_unsupported() || path.len() != end.moves.len()
            || end.state.score_of() != rank.score
            || request.stage.objective.stars(&end.state) != rank.tower_stars
        {
            return Err("塔搜索复演与终局不一致".into());
        }
        let entry = votes.entry(action).or_default();
        entry.0 += 1;
        entry.1 += u32::from(rank.tower_stars);
        entry.2 += i64::from(rank.score);
        rollouts += count;
    }
    Ok(json!({"action": winner(votes)?, "worlds": request.worlds, "rollouts": rollouts}))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stage() -> Stage {
        serde_json::from_value(json!({
            "gimmick":"tower-test", "order":[2,3,1], "counts":[2,1,1],
            "objective":{"rivals":[100,60,20]}
        })).unwrap()
    }

    #[test]
    fn resumed_turns_reserve_the_known_prefix_and_fixed_tail() {
        let mut rng = 5;
        let seen = ["", "dance", "visual", "dance"].map(str::to_string);
        let turns = stage().sample_targets(&seen, 8, &mut rng).unwrap();
        assert_eq!(turns, ["vocal", "dance", "visual", "dance", "vocal", "visual", "dance", "dance"]);
        let mut wrong = turns;
        wrong[4] = "dance".into();
        assert!(stage().sample_targets(&wrong, 8, &mut rng).is_err());
        assert!(stage().sample_targets(&["visual".into(), "visual".into()], 7, &mut rng).is_err());
        assert!(stage().sample_targets(&seen, 6, &mut rng).is_err());
    }

    #[test]
    fn merged_drinks_and_ties_have_no_implicit_slot_fallback() {
        assert_eq!(live_action(-2, &[1, 3]).unwrap(), -3);
        assert_eq!(live_action(-3, &[1, 3]).unwrap(), -5);
        assert!(live_action(-4, &[1, 3]).is_err());
        assert!(winner(Votes::from([(0, (4, 8, 20)), (1, (4, 8, 20))])).is_err());
        assert_eq!(winner(Votes::from([(0, (4, 8, 20)), (1, (4, 9, 10))])).unwrap(), 1);
    }
}
