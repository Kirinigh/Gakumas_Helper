use crate::Result;
use engine_core::sim::{SelectDriver, SimCore, SimObserver};
use engine_core::{Cell, Engine, Master};
use engine_corpus::capture::compile_gimmick_group;
use serde::Deserialize;
use serde_json::{json, Value};
use std::sync::Arc;

#[derive(Deserialize)]
pub struct Setup {
    pub opening: Value,
    pub gimmick: String,
    pub effect_count: usize,
    order: [usize; 3],
    counts: [usize; 3],
    npc_draws: usize,
    pub objective: Objective,
}

#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Objective {
    rivals: Vec<i32>,
    lost_ssr_max: Option<usize>,
    debuffs_min: Option<usize>,
}

pub struct Tower {
    pub master: Arc<Master>,
    pub objective: Objective,
    opening: Cell,
    pub schedule: Vec<usize>,
}

pub fn exam_settings(master: &Master) -> Result<&Cell> {
    let setting = master.row("ExamSetting", "p_exam_setting-1");
    if !setting["handLimit"].as_i64().is_some_and(|n| n > 0)
        || !setting["produceExamPanicStaminaCandidates"].as_array().is_some_and(|a| {
            !a.is_empty() && a.iter().all(|c| c.as_i64().is_some_and(|v| v > 0))
        })
    {
        return Err("塔主表缺少考试设置或恐慌体力费用".into());
    }
    Ok(setting)
}

pub fn base_turns(order: [usize; 3], counts: [usize; 3]) -> Result<usize> {
    let mut sorted = order;
    sorted.sort_unstable();
    if sorted != [1, 2, 3] || counts.iter().any(|&n| n > 61) {
        return Err("关卡属性顺序或回合分配无效".into());
    }
    let turns = counts.iter().sum::<usize>() + 3;
    if !(4..=64).contains(&turns) {
        return Err("关卡回合数无效".into());
    }
    Ok(turns)
}

impl Setup {
    pub fn prepare(&mut self, master: &Master) -> Result<()> {
        let effects = compile_gimmick_group(master, &self.gimmick);
        if effects.len() != self.effect_count {
            return Err(format!(
                "关卡机关 {} 不完整，期望 {}，读取 {}",
                self.gimmick,
                self.effect_count,
                effects.len()
            )
            .into());
        }
        let turns = base_turns(self.order, self.counts)?;
        self.objective.validate()?;
        if self.npc_draws > 4096 || effects.is_empty() || !self.opening["rules"].is_object() {
            return Err("关卡回合配置或开局规则无效".into());
        }
        let settings = exam_settings(master)?;
        self.opening["examType"] = json!("Tower");
        let random_position = "fixMoveCardDeckRandomPositionEnable";
        if let Some(enabled) = settings[random_position].as_bool() {
            self.opening["rules"][random_position] = json!(enabled);
        }
        self.opening["rules"]["produceExamPanicStaminaCandidates"] =
            json!(settings["produceExamPanicStaminaCandidates"]);
        self.opening["turnGimmicks"] = Value::Array(effects);
        self.opening["limitTurn"] = json!(turns);
        Ok(())
    }

    pub fn board(&self, master: Arc<Master>, seed: u32) -> Result<Tower> {
        let mut rng = seed;
        let mut pool = Vec::new();
        for (kind, count) in self.order.iter().zip(self.counts) {
            pool.extend(std::iter::repeat_n(*kind, count));
        }
        let mut schedule = Vec::new();
        while !pool.is_empty() {
            let index = Engine::next_rand_u32(&mut rng, pool.len() as u32);
            schedule.push(pool.remove(index as usize));
        }
        schedule.extend(self.order.iter().rev());
        // Tower rolls each rival's score for every scheduled turn before shuffling.
        for _ in 0..self.npc_draws {
            Engine::next_rand_u32(&mut rng, 1);
        }
        let mut opts = self.opening.clone();
        let deck = opts["deck"].as_array_mut().ok_or("缺少技能卡")?;
        if !(1..=64).contains(&deck.len()) {
            return Err("无效的牌组长度".into());
        }
        for n in (2..=deck.len()).rev() {
            let index = Engine::next_rand_u32(&mut rng, n as u32);
            deck.swap(n - 1, index as usize);
        }
        let names = ["vocal", "dance", "visual"];
        let targets: Vec<_> = schedule.iter().map(|kind| names[kind - 1]).collect();
        let bonuses: Vec<_> = targets
            .iter()
            .map(|name| opts["attributePermils"][*name].clone())
            .collect();
        opts["turnTargets"] = json!(targets);
        opts["turnPermils"] = Value::Array(bonuses);
        opts["randomState"] = json!(rng);
        Ok(Tower {
            master,
            objective: self.objective.clone(),
            opening: serde_json::from_value(opts)?,
            schedule,
        })
    }
}

impl Tower {
    pub fn identity(&self, guid: &str) -> Option<String> {
        let row = self.opening["deck"]
            .as_array()?
            .iter()
            .find(|row| row["guid"].as_str() == Some(guid))?;
        Some(row["customizeGrowEffectIds"].to_string())
    }

    pub fn start<O: SimObserver, S: SelectDriver>(&self) -> Result<SimCore<O, S>> {
        let mut game = SimCore::from_opening_cell(self.master.clone(), self.opening.clone())?;
        game.fire_opening_tower_entry()
            .map_err(|error| format!("发动开局效果失败 {error:?} {:?}", game.unmodeled()))?;
        if game.is_finished() || game.unmodeled_len() != 0 {
            return Err("开局含未支持的效果".into());
        }
        Ok(game)
    }

    pub fn attribute(&self, turn: i32) -> usize {
        // Extra turns inherit the last scheduled attribute.
        self.schedule[(turn.max(1) as usize).min(self.schedule.len()) - 1]
    }

    pub fn stars<O: SimObserver, S: SelectDriver>(&self, game: &SimCore<O, S>) -> u8 {
        self.objective.stars(game)
    }
}

impl Objective {
    pub fn validate(&self) -> Result<()> {
        if self.rivals.is_empty() || self.rivals.iter().any(|&score| score < 0)
            || (self.lost_ssr_max.is_some() && self.debuffs_min.is_some())
        {
            return Err("塔目标或对手条件无效".into());
        }
        Ok(())
    }

    pub fn enable_stars<O: SimObserver, S: SelectDriver>(&self, game: &mut SimCore<O, S>) {
        game.set_tower_goal(&self.rivals, self.lost_ssr_max, self.debuffs_min);
    }

    pub fn stars<O: SimObserver, S: SelectDriver>(&self, game: &SimCore<O, S>) -> u8 {
        game.tower_stars(&self.rivals, self.lost_ssr_max, self.debuffs_min)
    }
}
