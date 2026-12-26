//! Read-only binding inside engine-bench::seedlock. There is no action dispatcher here.
use super::ReplayScreen;
use crate::policy::{hydrate_with_shadow, ObsTracker};
use crate::problem::BenchMasterIndex;
use serde::Deserialize;
use serde_json::{json, Value};
use std::time::{Duration, Instant};

/// Use a small spread of keys *only* to demonstrate that a prefix of
/// subsequent draws had to come from the top. The upstream verifier
/// declines the proof on searches, reshuffles, extra RNG or unsafe effects.
/// Its witness keys never enter the bank used for certification.
fn prepare_draw_filter(
    tracker: &mut super::SeedTracker, idx: &BenchMasterIndex, initial: &Value,
    events: &[Event], loadout: &Value,
) {
    if tracker.expanded_opening || events.is_empty() || !tracker.candidates.is_empty() {
        return;
    }
    let Some(scan) = tracker.scan_state.as_ref() else { return };
    let mut witness = Vec::new();
    for i in 0..16 {
        let lo = scan.next_seed + (scan.end_seed - scan.next_seed) * i / 16;
        scan.kernel.scan(lo, (lo + 4096).min(scan.end_seed + 1), &mut witness);
        if witness.len() >= 64 { break; }
    }
    if witness.is_empty() { return; }
    // Only the scratch tracker sees the recorded suffix here. The actual
    // tracker must still process *each* observation in order, including
    // public gauge reconciliation and select receipts after lock.
    let mut scratch = tracker.clone();
    let mut before = initial;
    for event in events {
        if event.after.get("result_score").is_some() { break; }
        if event.actions.is_empty() || screen(&event.after).is_err() { return; }
        for (i, action) in event.actions.iter().enumerate() {
            if check_action(before, action, i).is_err() { return; }
            scratch.record_action(before, action);
        }
        // Expired slice registers this screen without enumerating the bank.
        scratch.sync_obs(idx, &event.after, loadout, Instant::now(), None);
        if scratch.failed { return; }
        before = &event.after;
    }
    scratch.candidates = witness;
    let strips = scratch.proven_queue_strips(Instant::now() + Duration::from_millis(700));
    drop(scratch);
    if let Some(scan) = tracker.scan_state.as_mut() {
        if let Some(kernel) = std::sync::Arc::get_mut(&mut scan.kernel) {
            kernel.include_draws(&tracker.deck_id_idx, &tracker.is_init_flags, &strips);
        }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Event {
    pub actions: Vec<Value>,
    pub after: Value,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Replay {
    pub mode: Mode,
    pub pool: Option<Pool>,
    pub loadout: Value,
    pub initial: Value,
    pub events: Vec<Event>,
}

/// Quotas from the bound floor or the 77 audition, never read off a forecast.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Pool {
    order: [u8; 3],
    counts: [u8; 3],
}

impl Pool {
    /// The scan consumes only the measured leading attributes. The final
    /// three are fixed by rank. Never fabricate the unobserved interval.
    fn prepare(&self, initial: &mut Value, turns: usize) -> Result<(), String> {
        let types = initial["exam"]["types"].as_array_mut().ok_or("unknown attributes")?;
        let mut sorted = self.order;
        sorted.sort_unstable();
        let total = self.counts.iter().map(|&n| usize::from(n)).sum::<usize>();
        if sorted != [1, 2, 3] || total + 3 != types.len() || turns > types.len() {
            return Err("wrong turn pool".into());
        }
        let mut left = self.counts;
        for (i, observed) in types[..total].iter().enumerate() {
            if observed.is_null() && i >= turns { continue; }
            let k = self.order.iter().position(|t| observed == t).ok_or("unobserved turn")?;
            left[k] = left[k].checked_sub(1).ok_or("attribute count exceeded")?;
        }
        for (slot, attr) in types[total..].iter_mut().zip(self.order.iter().rev()) {
            if !slot.is_null() && slot != attr { return Err("fixed turn contradicts rank".into()); }
            *slot = json!(attr);
        }
        initial["exam"]["_pool"] = json!(self.counts);
        Ok(())
    }

    /// Only needed for isolated panel readings beyond the known prefix.
    /// Retiring a conflicting survivor cannot promote another candidate.
    fn matches(&self, mut seed: u32, observed: &[Value]) -> bool {
        let mut pool = Vec::new();
        for (attr, count) in self.order.into_iter().zip(self.counts) {
            pool.extend(std::iter::repeat_n(attr, usize::from(count)));
        }
        for value in observed.iter().take(pool.len()) {
            let i = engine_core::Engine::next_rand_u32(&mut seed, pool.len() as u32);
            let attr = pool.remove(i as usize);
            if !value.is_null() && value != &attr { return false; }
        }
        true
    }
}

#[derive(Deserialize, PartialEq)]
#[serde(rename_all = "lowercase")]
pub enum Mode {
    Observe,
    Verify,
}

#[cfg(feature = "tower")]
pub(super) fn tower_template(
    idx: &BenchMasterIndex, loadout: &Value, obs: &Value, hosted: bool
) -> Result<(engine_core::Engine, Vec<Value>, [i32; 3], i32, i32), String> {
    if obs["exam"]["produce"] != "tower" {
        return crate::problem::build_loadout_template_engine(idx, loadout, obs, hosted);
    }
    let mut stage: crate::tower::Setup =
        serde_json::from_value(loadout.clone()).map_err(|e| e.to_string())?;
    stage.prepare(&idx.master).map_err(|e| e.to_string())?;
    let opening = &mut stage.opening;
    let cards = opening["deck"].as_array().ok_or("deck")?.clone();
    let mut attrs = Vec::new();
    let mut bonuses = Vec::new();
    for v in obs["exam"]["types"].as_array().ok_or("missing tower schedule")? {
        let k = match v.as_i64() {
            Some(1) => "vocal", Some(2) => "dance", Some(3) => "visual",
            None if v.is_null() => "",
            _ => return Err("bad tower attribute".into()),
        };
        attrs.push(k);
        bonuses.push(opening["attributePermils"][k].clone());
    }
    let turns = opening["limitTurn"].as_i64().ok_or("limitTurn")? as i32;
    if attrs.len() != turns as usize { return Err("tower turn limit".into()); }
    opening["gkhTowerEntry"] = json!(true);
    opening["turnTargets"] = json!(attrs);
    opening["turnPermils"] = json!(bonuses);
    let bytes = serde_json::to_vec(&opening).map_err(|e| e.to_string())?;
    let engine = engine_core::Engine::from_json(idx.master.clone(), &bytes)?;
    // Only the engine's deal precedes StartPlay draws and searches. Expanded
    // openings use the separate upstream shortage kernel and its own checks.
    let hand = obs["hand"].as_array().ok_or("hand")?.len();
    let total = hand + obs["deck"].as_array().ok_or("deck")?.len();
    let draw = if total > cards.len() { hand } else { engine.tower_opening_draw()? };
    if draw == 0 || draw > hand { return Err("unresolved tower draw".into()); }
    Ok((engine, cards, [0; 3], turns, draw as i32))
}

fn check_action(obs: &Value, action: &Value, index: usize) -> Result<(), String> {
    let a = action.as_array().ok_or("malformed command")?;
    if index == 0 {
        let valid = match a.first().and_then(Value::as_str) {
            Some("end") => a.len() == 1,
            Some("play" | "drink") if a.len() == 2 => {
                let key = if a[0] == "play" { "hand" } else { "drinks" };
                a[1].as_u64().is_some_and(|i| i < obs[key].as_array().map_or(0, Vec::len) as u64)
            }
            _ => false,
        };
        if !valid || !obs["legal"].as_array().is_some_and(|legal| legal.contains(action)) {
            return Err("action not on the recorded screen".into());
        }
    } else if a.len() != 2 || a[0] != "select" ||
        !a[1].as_array().is_some_and(|picks| picks.iter().all(Value::is_u64)) {
        return Err("expected the recorded explicit choice".into());
    }
    Ok(())
}

fn validate_opening(idx: &BenchMasterIndex, obs: &Value, loadout: &Value) -> Result<(), String> {
    let exam = &obs["exam"];
    let limit = exam["limit"].as_u64().ok_or("limit")?;
    let types = exam["types"].as_array().ok_or("missing schedule")?;
    if exam["turn"] != 1 || !(5..=64).contains(&limit) || types.len() as u64 != limit ||
       types[0].is_null() ||
       !types.iter().all(|t| matches!(t.as_u64(), Some(1..=3)) ||
                               (t.is_null() && exam["_pool"].is_array())) ||
       !(1..=3).all(|t| types[types.len()-3..].contains(&json!(t))) {
        return Err("missing opening or invalid schedule".into());
    }
    #[cfg(feature = "tower")]
    let draws = {
        let _ = idx;
        let multipliers: Vec<_> = ["vocal", "dance", "visual"].iter()
            .map(|&k| &loadout["opening"]["attributePermils"][k]).collect();
        if exam["produce"] != "tower" || json!(multipliers) != exam["permil"] {
            return Err("different tower exam or multipliers".into());
        }
        let n = loadout["npc_draws"].as_u64().ok_or("tower opponents")?;
        let rivals = loadout["objective"]["rivals"].as_array().ok_or("unknown opponents")?;
        if n != limit * rivals.len() as u64 { return Err("inconsistent tower stage".into()); }
        n
    };
    #[cfg(not(feature = "tower"))]
    let draws = {
        let prod = loadout["produce_id"].as_str().ok_or("HIF produce")?;
        let idol = loadout["idol_card_id"].as_str().ok_or("HIF idol")?;
        let round = loadout["round"].as_str().ok_or("HIF round")?;
        let number = loadout["step_select_number"].as_i64().map(|n| n as i32);
        if exam["idol"] != idol || exam["produce"] != prod ||
            exam["step"] != crate::problem::round_to_obs_step(round) {
            return Err("different HIF exam".into());
        }
        let n = idx.audition_rival_count(prod, idol, round, number).ok_or("unknown HIF opponents")?;
        limit * n as u64
    };
    if limit - 3 + draws > u8::MAX.into() { return Err("unsupported opening length".into()); }
    Ok(())
}

fn screen(v: &Value) -> Result<(), String> {
    if v.get("select").is_some() || ReplayScreen::read(v).is_none() {
        return Err("incomplete public observation".into());
    }
    Ok(())
}

/// Some effects with no targets present a *zero* menu to LocalJudge. Rule
/// 77 emits no choice at all. Only consume the judge's own sole empty
/// response in the simulator. Never write this to the host receipt stream.
fn empty_menu(view: &Value) -> bool {
    let menu = &view["select"];
    menu["min"] == 0 && menu["max"] == 0
        && menu["cards"].as_array().is_some_and(Vec::is_empty)
        && view["legal"] == json!([["select", []]])
}

/// A hosted benchmark can explain a transfer by inferring a silent pick.
/// GKH receipts cannot. Replay the donated candidate once, through the
/// upstream local judge, with only the choices and menus actually recorded.
/// No additional scan, controller call, or policy action is involved.
fn audit_receipts(
    tracker: &super::SeedTracker, initial: &Value, events: &[Event],
) -> Result<(), String> {
    let mut board = tracker.template.clone().ok_or("missing template")?;
    let (seed, burn) = tracker.locked_seed.zip(tracker.locked_burn).ok_or("unknown candidate")?;
    super::scan::deal_opening(&mut board, seed, burn, None).ok_or("opening could not be replayed")?;
    let exam = &initial["exam"];
    let meta = crate::problem::ProblemRuntimeMeta {
        produce_id: exam["produce"].as_str().ok_or("produce")?.to_owned(),
        idol_card_id: exam["idol"].as_str().ok_or("idol")?.to_owned(),
        plan_num: serde_json::from_value(exam["plan"].clone()).map_err(|_| "plan")?,
        obs_step: exam["step"].as_str().unwrap_or_default().to_owned(),
        turn_types_int: exam["types"].as_array().ok_or("schedule")?.iter()
            .map_while(|v| v.as_i64().map(|n| n as i32)).collect(),
        permils: serde_json::from_value(exam["permil"].clone()).map_err(|_| "permil")?,
    };
    let mut judge = crate::judge::LocalJudge::for_replay(board, meta);
    let mut before = initial;
    for step in 0..=events.len() {
        let view = judge.public_obs();
        let engine = judge.engine_ref();
        if !engine.unsupported.is_empty() || !ReplayScreen::read(before).is_some_and(|s| s.matches(engine)) {
            return Err(format!("judge screen {step}"));
        }
        let native = view["legal"].as_array().ok_or("missing judge menu")?;
        let codes = |frame: &Value| -> Option<Vec<i32>> {
            let mut codes = frame["legal"].as_array()?.iter()
                .map(|a| super::obs_action_to_engine_code(engine, frame, a))
                .collect::<Option<Vec<_>>>()?;
            codes.sort_unstable();
            Some(codes)
        };
        if codes(before) != codes(&view) {
            return Err(format!("legal menu at {step}"));
        }
        let Some(event) = events.get(step) else { break; };
        let code = super::obs_action_to_engine_code(engine, before, &event.actions[0])
            .ok_or("action without a slot")?;
        let command = super::locked_code_to_obs_action(engine, code, &view, native)
            .ok_or_else(|| format!("unavailable in judge menu at {step}"))?;
        judge.step(&command).map_err(|_| format!("action at {step}"))?;
        let mut picks = event.actions[1..].iter().peekable();
        while judge.awaiting_pick() {
            let prompt = judge.public_obs();
            let pick = if empty_menu(&prompt) && picks.peek().copied() != Some(&prompt["legal"][0]) {
                &prompt["legal"][0]
            } else {
                picks.next().ok_or_else(|| format!("missing explicit choice at {step}"))?
            };
            judge.step(pick).map_err(|_| format!("choice at {step}"))?;
        }
        if picks.next().is_some() { return Err(format!("unexpected choice at {step}")); }
        if event.after.get("result_score").is_some() {
            if !judge.is_finished() || !judge.engine_ref().unsupported.is_empty() {
                return Err(format!("unexpected settlement at {step}"));
            }
            break;
        }
        before = &event.after;
    }
    Ok(())
}

/// Settlement is display evidence, not a hand written by either simulator.
/// Preserve the displayed score even when a model has already diverged.
pub fn track(idx: &BenchMasterIndex, input: Replay) -> Result<Value, String> {
    let terminal = input.events.last()
        .and_then(|event| event.after.get("result_score")).cloned();
    if let Some(score) = terminal {
        let actual = score.as_i64().filter(|&n| (0..=i32::MAX as i64).contains(&n))
            .ok_or("expected non-negative exam score")?;
        let mut out = replay(idx, input)
            .unwrap_or_else(|reason| json!({"status":"unavailable", "reason":reason}));
        out["observed_score"] = json!(actual);
        if let Some(predicted) = out["model_score"].as_i64() {
            out["observed_minus_model"] = json!(actual - predicted);
        }
        return Ok(out);
    }
    replay(idx, input)
}

fn replay(idx: &BenchMasterIndex, input: Replay) -> Result<Value, String> {
    let Replay { mode, pool, mut initial, events, loadout } = input;
    let prod = initial["exam"]["produce"].as_str().ok_or("unknown exam")?;
    if (cfg!(feature = "tower") && prod != "tower") ||
        (!cfg!(feature = "tower") && !matches!(prod, "produce-007" | "produce-008")) {
        return Err("wrong tracker profile".into());
    }
    let mut tracked = ObsTracker::default();
    tracked.seed_tracker.online_hosted = true;
    tracked.seed_tracker.bounded_opening = true;
    if mode == Mode::Verify {
        let exam = &initial["exam"];
        if exam.get("_pool").is_some() { return Err("unexpected pool".into()); }
        let mut through = 1;
        for (i, event) in events.iter().enumerate() {
            if i + 1 == events.len() && event.after.get("result_score").is_some() { break; }
            let after = &event.after["exam"];
            if ["idol", "produce", "step", "plan", "types", "permil"].iter()
                .any(|&key| after[key] != exam[key]) {
                return Err("different exam or schedule".into());
            }
            let turn = after["turn"].as_u64().ok_or("missing turn")?;
            if turn < through { return Err("out-of-order receipt".into()); }
            through = turn;
        }
        if let Some(p) = &pool {
            #[cfg(feature = "tower")]
            if loadout["order"] != json!(p.order) || loadout["counts"] != json!(p.counts) {
                return Err("different tower pool".into());
            }
            let n = exam["limit"].as_u64().ok_or("turn limit")?;
            p.prepare(&mut initial, through.min(n) as usize)?;
        }
        validate_opening(idx, &initial, &loadout)?;
    }
    let measured = initial["exam"]["types"].clone();
    let mut obs = initial.clone();
    let mut trace = Vec::new();
    let mut corrected = false;
    for step in 0..=events.len() {
        screen(&obs)?;
        // This is a replay of *confirmed* effects. Never call record_action on
        // recommendations, first taps, re-reads, or a prompt awaiting a choice.
        tracked.observe(&obs);
        let mut public = None;
        if obs["status"].is_array() {
            let (mut board, _, _) = hydrate_with_shadow(idx, &obs, &loadout, &tracked)?;
            tracked.reconcile_public_screen(idx, &mut board, &obs);
            tracked.sync_shadow(&board);
            public = Some(board);
        }
        let tracker = &mut tracked.seed_tracker;
        let difference = tracker.locked_engine.as_ref().and_then(|board| {
            if ReplayScreen::read(&obs)?.matches(board) { return None; }
            Some(json!({
                "expected":{"turn":board.turn, "score":board.score_of(), "block":board.block,
                            "stamina":board.stamina, "plays":board.play_count, "playable":board.remaining_plays()},
                "observed":{"turn":obs["exam"]["turn"], "values":obs["num"]},
                "faces":super::public_face_difference(board, &obs)
            }))
        });
        let at_frontier = events.get(step).is_none_or(|e| e.after.get("result_score").is_some());
        if mode == Mode::Verify {
            let slice = || Instant::now() + Duration::from_millis(700);
            if step == 0 {
                tracker.sync_obs(idx, &obs, &loadout, Instant::now(), None);
                prepare_draw_filter(tracker, idx, &obs, &events, &loadout);
            } else {
                tracker.sync_obs(idx, &obs, &loadout, slice(), None);
            }
            loop {
                tracker.finish_probe_audit(&obs, slice());
                if tracker.failed || tracker.is_locked() ||
                    (tracker.scan_state.is_none() && tracker.replay_cursor == 0) {
                    break;
                }
            }
            if tracker.bank_overflow {
                return Ok(json!({
                    "status":"incomplete", "reason":"opening_bank_overflow",
                    "limit":super::MAX_EXPANDED, "trace":trace, "scan_ms":tracker.scan_ms
                }));
            }
            if let Some(ref board) = public {
                corrected |= tracker.sync_public_gauges(board, obs["v"] == "uiobs.v2");
            }
        }
        let verified = tracker.certified_screen(&obs) && !tracker.waiting_for_select();
        if let (Some(p), Some(seed)) = (&pool, tracker.locked_seed) {
            if !p.matches(seed, measured.as_array().ok_or("missing schedule")?) {
                return Err("isolated turn contradicts replay".into());
            }
        }
        trace.push(json!({
            "step":step, "turn":obs["exam"]["turn"], "candidates":at_frontier.then(|| tracker.candidate_count()),
            "verified":verified && at_frontier, "turn_score":tracked.turn_score(),
            "public_state":public.as_ref().map(|b| json!({
                "piles_match":super::public_face_difference(b, &obs).is_none(),
                "stamina":b.stamina, "score":b.score_of(), "block":b.block,
                "review":b.status_value("review"), "concentration":b.status_value("concentration")
            }))
        }));
        if tracked.seed_tracker.failed || tracked.seed_tracker.waiting_for_select() ||
            tracked.seed_tracker.scan_state.is_some() {
            return Ok(json!({
                "status":if tracked.seed_tracker.failed {"unverified"} else {"incomplete"},
                "trace":trace, "difference":difference
            }));
        }
        let Some(ev) = events.get(step) else { break; };
        if ev.actions.is_empty() { return Err("empty receipt".into()); }
        for (index, action) in ev.actions.iter().enumerate() {
            check_action(&obs, action, index)?;
            tracked.record_action(&obs, action);
            if tracked.seed_tracker.failed { return Err(format!("invalid command at step {step}")); }
        }
        if ev.after.get("result_score").is_some() {
            if step+1 != events.len() || ev.after.as_object().is_none_or(|m| m.len()!=1) {
                return Err("unexpected result".into());
            }
            let tracker = &tracked.seed_tracker;
            let issue = if verified { audit_receipts(tracker, &initial, &events).err() } else { None };
            let confirmed = verified && issue.is_none();
            let model_score = tracker.locked_engine.as_ref().filter(|b|
                confirmed && b.is_finished() && !tracker.waiting_for_select() && b.unsupported.is_empty()
            ).map(|b| b.score_of());
            return Ok(json!({
                "status":"closed", "verified_before_result":confirmed, "model_score":model_score,
                "receipt_issue":issue,
                "public_gauge_repaired":corrected, "trace":trace
            }));
        }
        obs = ev.after.clone();
    }
    if mode == Mode::Observe {
        return Ok(json!({"status":"public","trace":trace}));
    }
    let tracker = &tracked.seed_tracker;
    let certified = tracker.certified_screen(&obs) && !tracker.waiting_for_select();
    let mut result = json!({
        "status":if certified {"verified"} else {"ambiguous"}, "trace":trace,
        "scope":"wire_replay", "public_gauge_repaired":corrected, "scan_ms":tracker.scan_ms
    });
    if certified {
        if let Err(issue) = audit_receipts(tracker, &initial, &events) {
            result["status"] = json!("state_only");
            result["receipt_issue"] = json!(issue);
        } else {
            result["candidate"] = json!({"seed":tracker.locked_seed,"burn":tracker.locked_burn});
        }
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::judge::LocalJudge;
    use crate::problem::{build_loadout_template_engine, ProblemRuntimeMeta};
    use engine_core::{data, master_pack::REQUIRED_TABLES, Master};
    use std::sync::Arc;

    #[test]
    fn direct_start_play_gauges_keep_the_deal_but_a_chain_is_not_a_scalar() {
        let mut tables = data!({});
        for &name in REQUIRED_TABLES { tables[name] = data!([]); }
        tables["ProduceCard"] = data!([{"id":"a"},{"id":"b"},{"id":"c"},{"id":"d"}]);
        tables["ProduceExamTrigger"] = data!([{
            "id":"start","phaseTypes":["ProduceExamPhaseType_StartPlay"]
        }]);
        tables["ProduceExamStatusEnchant"] = data!([
            {"id":"clean","produceExamTriggerId":"start","produceExamEffectIds":["buff","grant","bonus"]},
            {"id":"other","produceExamTriggerId":"start","produceExamEffectIds":["chained"]}
        ]);
        tables["ProduceExamEffect"] = data!([
            {"id":"buff","effectType":"ProduceExamEffectType_ExamParameterBuff","effectTurn":5},
            {"id":"grant","effectType":"ProduceExamEffectType_ExamPlayableValueAdd","effectCount":1},
            {"id":"bonus","effectType":"ProduceExamEffectType_ExamLessonBuffDependParameterBuff","effectValue1":1000},
            {"id":"chained","effectType":"ProduceExamEffectType_ExamPlayableValueAdd","chainProduceExamEffectId":"another"}
        ]);
        let master = Master::from_pack(data!({"version":2,"rules":{},"tables":tables})).unwrap();
        let bare = engine_core::Engine::new(Arc::new(master), data!({
            "startTurn":1, "hostedAudition":true, "skipInitialTurnStart":true, "strict":true,
            "drawPerTurn":3, "deck":[{"id":"a"},{"id":"b"},{"id":"c"},{"id":"d"}]
        })).unwrap();
        let mut template = bare.clone();
        template.register_enchant("clean", &data!({"fromItem":true,"charges":1})).unwrap().unwrap();
        assert!(super::super::opening::hosted_start_keeps_deal(&template));
        for seed in [112, 401, 3_034_000_056] {
            let mut expected = bare.clone();
            let mut actual = template.clone();
            for board in [&mut actual, &mut expected] {
                super::super::scan::deal_opening(board, seed, 3, None).unwrap();
            }
            assert_eq!(expected.pools.hand, actual.pools.hand);
            assert_eq!(expected.pools.deck, actual.pools.deck);
            assert_eq!(expected.rng, actual.rng);
            assert!(actual.remaining_plays() > expected.remaining_plays());
        }
        template.register_enchant("other", &data!({"fromItem":true,"charges":1})).unwrap().unwrap();
        assert!(!super::super::opening::hosted_start_keeps_deal(&template));
    }

    #[test]
    fn only_a_targetless_zero_menu_is_a_noop() {
        let mut v = json!({"select":{"min":0, "max":0, "cards":[]}, "legal":[["select",[]]]});
        assert!(empty_menu(&v));
        v["select"]["cards"] = json!([{"id":"card"}]);
        assert!(!empty_menu(&v));
        v["select"]["cards"] = json!([]);
        v["select"]["max"] = json!(1);
        assert!(!empty_menu(&v));
    }

    #[test]
    fn a_visible_transfer_does_not_replace_the_explicit_pick_or_legal_menu() {
        let mut tables = data!({});
        for &name in REQUIRED_TABLES {
            tables[name] = data!([]);
        }
        let deck = ["a", "b", "c", "d", "e", "f", "g"];
        tables["ProduceCard"] = engine_core::Cell::array(
            deck.iter().map(|&id| data!({"id": id})).collect(),
        );
        tables["ProduceDrink"] = data!([{"id":"drink","produceDrinkEffectIds":["effect"]}]);
        tables["ProduceCardSearch"] = data!([{
            "id":"source","cardPositionType":"ProduceCardPositionType_Deck"
        }]);
        tables["ProduceExamEffect"] = data!([{
            "id":"effect","effectType":"ExamCardMove","produceCardSearchId":"source",
            "movePositionType":"ProduceCardMovePositionType_Hand","pickRangeType":"Select",
            "pickCountMin":1,"pickCountMax":1,"effectCount":1
        }]);
        let master = Master::from_pack(data!({"version":2,"rules":{"handLimit":5},"tables":tables})).unwrap();
        let idx = BenchMasterIndex::build(Arc::new(master));
        let loadout = json!({"deck_cards":deck, "drink_ids":["drink"], "parameters":[120,110,100]});
        let base = json!({"exam":{"limit":5,"plan":1,"types":[1,2,3,2,1]}});
        let (mut board, ..) = build_loadout_template_engine(&idx, &loadout, &base, true).unwrap();
        let tracker = super::super::SeedTracker {
            locked_seed: Some(39), locked_burn: Some(12), template: Some(board.clone()),
            ..Default::default()
        };
        super::super::scan::deal_opening(&mut board, 39, 12, None).unwrap();
        let meta = ProblemRuntimeMeta {
            produce_id:"produce-008".into(), idol_card_id:"test".into(), plan_num:1,
            obs_step:"AUDITION_MID1".into(), turn_types_int:vec![1,2,3,2,1], permils:[10000;3]
        };
        let mut judge = LocalJudge::for_replay(board, meta);
        let before = judge.public_obs();
        let actions = vec![json!(["drink",0]), json!(["select",[1]])];
        for a in &actions { judge.step(a).unwrap(); }
        let mut trace = [Event { actions, after: judge.public_obs() }];
        audit_receipts(&tracker, &before, &trace).unwrap();
        let pick = trace[0].actions.pop().unwrap();
        let issue = audit_receipts(&tracker, &before, &trace).unwrap_err();
        assert!(issue.contains("missing explicit choice"), "{issue}");
        trace[0].actions.push(pick);
        trace[0].after["legal"] = json!([]);
        let issue = audit_receipts(&tracker, &before, &trace).unwrap_err();
        assert!(issue.contains("legal menu"), "{issue}");
    }
}
