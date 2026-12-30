use super::*;
use crate::{branches::prefix, replay, tower::Setup};
use engine_core::{data, master_pack::REQUIRED_TABLES, Master};
use serde_json::json;

#[test]
fn validated_mechanics_select_six_different_profiles() {
    use Mechanic::*;
    for (name, expected, plan) in [
        ("exam_parameter_buff", Condition, 1),
        ("exam_lesson_buff", Focus, 1),
        ("exam_review", Review, 2),
        ("exam_card_play_aggressive", Energy, 2),
        ("exam_concentration", Stance, 3),
        ("exam_full_power", FullPower, 3),
        ("new_mechanic", Unknown, 0),
    ] {
        let parsed: Mechanic = serde_json::from_value(json!(name)).unwrap();
        assert_eq!(parsed, expected);
        for code in 1..=3 {
            assert_eq!(parsed.supports(code), plan == code);
        }
    }
    assert_eq!(Mechanic::default(), Unknown);
}

#[test]
fn beam_time_is_part_of_the_worker_budget_and_leaves_independent_starts() {
    for workers in 1..=64 {
        let jobs = 3 * workers;
        for ms in [12, 149, 150, 300, 11000] {
            let shares: Vec<_> = (0..jobs).map(|i| continuation(i, ms)).collect();
            assert!(shares.iter().sum::<u64>() <= jobs as u64 * ms / 5);
            assert!(shares.iter().all(|&s| s + 12 <= ms && s <= 500));
            assert!(shares.chunks(3).all(|group| group.contains(&0)));
        }
    }
    for available in [36, 300, 450, 4812, 33000, 36000, 46000, 300000] {
        let (independent, beam) = split(available, 11000, 3);
        assert!(independent >= (available / 3).min(11000) * 4 / 5);
        assert!(3 * independent + beam <= available);
        assert!(beam * 4 <= 3 * independent);
    }
    assert_eq!(split(4800, 11000, 3), (1280, 960));
    assert_eq!(split(46000, 11000, 3), (11000, 8250));
}

#[test]
fn cutoff_returns_no_partial_candidate_and_no_equal_replacement() {
    let tower = replay::reorder::tests::simple(1);
    let root: FastEngine = tower.start().unwrap();
    let (line, n) = explore(&root, 5, 0, Instant::now(), &Orders::default());
    assert!(line.is_none());
    assert_eq!(n, 0);
    let mut beam = Beam::new(&root, 5, Instant::now() + Duration::from_secs(5));
    let mut winner = None;
    beam.expand(&root, 32, 0., &mut winner);
    let line = winner.unwrap();
    assert_eq!(line.rank, (0, 38));
    let trace = prefix(&root, &line.moves, i32::MAX).unwrap();
    assert!(trace.state.is_finished());
    assert_eq!(trace.state.score_of(), line.rank.1);
    assert!(!features::compounds(&root));
    let (empty, n) = continue_line(&root, &line, Mechanic::Focus, 3, Instant::now());
    assert!(empty.is_none());
    assert_eq!(n, 0);
}

#[test]
fn one_deterministic_order_per_width_without_stealing_the_original_lanes() {
    let orders = Orders::default();
    let mut changed = Vec::new();
    for lane in (0..16).rev() {
        let (width, offset, initial) = pilot(lane);
        assert_eq!(width, [64, 48, 80, 96][lane % 4]);
        let actual = orders.noise(width, initial);
        if actual != offset {
            assert_eq!(actual, ALTERNATE_NOISE);
            changed.push(lane);
        }
    }
    assert_eq!(changed, [14, 12, 10, 8, 6, 4]);
    assert_eq!(orders.noise(64, 0.), ALTERNATE_NOISE);
    assert_eq!(orders.noise(80, 0.), ALTERNATE_NOISE);
    assert_eq!(orders.noise(96, 0.), 0.);
    assert_eq!(orders.noise(LIMIT, 0.04), 0.04);
    assert_eq!(orders.noise(LIMIT, 0.), 0.);
    assert_eq!(orders.noise(LIMIT, 0.), ALTERNATE_NOISE);
    assert_eq!(Orders::default().noise(64, 0.), 0.);
}

#[test]
fn parallel_passes_keep_exactly_one_unperturbed_expansion_at_a_measured_width() {
    use rayon::prelude::*;
    let orders = Orders::default();
    let plain = (0..64).into_par_iter().filter(|_| orders.noise(179, 0.) == 0.).count();
    assert_eq!(plain, 1);
}

fn board_with_deck(deck: [&str; 4], turns: i32) -> FastEngine {
    let mut tables = data!({});
    for &name in REQUIRED_TABLES {
        tables[name] = data!([]);
    }
    tables["ProduceCardSearch"] = data!([
        {"id":"spent", "cardPositionType":"ProduceCardPositionType_Lost", "produceCardIds":["source"]},
        {"id":"owner", "cardPositionType":"ProduceCardPositionType_Target", "isSelf":true}
    ]);
    tables["ProduceExamTrigger"] = data!([
        {"id":"requires-good", "phaseTypes":["ProduceExamPhaseType_None"],
         "fieldStatusTypes":["ProduceExamFieldStatusType_ParameterBuffUp"], "fieldStatusValues":[1]},
        {"id":"start", "phaseTypes":["ProduceExamPhaseType_StartPlay"],
         "fieldStatusTypes":["ProduceExamFieldStatusType_RemainingTurn"], "fieldStatusValues":[2]}
    ]);
    tables["ProduceExamStatusEnchant"] = data!([{
        "id":"replay", "produceExamTriggerId":"start", "produceExamEffectIds":["auto"]
    }]);
    tables["ProduceExamEffect"] = data!([
        {"id":"brief", "effectType":"ExamParameterBuff", "effectTurn":1},
        {"id":"block", "effectType":"ExamBlock", "effectValue1":5, "effectCount":1},
        {"id":"again", "effectType":"ExamStatusEnchantEncore", "effectValue1":1,
         "effectTurn":-1, "effectCount":1, "produceExamStatusEnchantId":"replay"},
        {"id":"auto", "effectType":"ExamForcePlayCardSearch", "produceCardSearchId":"owner",
         "pickRangeType":"ProducePickRangeType_All", "pickCountMin":1, "pickCountMax":1},
        {"id":"duration", "effectType":"ExamParameterBuffPerSearchCount", "effectValue1":2,
         "effectValue2":1500, "produceCardSearchId":"spent"},
        {"id":"good", "effectType":"ExamParameterBuff", "effectTurn":20},
        {"id":"excellent", "effectType":"ExamParameterBuffMultiplePerTurn", "effectTurn":1},
        {"id":"extra", "effectType":"ExamReviewCountAdd", "effectValue1":1, "effectTurn":2},
        {"id":"boost", "effectType":"ExamReviewMultiple", "effectValue1":1000, "effectTurn":2},
        {"id":"burst", "effectType":"ExamLesson", "effectValue1":10, "effectCount":2}
    ]);
    tables["ProduceCard"] = data!([
        {"id":"enable", "playEffects":[{"produceExamEffectId":"brief"}]},
        {"id":"again", "playProduceExamTriggerId":"requires-good",
         "playMovePositionType":"ProduceCardMovePositionType_Lost",
         "playEffects":[{"produceExamEffectId":"block"},
                        {"produceExamEffectId":"block","produceExamTriggerId":"requires-good"},
                        {"produceExamEffectId":"again","isOncePlayEffect":true}]},
        {"id":"source", "playMovePositionType":"ProduceCardMovePositionType_Lost"},
        {"id":"other", "playMovePositionType":"ProduceCardMovePositionType_Lost"},
        {"id":"count", "playEffects":[{"produceExamEffectId":"duration"}]},
        {"id":"build", "playEffects":[{"produceExamEffectId":"good"}]},
        {"id":"convert", "playEffects":[{"produceExamEffectId":"excellent"}]},
        {"id":"status", "playEffects":[{"produceExamEffectId":"extra"}, {"produceExamEffectId":"boost"}]},
        {"id":"hit", "playEffects":[{"produceExamEffectId":"burst"}]}
    ]);
    let rules: engine_core::Cell =
        serde_json::from_value(engine_core::master_pack::default_rules_json()).unwrap();
    let master = Master::from_pack(data!({"version":2, "tables":tables, "rules":rules})).unwrap();
    let setup: Setup = serde_json::from_value(json!({
        "opening": {
            "planType":"ProducePlanType_Plan1",
            "skipInitialTurnStart":true, "hostedAudition":turns > 1, "drawPerTurn":4, "playPerTurn":4,
            "startTurn":1, "limitTurn":turns, "stamina":20, "maxStamina":20,
            "attributePermils":{"vocal":1000,"dance":1000,"visual":1000},
            "deck":[{"id":deck[0],"guid":"A"}, {"id":deck[1],"guid":"B"},
                    {"id":deck[2],"guid":"C"}, {"id":deck[3],"guid":"D"}]
        },
        "order":[1,2,3], "counts":[turns,0,0], "npc_draws":0,
        "gimmick":"", "effect_count":0, "objective":{"rivals":[1]}
    })).unwrap();
    setup.board(master.into(), 42).unwrap().start().unwrap()
}

fn play(state: &mut FastEngine, id: &str) {
    let index = (0..state.hand_len()).find(|&i| state.hand_card_id(i) == id).unwrap();
    state.step(index as i32).unwrap();
}

#[test]
fn condition_duration_uses_only_matching_lost_instances_and_rounds_up_once() {
    for (matches, turns) in [(0, 2), (1, 4), (2, 5)] {
        let mut state = board_with_deck(["source", "source", "other", "count"], 1);
        if matches < 2 {
            play(&mut state, "other");
        }
        for _ in 0..matches {
            play(&mut state, "source");
        }
        play(&mut state, "count");
        assert_eq!(state.param_buff_turns(), turns);
    }
}

#[test]
fn encore_rechecks_each_effect_but_not_the_original_manual_play_requirement() {
    let mut state = board_with_deck(["enable", "again", "hit", "hit"], 4);
    let manual = (0..state.hand_len()).find(|&i| state.hand_card_id(i) == "again").unwrap();
    assert!(state.clone().step(manual as i32).is_err());
    play(&mut state, "enable");
    play(&mut state, "again");
    assert_eq!(state.block(), 10);
    state.step(-1).unwrap();
    assert_eq!(state.block(), 10);
    state.step(-1).unwrap();
    assert_eq!(state.param_buff_turns(), 0);
    assert_eq!(state.block(), 15);
    state.step(-1).unwrap();
    assert_eq!(state.block(), 15);
}

#[test]
fn review_promotes_alternative_inventories_without_displacing_leaders_or_a_unique_slot() {
    use crate::search::review;
    use crate::branches::Branch;
    let make = |deck, action| Branch {
        state: board_with_deck(deck, 3),
        moves: vec![Move { action, selects: vec![] }],
        turn_start: 0,
    };
    let base = make(["build", "other", "hit", "source"], 0);
    let held = make(["build", "other", "hit", "status"], 1);
    let mut active = held.clone();
    play(&mut active.state, "status");
    active.moves[0].action = 2;
    let combo = make(["status", "status", "source", "other"], 3);
    let mut wave = vec![base.clone(); 16];
    wave[12] = held.clone();
    let saved = [held, active];
    let jobs = [base.clone(), combo];
    let deadline = Instant::now() + Duration::from_secs(5);
    review::diversify(&mut wave, &saved, &jobs, &[0, 1], deadline);
    let actions: Vec<_> = wave.iter().map(|b| b.moves[0].action).collect();
    assert_eq!(&actions[..12], &[0; 12]);
    assert_eq!(actions[12..], [1, 2, 3, 0]);
    for size in [8, 16] {
        let mut unchanged = vec![base.clone(); size];
        let stop = if size == 8 { deadline } else { Instant::now() };
        review::diversify(&mut unchanged, &saved, &jobs, &[1], stop);
        assert!(unchanged.iter().all(|b| b.moves == base.moves));
    }
}

#[test]
fn archived_review_alternatives_stop_at_the_same_turn_and_replay_their_prefix() {
    let root = board_with_deck(["build", "other", "hit", "status"], 3);
    let status = (0..root.hand_len()).find(|&i| root.hand_card_id(i) == "status").unwrap() as i32;
    let line = |actions: &[i32]| Line {
        moves: actions.iter().map(|&action| Move { action, selects: vec![] }).collect(),
        rank: (0, 0),
    };
    let archive = [line(&[-1, -1, -1]), line(&[-1, -1, -1]), line(&[status, -1, -1, -1])];
    let stop = Instant::now() + Duration::from_secs(5);
    let options = crate::search::review::anchors(&root, &archive, 1, 16, stop);
    assert_eq!(options.len(), 2);
    for b in options {
        assert_eq!(b.state.turn(), 2);
        let from_root = prefix(&root, &b.moves, i32::MAX).unwrap();
        assert_eq!(from_root.state.exact_tt_key(true), b.state.exact_tt_key(true));
    }
    assert!(crate::search::review::anchors(&root, &archive, 3, 16, stop).is_empty());
}

#[test]
fn the_engine_applies_every_good_layer_to_each_actual_hit() {
    let mut state = board_with_deck(["build", "convert", "status", "hit"], 1);
    let mut features = Features::new(&state);
    play(&mut state, "build");
    assert_eq!(state.param_buff_turns(), 20);
    assert_eq!(state.parameter_multiplier(), 1500.);
    let pending = features.setup(&mut state, Mechanic::Condition);
    play(&mut state, "convert");
    assert_eq!(state.tower_condition(), (1, 1500, 100));
    assert_eq!(state.parameter_multiplier(), 3500.);
    assert!(features.setup(&mut state, Mechanic::Condition) > pending);
    play(&mut state, "status");
    let mut layers = Vec::new();
    state.tower_review(|count, value, duration| layers.push((count, value, duration)));
    assert!(layers.contains(&(false, 1000, 3)));
    assert!(layers.contains(&(true, 1, 3)));
    let mut direct = Vec::new();
    state.tower_attacks(state.hand_card_handle(0), |_, _, _, n| direct.push(n));
    assert_eq!(direct, [2]);
    play(&mut state, "hit");
    assert_eq!(state.score_of(), 70);
}
