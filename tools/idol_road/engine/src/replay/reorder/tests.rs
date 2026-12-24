use super::*;
use crate::tower::Setup;
use engine_core::{data, master_pack::REQUIRED_TABLES, Master};
use std::time::Duration;

pub(crate) fn simple(turns: i32) -> Tower {
    let mut tables = data!({});
    for &name in REQUIRED_TABLES {
        tables[name] = data!([]);
    }
    tables["ProduceExamEffect"] = data!([
        {"id": "add", "effectType": "ExamLesson", "effectValue1": 30, "effectCount": 1},
        {"id": "buff", "effectType": "ExamLessonBuff", "effectValue1": 8, "effectCount": 1}
    ]);
    tables["ProduceCard"] = data!([
        {"id": "hit", "playEffects": [{"produceExamEffectId": "add"}]},
        {"id": "focus", "playEffects": [{"produceExamEffectId": "buff"}]}
    ]);
    // Match the production pack. A partial rules map gives turn two
    // incorrect defaults, which can zero out the second play.
    let rules: engine_core::Cell =
        serde_json::from_value(engine_core::master_pack::default_rules_json()).unwrap();
    let master = Master::from_pack(data!({
        "version": 2, "tables": tables, "rules": rules
    })).unwrap();
    let setup: Setup = serde_json::from_value(json!({
        "opening": {
            "skipInitialTurnStart": true, "drawPerTurn": 2, "playPerTurn": 2 / turns,
            "autoEndTurn": true, "startTurn": 1, "limitTurn": turns,
            "stamina": 20, "maxStamina": 20,
            "attributePermils": {"vocal": 1000, "dance": 1000, "visual": 1000},
            "deck": [{"id": "focus", "guid": "A"}, {"id": "hit", "guid": "B"}]
        },
        "order": [1,2,3], "counts": [1,0,0], "npc_draws": 0,
        "gimmick": "", "effect_count": 0, "objective": {"rivals": [1]}
    })).unwrap();
    setup.board(master.into(), 1).unwrap()
}

fn movement(action: i32) -> Move {
    Move { action, selects: Vec::new() }
}

#[test]
fn improves_only_a_complete_verified_record() {
    let tower = simple(1);
    let root = opening(&tower).unwrap();
    assert_eq!(root.hand_len(), 2);
    let hit = (0..2).find(|&i| root.hand_card_id(i) == "hit").unwrap() as i32;
    let line = [movement(hit), movement(0)];
    let commands: Vec<_> = line.iter().map(Command::from).collect();
    let before = trace(&tower, &commands).unwrap();
    assert_eq!(before["frames"][2]["ended"], true);
    let score = before["frames"][2]["score"].as_i64().unwrap() as i32;
    let limit = Instant::now() + Duration::from_secs(1);
    let winner = improve(&tower, &line, score, true, limit).unwrap();
    assert_eq!(winner.moves, [movement(1 - hit), movement(0)]);
    assert!(winner.score > score);
    assert_eq!(winner.stars, 3);
    assert!(improve(&tower, &winner.moves, winner.score, true, limit).is_none());
    assert!(improve(&tower, &line, score + 1, true, limit).is_none());
    assert!(improve(&tower, &line[..1], score, true, limit).is_none());
    assert!(improve(&tower, &line, score, true, Instant::now()).is_none());
    assert!(improve(&tower, &[movement(9)], score, true, limit).is_none());
    assert!(!winner.accepts(winner.score + 1, 2, true));
    assert!(!winner.accepts(winner.score, 3, true));
}

#[test]
fn score_only_accepts_a_higher_score_regardless_of_stars() {
    let best = Outcome { score: 1_041_841, stars: 3, moves: Vec::new() };
    assert!(best.accepts(1_051_031, 2, false));
    assert!(!best.accepts(1_051_031, 2, true));
    assert!(best.accepts(1_051_031, 3, true));
    assert!(!best.accepts(best.score, 2, false));
    assert!(!best.accepts(best.score - 1, 3, false));
}

fn candidate(handle: u16) -> SelectCand {
    SelectCand {
        handle,
        form_idx: 3,
        id_hash: 123,
        up: 1,
        cust_count: 1,
        is_trouble: false,
    }
}

#[test]
fn targets_are_unique_instances_even_if_slots_or_names_collide() {
    let mut ids = Instances::default();
    ids.effects.push("copy".into());
    ids.cards.insert(0, "a".into());
    ids.cards.insert(1, "b".into());
    let zones = HashMap::from([(0, "hand"), (1, "hand")]);
    let capture = |ids: &Instances, order: [u16; 2], slot| {
        Prompt::capture(ids, &zones, (0, 1), &order.map(candidate), &[slot])
    };
    let a = capture(&ids, [0, 1], 0).unwrap();
    assert!(a == capture(&ids, [1, 0], 1).unwrap());
    assert!(a != capture(&ids, [1, 0], 0).unwrap());
    assert!(capture(&ids, [0, 0], 0).is_err());
    assert!(capture(&ids, [u16::MAX, 1], 0).is_err());
    assert!(capture(&ids, [9, 1], 0).is_err());
    ids.identities.insert(0, "new growth".into());
    assert!(a != capture(&ids, [0, 1], 0).unwrap());
    ids.cards.insert(1, "a".into());
    assert!(capture(&ids, [0, 1], 0).is_err());
}

#[test]
fn sibling_branches_cannot_inherit_a_copy_or_a_growth() {
    let original = opening(&simple(1)).unwrap();
    let mut first = fork(&original);
    let mut second = fork(&original);
    first.observer_mut().on_grow_applied(0, 12, true);
    first.observer_mut().on_card_dup(0, 2);
    second.observer_mut().on_card_dup(1, 2);
    let a = first.observer().0.borrow();
    let b = second.observer().0.borrow();
    assert!(a.known(2) && b.known(2));
    assert!(a.births != b.births);
    assert_ne!(a.identities[&0], b.identities[&0]);
    assert!(!original.observer().0.borrow().known(2));
}

#[test]
fn adjacent_turns_rebind_the_redrawn_card() {
    let tower = simple(2);
    let mut state = opening(&tower).unwrap();
    let mut original = Vec::new();
    for name in ["hit", "focus"] {
        let slot = (0..state.hand_len()).find(|&i| state.hand_card_id(i) == name).unwrap();
        let play = movement(slot as i32);
        advance(&mut state, Command::from(&play)).unwrap();
        original.push(play);
    }
    assert!(state.is_finished());
    let limit = Instant::now() + Duration::from_secs(1);
    assert_eq!(state.score_of(), 30);
    let better = improve(&tower, &original, state.score_of(), true, limit).unwrap();
    let commands: Vec<_> = better.moves.iter().map(Command::from).collect();
    let path = trace(&tower, &commands).unwrap();
    for (i, expected) in ["focus", "hit"].iter().enumerate() {
        let frame = &path["frames"][i];
        assert_eq!(frame["turn"], i + 1);
        assert_eq!(frame["hand"][better.moves[i].action as usize][1], *expected);
    }
    assert_eq!(better.score, 38);
}
