//! Local, bounded checks for the engine-bench adapter.
use super::opening::{Jump, OpeningScan};
use super::scan::{QueuePrefix, Turn1ScanState};
use super::{SeedTracker, MAX_EXPANDED};
use std::sync::Arc;
use std::time::{Duration, Instant};

#[test]
fn bounded_ordinary_scan_retires_the_whole_bank_on_overflow() {
    let two = Arc::new(OpeningScan::new(
        [1, 0, 0], &[0, 0], &[3, 7], &[1], &[0], &[1], &[1], &[0],
    ));
    for space in [0, 1, 2] {
        let mut tracker = SeedTracker {
            bounded_opening: true,
            scan_state: Some(Turn1ScanState {
                next_seed: 99, end_seed: 99, kernel: two.clone(),
            }),
            candidates: vec![(1, 0); MAX_EXPANDED as usize - space],
            ..Default::default()
        };
        let until = || Instant::now() + Duration::from_secs(2);
        assert!(!tracker.advance_turn1_scan(Instant::now()));
        assert_eq!(tracker.scan_state.as_ref().unwrap().next_seed, 99);
        assert_eq!(tracker.advance_turn1_scan(until()), space == 2);
        if space == 2 {
            assert_eq!(tracker.candidates.len(), MAX_EXPANDED as usize);
            assert_eq!(&tracker.candidates[tracker.candidates.len() - 2..], [(99, 3), (99, 7)]);
            assert!(!tracker.failed && !tracker.bank_overflow);
            tracker.scan_state = Some(Turn1ScanState {
                next_seed: 100, end_seed: 100, kernel: two.clone(),
            });
            assert!(!tracker.advance_turn1_scan(until()));
        }
        assert!(tracker.bank_overflow && tracker.failed && !tracker.is_locked());
        assert!(tracker.scan_state.is_none() && tracker.candidates.is_empty());
    }
}

fn strip(offset: usize, names: &[u16]) -> (usize, usize, [u16; 16]) {
    let mut row = [0; 16];
    row[..names.len()].copy_from_slice(names);
    (offset, names.len(), row)
}

#[test]
fn merged_hand_keeps_the_same_keys_as_independent_queue_checks() {
    let ids = [5, 5, 2, 2, 3, 4, 6, 7, 8];
    let up = [1, 1, 1, 0, 2, 0, 0, 0, 1];
    for (init, hand, observed, strips) in [
        ([1, 1, 0, 0, 0, 0, 0, 0, 0], vec![5, 5], vec![1, 1], vec![strip(0, &[3]), strip(1, &[2, 7])]),
        ([1, 0, 0, 0, 0, 0, 0, 0, 0], vec![5, 2], vec![1, 0], vec![strip(0, &[2])]),
        ([0; 9], vec![2], vec![1], vec![strip(0, &[5, 3])]),
        // No proof when Initial cards remain, or when a draw is missing.
        ([1, 1, 0, 0, 0, 0, 0, 0, 0], vec![5], vec![1], vec![strip(0, &[3])]),
        ([0; 9], vec![2], vec![0], vec![strip(1, &[2])]),
    ] {
        for burns in [&[3u8][..], &[3, 7][..]] {
            let mut kernel = OpeningScan::new([1, 0, 0], &[0, 0], burns, &ids, &up, &init, &hand, &observed);
            let prefix = QueuePrefix::new(&ids, &init, hand.len(), &strips);
            let intervals = [(3, 519), (519, 8_213), ((1 << 32) - 4_103, 1u64 << 32)];
            let mut expected = Vec::new();
            for (lo, hi) in intervals { kernel.scan(lo, hi, &mut expected); }
            let original_count = expected.len();
            if let Some(prefix) = prefix {
                let jumps = burns.iter().map(|&n| Jump::new(n as usize)).collect::<Vec<_>>();
                expected.retain(|&(seed, b)| {
                    let jump = &jumps[burns.iter().position(|&burn| burn == b).unwrap()];
                    prefix.matches(jump.state(seed))
                });
                assert!(expected.len() < original_count);
            }
            assert!(!expected.is_empty());
            kernel.include_draws(&ids, &init, &strips);
            let mut actual = Vec::new();
            for (lo, hi) in intervals { kernel.scan(lo, hi, &mut actual); }
            assert_eq!(actual, expected);
        }
    }
}

#[cfg(feature = "tower")]
#[test]
fn tower_probe_stops_before_a_middle_search_and_honours_initial_overrides() {
    use engine_core::{data, master_pack::REQUIRED_TABLES, Engine, Master};
    let mut tables = data!({});
    for &name in REQUIRED_TABLES { tables[name] = data!([]); }
    tables["ProduceCard"] = data!([
        {"id":"a"},{"id":"b"},{"id":"c"},{"id":"d"},{"id":"first","isInitial":true}
    ]);
    tables["ProduceExamTrigger"] = data!([
        {"id":"start","phaseTypes":["ProduceExamPhaseType_StartPlay"]}
    ]);
    tables["ProduceExamStatusEnchant"] = data!([
        {"id":"extra","produceExamTriggerId":"start","produceExamEffectIds":["find"]}
    ]);
    tables["ProduceExamEffect"] = data!([{
        "id":"find","effectType":"ExamCardMove","produceCardSearchId":"only-d","pickRangeType":"All",
        "movePositionType":"ProduceCardMovePositionType_Hand"
    }]);
    tables["ProduceCardSearch"] = data!([{
        "id":"only-d","cardPositionType":"ProduceCardPositionType_Deck","produceCardIds":["d"]
    }]);
    let master = Arc::new(Master::from_pack(data!({
        "version":2,"rules":{"handLimit":5},"tables":tables
    })).unwrap());
    let mut options = data!({
        "gkhTowerEntry":true,"hostedAudition":true,"strict":true,"startTurn":1,
        "drawPerTurn":2,"preStatuses":[{"kind":"drawDown","value":1}],
        "deck":[{"id":"a"},{"id":"b"},{"id":"c"},{"id":"d"}]
    });
    let mut engine = Engine::new(master.clone(), options.clone()).unwrap();
    engine.register_enchant("extra", &data!({"fromItem":true,"charges":1})).unwrap().unwrap();
    assert!(super::opening::hosted_start_keeps_deal(&engine));
    assert_eq!(engine.tower_opening_draw().unwrap(), 1);
    assert!(engine.pools.hand.is_empty());
    engine.fire_opening_audition_entry().unwrap();
    assert_eq!(engine.pools.hand.iter().map(|&c| engine.card(c).id()).collect::<Vec<_>>(), ["a","d"]);
    assert_eq!(engine.card(engine.pools.deck[0]).id(), "b");
    options["deck"] = data!([{"id":"a"},{"id":"first"},{"id":"first"},{"id":"d"}]);
    let engine = Engine::new(master, options).unwrap();
    assert_eq!(engine.tower_opening_draw().unwrap(), 2);
}
