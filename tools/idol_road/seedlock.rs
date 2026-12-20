// Dedicated Tower adapter for seedlock-fast's OpeningScan.
// Protocol v1: quotas, observed turn indices, burn, ordered card IDs, initial
// flags, colon-separated opening batches, thread limit.
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::thread;

const CHUNK: u64 = 1 << 20;
const LIMIT: usize = 262_144;

fn values<T: std::str::FromStr>(s: &str) -> Vec<T>
where
    T::Err: std::fmt::Debug,
{
    s.split(',')
        .map(|v| v.parse().expect("bad numeric input"))
        .collect()
}

struct Observations {
    cards: Vec<u16>,
    fixed: Vec<u8>,
    batches: Vec<Vec<u16>>,
    jump: opening::Jump,
}

impl Observations {
    // Natural draws may have gaps (e.g. additional draws between SKIPs).
    // Check whole batches from the first shuffle. The simulator then checks
    // each hand, including cards produced by effects.
    fn matches(&self, seed: u32) -> bool {
        if self.batches.len() == 1 {
            return true;
        }
        let mut state = self.jump.state(seed);
        let mut indices = std::array::from_fn::<_, 64, _>(|i| i);
        let order = &mut indices[..self.cards.len()];
        for i in (1..order.len()).rev() {
            let j = next_rand(&mut state, (i + 1) as u32) as usize;
            order.swap(i, j);
        }
        let mut natural = [0; 64];
        let mut n = 0;
        for &idx in order.iter() {
            if self.fixed[idx] == 0 {
                natural[n] = self.cards[idx];
                n += 1;
            }
        }
        let fixed = order.len() - n;
        let mut cursor = self.batches[0].len().saturating_sub(fixed);
        for hand in &self.batches[1..] {
            if cursor + hand.len() > n {
                // Crossing a reshuffle cannot disprove this seed.
                return true;
            }
            let Some(offset) = natural[cursor..n]
                .windows(hand.len())
                .position(|w| w == hand)
            else {
                return false;
            };
            cursor += offset + hand.len();
        }
        true
    }
}

fn main() {
    let args: Vec<_> = std::env::args().skip(1).collect();
    assert_eq!(args.len(), 7);
    let mut counts: [u8; 3] = values(&args[0]).try_into().unwrap();
    let turns = values::<u8>(&args[1]);
    let burn: u8 = args[2].parse().unwrap();
    let inputs = Observations {
        cards: values(&args[3]),
        fixed: values(&args[4]),
        batches: args[5].split(':').map(values).collect(),
        jump: opening::Jump::new(usize::from(burn)),
    };
    let threads: usize = args[6].parse().unwrap();
    assert!((1..=64).contains(&threads));
    let n = inputs.cards.len();
    assert!((1..=64).contains(&n) && inputs.fixed.len() == n);
    assert!(inputs.batches.iter().all(|h| !h.is_empty() && h.len() <= n));
    assert!(inputs.fixed.iter().all(|&b| b <= 1));
    let mut budget = counts;
    for &turn in &turns {
        let slot = &mut budget[usize::from(turn)];
        assert!(*slot > 0);
        *slot -= 1;
    }
    let first = usize::from(turns[0]);
    let total = counts.iter().map(|&v| u32::from(v)).sum();
    let left = counts[..first].iter().map(|&v| u32::from(v)).sum();
    let (lo, hi) = bucket_seed_range(total, left, left + u32::from(counts[first]));
    counts[first] -= 1;
    let first_hand = &inputs.batches[0];
    let scan = opening::OpeningScan::new(
        counts,
        &turns,
        &[burn],
        &inputs.cards,
        &vec![0; n],
        &inputs.fixed,
        first_hand,
        &vec![0; first_hand.len()],
    );

    let start = u64::from(lo);
    let end = u64::from(hi) + 1;
    let cursor = AtomicU64::new(start);
    let size = AtomicUsize::new(0);
    let hits = thread::scope(|scope| {
        let mut workers = Vec::new();
        for _ in 0..threads {
            workers.push(scope.spawn(|| {
                let mut raw = Vec::new();
                let mut verified = Vec::new();
                while size.load(Ordering::Relaxed) <= LIMIT {
                    let begin = cursor.fetch_add(CHUNK, Ordering::Relaxed);
                    if begin >= end {
                        break;
                    }
                    raw.clear();
                    scan.scan(begin, end.min(begin + CHUNK), &mut raw);
                    for &(seed, _) in &raw {
                        if inputs.matches(seed) {
                            if size.fetch_add(1, Ordering::Relaxed) >= LIMIT {
                                break;
                            }
                            verified.push(seed);
                        }
                    }
                }
                verified
            }));
        }
        workers
            .into_iter()
            .flat_map(|worker| worker.join().unwrap())
            .collect::<Vec<_>>()
    });
    if size.load(Ordering::Relaxed) > LIMIT {
        println!("overflow");
        return;
    }
    println!("complete {} {} {}", start, end, hits.len());
    for seed in hits {
        println!("{seed}");
    }
}
