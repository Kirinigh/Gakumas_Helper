"""Build an isolated, offline engine-bench tracker from the pinned local source zip."""

import os
import json
import shutil
import hashlib
import zipfile
import argparse
import tempfile
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
REVISION = "b9d8a91a6326a56b91e7497f2e20f805179469fa"
ARCHIVE = "9250eb5509777d4e0b4320f68f5157c8d3a3fd3c8a7edd30635ea42575658ab1"


def edit(path: Path, old: str, new: str) -> None:
    src = path.read_text(encoding="utf-8")
    if src.count(old) != 1:
        raise ValueError(f"unrecognized upstream context {path.name}: {old}")
    path.write_text(src.replace(old, new), encoding="utf-8", newline="\n")


def prepare(archive: Path, dest: Path, tower: Path | None) -> Path:
    with archive.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != ARCHIVE:
            raise ValueError(f"expected gakumas-engine v0.6.0 {REVISION}")
    dest.mkdir(parents=True, exist_ok=False)
    crates = ("crates/engine-bench/", "crates/engine-core/", "crates/engine-corpus/")
    with zipfile.ZipFile(archive) as package:
        for entry in package.infolist():
            rel = entry.filename
            if entry.is_dir() or not (rel.startswith(crates) or rel in ("Cargo.toml", "Cargo.lock", "LICENSE")):
                continue
            p = dest / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(package.read(entry))
    workspace = dest / "Cargo.toml"
    root = workspace.read_text(encoding="utf-8")
    edit(
        workspace,
        root[root.index("members =") : root.index("]\n", root.index("members =")) + 1],
        'members = ["crates/engine-core", "crates/engine-corpus", "crates/engine-bench"]',
    )
    # Do not build a hosted API client or CLI for the local replay job.
    engine = dest / "crates/engine-bench"
    edit(engine / "Cargo.toml", "ureq.workspace = true", "")
    src = engine / "src"
    edit(src / "lib.rs", "pub mod hosted;", "")
    edit(src / "lib.rs", "pub use hosted::{run_hosted_eval, HostedConfig, DEFAULT_BASE_URL};", "")
    if tower:
        subprocess.run(["git", "apply", "--no-index", str((tower / "tower.patch").resolve())], cwd=dest, check=True)
        shutil.copyfile(tower / "src/tower.rs", src / "tower.rs")
    return src


def bind(src: Path, tower: bool) -> None:
    """Add the local transport in a *copy*. Do not change the two source trees."""
    manifest = src.parent / "Cargo.toml"
    with manifest.open("a", encoding="utf-8", newline="\n") as stream:
        stream.write("\n[features]\ntower = []\n")
    (src / "bin").mkdir(exist_ok=True)
    shutil.copyfile(HERE / "main.rs", src / "bin/tracker.rs")
    shutil.copyfile(HERE / "tracker.rs", src / "seedlock/tracker.rs")
    shutil.copyfile(HERE / "scan_tests.rs", src / "seedlock/scan_tests.rs")
    edit(src / "seedlock.rs", "mod wire;", "mod wire;\npub mod tracker;")
    edit(src / "seedlock.rs", "mod tests;", "mod tests;\n#[cfg(test)]\nmod scan_tests;")
    edit(src / "seedlock/verify.rs", "    #[cfg(test)]\n    pub(crate) fn finish_probe_audit", "    pub(crate) fn finish_probe_audit")
    # Let the adapter use the upstream proof of ordinary top draws before
    # materializing the opening bank. A sample can supply a witness, never
    # exclude unvisited intervals. The full upstream scan still certifies.
    verify = src / "seedlock/verify.rs"
    edit(verify, "    fn proven_queue_strips(", "    pub(super) fn proven_queue_strips(")
    edit(
        verify,
        "        // Verify the opening deck queue matches our fast generator element-for-element!",
        """        // A tutor or extra draw at entry may coincide with the witness's
        // shuffled prefix. That does not prove the same for every candidate.
        if self.topup.is_none() && (opening.hand.len() != self.draw_cnt
            || board.deck_audit_flags() & (DECK_AUDIT_NONTOP | DECK_AUDIT_RNG
                | DECK_AUDIT_HAND_AFTER_DRAW | engine_core::DECK_AUDIT_DREW) != 0) {
            return Vec::new();
        }
        // Verify the opening deck queue matches our fast generator element-for-element!""",
    )
    edit(verify, "(end - start).div_ceil(8).min(24)", "(end - start).div_ceil(8).min(24).min(rayon::current_num_threads())")
    opening = src / "seedlock/opening.rs"
    # Keep the proven ordinary draws in the existing Hand kernel. Its ordered
    # prefix check and batched tail exclusion now need only one permutation.
    edit(
        opening,
        "        let filter = match &hand {",
        """        let filter = Self::hand_filter(&hand);
        Self { stages, first_variation, burns: burns.iter().map(|&n| (n, Jump::new(n as usize))).collect(), hand, filter }
    }

    pub(super) fn include_draws(&mut self, ids: &[u16], init: &[u8],
            strips: &[(usize, usize, [u16; 16])]) {
        let OpeningHand::Original(h) = &mut self.hand else { return };
        if h.deck_len != ids.len() ||
            super::scan::QueuePrefix::new(ids, init, h.draw, strips).is_none() { return; }
        // All Initial cards fit in the original draw. Only match ID on
        // subsequent ordinary cards: upgrades and copies are replay evidence.
        for &(_, len, ref names) in strips {
            for &want in &names[..len] {
                let mut mask = 0u64;
                for (i, &id) in ids.iter().enumerate() {
                    if init[i] == 0 && id == want { mask |= 1u64 << i; }
                }
                h.allowed[h.draw] = mask;
                h.impossible |= mask == 0;
                if mask.is_power_of_two() { h.cards[mask.trailing_zeros() as usize] |= MUST_REMAIN; }
                h.draw += 1;
            }
        }
        self.filter = Self::hand_filter(&self.hand);
    }

    fn hand_filter(hand: &OpeningHand) -> Option<TailFilter> {
        match hand {""",
    )
    edit(
        opening,
        "        };\n        Self { stages, first_variation, burns: burns.iter().map(|&n| (n, Jump::new(n as usize))).collect(), hand, filter }",
        "        }",
    )
    # Run the upstream judge with a replayed board rather than its built-in
    # synthetic benchmark opening. Its own step() owns Select handling.
    edit(
        src / "judge.rs",
        "    #[cfg(test)]\n    pub(crate) fn engine_ref",
        """    pub(crate) fn for_replay(engine: Engine, meta: ProblemRuntimeMeta) -> Self {
        Self { engine, meta, loadout: Value::Null, step_index: 0, pending: None }
    }

    pub(crate) fn awaiting_pick(&self) -> bool { self.pending.is_some() }

    pub(crate) fn engine_ref""",
    )
    # Match problem::parse_loadout_card: preserve the branch/count tuple in
    # addition to the compiled grow effects. ReplayFace compares both.
    edit(
        src / "policy.rs",
        '        "dynamicGrowEffectIds": dyn_grows,',
        '        "dynamicGrowEffectIds": dyn_grows,\n        "_benchCustomizes": custs,',
    )
    # The real host may only know a prefix. Null is not Vocal, and the
    # denominator is the remaining pool, not the number of observed entries.
    for name in ("problem.rs", "policy.rs"):
        edit(src / name, "match v.as_i64().unwrap_or(1) {", "match v.as_i64().unwrap_or(0) {\n                    0 => String::new(),")
    edit(
        src / "seedlock/opening.rs", "let rem = (targets.len() - i) as u32;", "let rem = remaining.iter().map(|&n| u32::from(n)).sum::<u32>();"
    )
    # These two StartPlay payouts only update concentration / the parameter
    # buff clock and the play allowance (engine-core sim/exec/effects.rs).
    # Preserve upstream checks for chained effects, mutations and searches.
    edit(
        src / "seedlock/opening.rs",
        '"ExamBuffConsumptionAdd" | "ExamLessonValueMultiple" | "ExamParameterBuff" => true,',
        '"ExamBuffConsumptionAdd" | "ExamLessonValueMultiple" | "ExamParameterBuff"\n'
        '                | "ExamLessonBuffDependParameterBuff" | "ExamPlayableValueAdd" => true,',
    )
    scan = src / "seedlock/scan.rs"
    # The normal scan can overflow even more severely than an expanded
    # opening when most of the first hand is fixed. Use the same all-or-none
    # limit; never turn a partial bank into a verified result.
    edit(
        src / "seedlock.rs",
        "    expanded_opening: bool,",
        "    expanded_opening: bool,\n    bounded_opening: bool,\n    bank_overflow: bool,",
    )
    edit(
        scan,
        "let count = self.expanded_opening.then(|| AtomicU64::new(",
        "let count = (self.expanded_opening || self.bounded_opening).then(|| AtomicU64::new(",
    )
    edit(
        scan,
        'eprintln!("  [seedlock] expanded opening exceeds candidate bank; retiring to public play");',
        "self.bank_overflow = true;",
    )
    edit(scan, "let chunk = if self.expanded_opening {", "let chunk = if count.is_some() {")
    edit(scan, "(end - first_block) / chunk + 1).min(24)", "(end - first_block) / chunk + 1).min(24).min(rayon::current_num_threads() as u64)")
    end = "            targets.push(b_idx);\n        }"
    edit(
        scan,
        end,
        end
        + """
        if let Some(value) = obs.pointer("/exam/_pool") {
            let Ok(counts) = serde_json::from_value::<[u8; 3]>(value.clone()) else {
                self.failed = true;
                return;
            };
            init_counts = counts;
            targets.truncate(types_arr.iter().take(slots).take_while(|v| !v.is_null()).count());
        }""",
    )
    # The hosted benchmark assumes positive i32. GKH/77 simulations include
    # upper-half u32 values, so scan the entire first-turn interval.
    body = scan.read_text(encoding="utf-8")
    edit(
        scan,
        body[body.index("        let (range_lo, mut range_hi)") : body.index("        let kernel = if self.expanded_opening")],
        "        let (range_lo, range_hi) = bucket_seed_range(slots as u32, b_lo, b_hi);\n",
    )
    if tower:
        edit(
            src / "lib.rs",
            "pub mod seedlock;",
            "pub mod seedlock;\nmod tower;\ntype Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;",
        )
        edit(
            scan,
            "use crate::problem::{build_loadout_template_engine, BenchMasterIndex};",
            "use crate::problem::BenchMasterIndex;\nuse super::tracker::tower_template as build_loadout_template_engine;",
        )
        edit(
            scan,
            "let mut burns: Vec<u8> = if self.online_hosted {",
            """let mut burns: Vec<u8> = if prod_id == "tower" {
            let Some(n) = loadout["npc_draws"].as_u64() else { self.failed = true; return; };
            vec![(slots + n as usize) as u8]
        } else if self.online_hosted {""",
        )
        # Opening rules are a property of the template, never the entire
        # build. Upstream standalone audition boards must remain valid too.
        core = src.parents[1] / "engine-core/src"
        # Stop a disposable engine at the actual deal, before support rolls
        # and StartPlay. An extra searched card is not part of this prefix.
        accessors = core / "sim/exec/accessors.rs"
        edit(
            accessors,
            "    fn fire_opening_entry(&mut self, tower: bool) -> FR {",
            """    fn fire_opening_entry(&mut self, tower: bool) -> FR {
        self.opening_until_deal(tower, None)
    }

    pub(crate) fn opening_until_deal(&mut self, tower: bool, probe: Option<&mut usize>) -> FR {""",
        )
        deal = "            let (hand, new_deck) = order.as_slice().split_at(count.min(deck_len));"
        edit(accessors, deal, deal + "\n            if let Some(n) = probe { *n = hand.len(); return Ok(()); }")
        edit(
            core / "wire.rs",
            "    pub fn is_initial_card(&self, c: C) -> R<bool> {",
            """    pub fn tower_opening_draw(&self) -> R<usize> {
        let mut probe = self.clone();
        probe.clear_deck_audit();
        let mut n = 0;
        probe.transition(WireSelectMode::Auto, |sim| sim.opening_until_deal(true, Some(&mut n)))?;
        if n == 0 || !probe.unsupported.is_empty() || probe.deck_audit_flags() != 0
            || probe.pools.deck != self.pools.deck {
            return Err("unproven tower deal".into());
        }
        for &c in &self.pools.deck {
            if probe.is_initial_card(c)? != self.is_initial_card(c)? {
                return Err("tower entry changed Initial cards".into());
            }
        }
        Ok(n)
    }

    pub fn is_initial_card(&self, c: C) -> R<bool> {""",
        )
        edit(core / "config.rs", "pub(crate) hosted_audition: bool,", "pub(crate) hosted_audition: bool,\n    pub gkh_tower_entry: bool,")
        edit(
            core / "config.rs",
            'hosted_audition: b(&opts["hostedAudition"]),',
            'hosted_audition: b(&opts["hostedAudition"]),\n            gkh_tower_entry: b(&opts["gkhTowerEntry"]),',
        )
        edit(
            core / "wire.rs",
            "e.execute_wire(selector, WireSim::fire_opening_audition_entry)",
            """if e.config.gkh_tower_entry {
        e.execute_wire(selector, WireSim::fire_opening_tower_entry)
    } else {
        e.execute_wire(selector, WireSim::fire_opening_audition_entry)
    }""",
        )
        edit(
            src / "seedlock.rs",
            "work.fire_opening_audition_entry().is_err()",
            """(if self.template.as_ref().is_some_and(|tpl| tpl.config.gkh_tower_entry) {
                        work.fire_opening_tower_entry()
                    } else { work.fire_opening_audition_entry() }).is_err()""",
        )
        edit(
            src / "seedlock/verify.rs",
            "sw.fire_opening_audition_entry().is_ok()",
            """(if use_tpl.config.gkh_tower_entry {
                                sw.fire_opening_tower_entry()
                            } else { sw.fire_opening_audition_entry() }).is_ok()""",
        )


def pack_hif_master(master, worker: Path, output: Path) -> None:
    """Reuse the tower worker's table list and packer, excluding tower-only timer rewrites."""
    if output.exists():
        raise FileExistsError(output)
    if master.cat.info.get("commit") != "928da0de728506cac1e90deeffd4e0f9aa56fa27":
        raise ValueError("unexpected master")
    tables = json.loads(subprocess.check_output([str(worker), "tables"]))
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as scratch:
        for name in tables["required"] + tables["optional"]:
            rows = master.rows(name)
            if not rows:
                if name in tables["required"]:
                    raise ValueError(f"missing required table {name}")
                continue
            data = json.dumps(rows, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
            (Path(scratch) / f"{name}.json").write_text(data, encoding="utf-8")
        subprocess.run([str(worker), "pack", scratch, str(output)], check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--tower", type=Path, help="0.6.0 tools/idol_road/engine directory")
    args = parser.parse_args()
    src = prepare(args.source, args.out, args.tower)
    bind(src, bool(args.tower))
    cmd = ["cargo", "build", "--offline", "--release", "-p", "engine-bench", "--bin", "tracker"]
    if args.tower:
        cmd.extend(["--features", "tower"])
    target = Path(os.environ.get("CARGO_TARGET_DIR", args.out / "target")).resolve()
    subprocess.run([*cmd, "--target-dir", str(target)], check=True, cwd=args.out)
    suffix = ".exe" if os.name == "nt" else ""
    profile = "tower" if args.tower else "hif"
    dest = args.out / f"tracker-{profile}{suffix}"
    shutil.copy2(target / "release" / f"tracker{suffix}", dest)
    print(dest)


if __name__ == "__main__":
    main()
