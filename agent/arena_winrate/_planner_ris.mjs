// A what-if calculation can have just one slot. Dispatch real jobs to the bundled
// runner's worker branch, without filling other stages with fictional members.
import { readFileSync } from "node:fs";
import { availableParallelism } from "node:os";
import { Worker } from "node:worker_threads";

const runner = process.argv[2];
const request = JSON.parse(readFileSync(0, "utf8"));
const count = Math.min(8, Math.max(1, Math.floor(availableParallelism() / 2)));
const batches = Array.from({ length: count }, () => []);
let next = 0;
for (const [id, job] of request.jobs.entries()) {
  for (let offset = 0; offset < request.samples; offset += 250) {
    batches[next++ % count].push({
      job_id: id, loadout: job.loadout, base_seed: request.seed, seed_stream: job.stream,
      chunk_index: offset, start_index: offset, simulations: Math.min(250, request.samples - offset),
    });
  }
}
function dispatch(jobs) {
  return new Promise((resolve, reject) => {
    const worker = new Worker(runner, { workerData: jobs });
    worker.once("error", reject);
    worker.once("message", resolve);
    worker.once("exit", () => reject(new Error("RIS did not return its scores")));
  });
}
const parts = await Promise.all(batches.filter(b => b.length).map(dispatch));
const scores = request.jobs.map(() => []);
for (const result of parts.flat().sort((a, b) => a.chunk_index - b.chunk_index)) {
  const target = scores[result.job_id];
  if (target.length !== result.chunk_index) throw new Error("Unexpected RIS score offset");
  target.push(...result.scores);
}
process.stdout.write(JSON.stringify(scores));
