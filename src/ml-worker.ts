// Spawns localml's transformers.js worker for one task. Keep this the only `new URL` to
// ml.worker.ts, so a bundler emits that worker once for every task.
export type MlTask = "generate" | "translate" | "transcribe";

export function mlWorker(task: MlTask): Worker {
  return new Worker(new URL("./ml.worker.ts", import.meta.url), { type: "module", name: task });
}
