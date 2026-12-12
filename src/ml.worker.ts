// localml's one transformers.js worker: every task lives in this file, so an app bundles
// transformers.js once. The spawner (ml-worker.ts) names the task through the Worker's name.
import { handleGenerate } from "./generate-task";
import { handleTranslate } from "./translate-task";
import { handleTranscribe } from "./transcribe-task";
import { onMessage, post } from "./worker-common";

const handlers: Record<string, (e: MessageEvent) => Promise<void>> = {
  generate: handleGenerate,
  translate: handleTranslate,
  transcribe: handleTranscribe,
};
const task = (self as unknown as { name: string }).name;
const handler = handlers[task];
onMessage(handler ?? (() => post({ type: "error", message: `unknown localml task: ${task}` })));
