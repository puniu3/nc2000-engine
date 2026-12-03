// Browser worker globals for Node. All module and WASM bytes must come from
// the staged Pages artifact. Any attempt to fetch from the network fails.
import { parentPort, workerData } from "node:worker_threads";
import { readFile } from "node:fs/promises";

globalThis.self = globalThis;
globalThis.postMessage = message => parentPort.postMessage(message);
globalThis.fetch = async resource => {
  const url = new URL(resource);
  if (url.protocol !== "file:") throw new Error(`Unexpected worker fetch: ${url.href}`);
  return new Response(await readFile(url), { headers: { "Content-Type": "application/wasm" } });
};
await import(workerData);
parentPort.on("message", data => self.onmessage({ data }));
