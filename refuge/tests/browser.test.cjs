const { test } = require("node:test");
const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const read = name => readFileSync(path.resolve(__dirname, "..", name), "utf8");

function backend() {
  const workers = [];
  class Worker {
    constructor() {
      this.requests = [];
      workers.push(this);
    }
    postMessage(message) { this.requests.push(message); }
    terminate() { this.terminated = true; }
    reply(type, response) {
      const request = this.requests.findLast(req => req.type === type);
      assert.ok(request, `no ${type} request`);
      this.onmessage({ data: { id: request.id, ...response } });
    }
  }
  const browser = vm.createContext({ Worker, setTimeout, clearTimeout });
  vm.runInContext(read("wasm-backend.js"), browser);
  const api = browser.RefugeBackend;
  const ready = {
    ok: true,
    result: {
      ok: true,
      schemaVersion: api.EXPECTED_SCHEMA_VERSION,
      workerSchemaVersion: api.EXPECTED_SCHEMA_VERSION,
      policyEpoch: "policy-v13",
      castlePolicyEpoch: "castle-policy-v13",
      battleAdaptiveCap: 243000,
      previewIters: 720000,
    },
  };
  return { workers, ready, api };
}

test("a cached incompatible WASM schema can be retried", async () => {
  const { api, ready, workers } = backend();
  const first = api.warmup();
  workers[0].reply("warmup", { ok: true, result: { ok: true, schemaVersion: -1 } });
  assert.equal((await first).code, "SCHEMA_MISMATCH");
  const second = api.retryWarmup();
  workers[1].reply("warmup", ready);
  assert.equal((await second).mode, "wasm");
});

test("a matching schema cannot mask a missing or stale v13 match setting", async () => {
  for (const [field, stale] of [
    ["policyEpoch", "policy-v14"], ["castlePolicyEpoch", "castle-policy-v14"],
    ["battleAdaptiveCap", 1000000], ["previewIters", 1500000],
  ]) {
    for (const value of [undefined, stale]) {
      const { api, ready, workers } = backend();
      const result = { ...ready.result, [field]: value };
      if (value === undefined) delete result[field];
      const first = api.warmup();
      workers[0].reply("warmup", { ok: true, result });
      assert.equal((await first).code, "SCHEMA_MISMATCH", `${field}=${value}`);
      assert.equal(api.getStatus().mode, "error");
      assert.ok(workers[0].terminated);
      const retry = api.retryWarmup();
      workers[1].reply("warmup", ready);
      assert.equal((await retry).mode, "wasm");
    }
  }
});

test("retry during warmup cannot be cancelled by the superseded worker", async () => {
  const { api, ready, workers } = backend();
  const first = api.warmup();
  const second = api.retryWarmup();
  // Let the first generation process its cancellation before the new worker replies.
  await first;
  workers[1].reply("warmup", ready);
  assert.equal((await second).mode, "wasm", "the replacement worker was ready");
  assert.ok(!workers[1].terminated);
});

test("fatal match reply removes the ready status", async () => {
  const { api, ready, workers } = backend();
  const first = api.warmup();
  workers[0].reply("warmup", ready);
  await first;
  const creation = api.createMatch("AlphaRed", "Trainer", require("../data.js").rentals[0].mons);
  await new Promise(resolve => setImmediate(resolve));
  workers[0].reply("newMatch", { ok: false, fatal: true, error: "out of memory" });
  await assert.rejects(creation, { fatal: true, code: "WASM_FATAL" });
  assert.ok(workers[0].terminated);
  assert.equal(api.getStatus().mode, "error");
});

// Drive the shipped classic scripts in parser order. The test host implements
// just the DOM events and controls used for boot, entry, and file import.
function loadPage(rawParties) {
  const nodes = new Map();
  const writes = [];
  function control() {
    const handlers = new Map();
    return {
      addEventListener: (name, fn) => handlers.set(name, fn),
      fire(name) { return handlers.get(name)({ preventDefault() {}, target: this }); },
      querySelectorAll: () => [],
    };
  }
  const root = control();
  Object.defineProperty(root, "innerHTML", {
    get: () => writes.at(-1),
    set(html) {
      writes.push(html);
      nodes.clear();
      for (const [, id] of html.matchAll(/\bid="([^"]+)"/g)) nodes.set(id, control());
    },
  });
  const document = Object.assign(control(), {
    readyState: "loading", getElementById: id => id === "castle-root" ? root : nodes.get(id),
  });
  const key = "nc2000_refuge_parties_v1";
  const store = new Map([[key, rawParties]]);
  class Worker {
    postMessage({ id }) {
      queueMicrotask(() => this.onmessage({ data: {
        id, ok: true, result: {
          ok: true,
          schemaVersion: browser.RefugeBackend.EXPECTED_SCHEMA_VERSION,
          workerSchemaVersion: browser.RefugeBackend.EXPECTED_SCHEMA_VERSION,
          policyEpoch: "policy-v13",
          castlePolicyEpoch: "castle-policy-v13",
          battleAdaptiveCap: 243000,
          previewIters: 720000,
        },
      } }));
    }
  }
  const browser = vm.createContext({
    document, location: { protocol: "https:" }, Worker, setTimeout, clearTimeout, TextDecoder,
    localStorage: {
      getItem: k => store.get(k) ?? null,
      setItem: (k, v) => store.set(k, v), removeItem: k => store.delete(k),
    },
  });
  browser.window = browser;
  for (const [, attrs, body] of read("index.html").matchAll(/<script\b([^>]*)>([\s\S]*?)<\/script>/gi)) {
    const src = attrs.match(/\bsrc="([^"]+)"/i)?.[1];
    vm.runInContext(src ? read(src) : body, browser, { filename: src || "index.html" });
  }
  document.readyState = "interactive";
  document.fire("DOMContentLoaded");
  return { browser, nodes, writes, store };
}

test("normally loaded scripts do not display a boot failure while waiting for DOMContentLoaded", async () => {
  const { browser, writes } = loadPage("[]");
  assert.equal((await browser.RefugeBackend.warmup()).mode, "wasm");
  assert.equal(browser.__REFUGE_BOOTED__, true);
  assert.deepEqual(writes.filter(html => html.includes("ERROR!")), []);
});

async function importFile(page, html) {
  const { browser, nodes } = page;
  await browser.RefugeBackend.warmup();
  const entry = nodes.get("form-entry");
  entry.elements = { NAME: { value: "Trainer" } };
  entry.fire("submit");
  nodes.get("lnk-import").fire("click");
  const file = Buffer.from(html);
  nodes.get("file-saved-html").files = [{
    name: "party.html", size: file.length,
    arrayBuffer: async () => file.buffer.slice(file.byteOffset, file.byteOffset + file.byteLength),
  }];
  await nodes.get("form-import-html").fire("submit");
}

test("importing a party preserves previously unreadable storage until explicit cleanup", async () => {
  const raw = '["1_x_25_50'; // interrupted write: entire JSON value is unreadable
  const page = loadPage(raw);
  const { browser, writes, store } = page;
  const pd0 = browser.RefugePd0;
  const data = browser.REFUGE_DATA;
  await importFile(page, pd0.buildSavedHtml(data.rentals[0].mons, pd0.buildVocab(data)));
  assert.ok(writes.some(html => html.includes("破損")), "the page must detect the damaged value");
  // A refusal to overwrite, or retaining the original value alongside the new
  // entry, both preserve the bytes for later recovery.
  assert.ok([...store.values()].some(value => value === raw || value.includes(JSON.stringify(raw))),
    "original bytes were discarded");
});

test("wait2 import does not report success after silently dropping a damaged numbered slot", async () => {
  const page = loadPage("[]");
  const data = page.browser.REFUGE_DATA;
  const pd0 = page.browser.RefugePd0;
  const token = pd0.encodePd0(data.rentals[0].mons, pd0.buildVocab(data));
  const badPrefix = token.replace(/^1_x_/, "2_x_");
  await importFile(page, `<input name="PD" value="0,${token},1,${badPrefix},">`);
  assert.equal(page.store.get("nc2000_refuge_parties_v1"), "[]",
    "the import wrote a partial file without warning about slot 1");
});
