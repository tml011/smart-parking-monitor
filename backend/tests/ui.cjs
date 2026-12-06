const { JSDOM } = require("jsdom");
const fs = require("node:fs");
const assert = require("node:assert/strict");
const path = require("node:path");
const root = path.resolve(__dirname, "../static");
const dom = new JSDOM(fs.readFileSync(path.join(root, "index.html"), "utf8"), {
  runScripts: "outside-only",
  url: "http://localhost/",
});
const w = dom.window,
  d = w.document;
const clone = (v) => JSON.parse(JSON.stringify(v));
let cfg = {
  schema_version: "1.0",
  camera_id: "cam-01",
  reference_frame: { width: 1280, height: 720, image: null },
  zones: [
    {
      id: "P-001",
      name: "Место",
      type: "parking",
      polygon: [
        [0, 0],
        [300, 0],
        [300, 300],
        [0, 300],
      ],
      anchor: "bottom_center",
      min_overlap: 0.1,
      max_duration_sec: 120,
      allowed_classes: [],
      enabled: true,
    },
  ],
};
let rev = 1,
  saved = null,
  exported = false;
let event = {
  event_id: "test-1",
  zone_id: "P-001",
  type: "overstay",
  track_id: 42,
  class_name: "car",
  confidence: 0.9,
  duration_sec: 120,
  detected_at: "2026-12-06T12:00:00Z",
  started_at: "2026-12-06T11:58:00Z",
  status: "new",
};
let occ = null;
const state = () => ({
  config: clone(cfg),
  revision: rev,
  occupancy: clone(occ),
  heartbeat: null,
});
w.structuredClone = clone;
w.setInterval = () => 0;
w.confirm = () => true;
w.URL.createObjectURL = () => {
  exported = true;
  return "blob:demo";
};
w.URL.revokeObjectURL = () => {};
w.HTMLAnchorElement.prototype.click = function () {};
w.HTMLDialogElement.prototype.showModal = function () {
  this.open = true;
};
w.HTMLDialogElement.prototype.close = function () {
  this.open = false;
};
const noop = () => {};
w.HTMLCanvasElement.prototype.getContext = () =>
  new Proxy(
    { measureText: () => ({ width: 30 }) },
    {
      get: (target, p) => target[p] || noop,
      set: (t, p, v) => ((t[p] = v), true),
    },
  );
let scale = 0.5;
w.HTMLCanvasElement.prototype.getBoundingClientRect = () => ({
  left: 0,
  top: 0,
  width: 1280 * scale,
  height: 720 * scale,
});
w.HTMLCanvasElement.prototype.setPointerCapture = noop;
let ws;
w.WebSocket = class {
  constructor() {
    ws = this;
    setImmediate(() => this.onopen?.());
  }
  close() {}
};
w.fetch = async (url, options = {}) => {
  let data;
  if (url === "/api/v1/state") data = state();
  else if (url === "/api/v1/config" && options.method === "PUT") {
    cfg = JSON.parse(options.body);
    saved = clone(cfg);
    rev++;
    data = clone(cfg);
  } else if (url.startsWith("/api/v1/events?"))
    data = { items: [clone(event)], total: 1 };
  else if (url === "/api/v1/events/test-1") {
    if (options.method === "PATCH")
      event.status = JSON.parse(options.body).status;
    data = clone(event);
  } else throw Error("Unexpected request " + url);
  return { ok: true, json: async () => data };
};
const by = (id) => d.getElementById(id);
const click = (id) => by(id).click();
const flush = async () => {
  for (let i = 0; i < 5; i++) await new Promise(setImmediate);
};
function pointer(type, x, y) {
  by("editCanvas")["on" + type]({
    clientX: x * scale,
    clientY: y * scale,
    pointerId: 1,
  });
}
(async () => {
  w.eval(fs.readFileSync(path.join(root, "app.js"), "utf8"));
  await flush();
  assert.match(by("wsState").textContent, /Онлайн/);
  assert.equal(by("free").textContent, "—");
  occ = {
    timestamp: new Date().toISOString(),
    received_at: new Date().toISOString(),
    zones: [{ zone_id: "P-001", status: "violation", track_ids: [42] }],
  };
  ws.onmessage({ data: JSON.stringify({ type: "occupancy", data: occ }) });
  await flush();
  assert.equal(by("occupied").textContent, "1");
  assert.equal(by("violations").textContent, "1");
  by("events").querySelector("button").click();
  await flush();
  assert.ok(by("eventDialog").open);
  click("confirmEvent");
  await flush();
  assert.equal(event.status, "confirmed");
  assert.ok(by("confirmEvent").disabled);
  click("closeDialog");
  d.querySelector("[data-tab=editor]").click();
  assert.equal(by("editor").hidden, false);
  click("newZone");
  for (const [x, y] of [
    [50, 640],
    [200, 640],
    [200, 700],
    [50, 700],
  ])
    pointer("pointerdown", x, y);
  click("finishZone");
  by("zoneName").value = "UI zone";
  // Save must apply form fields without requiring a second submit.
  click("save");
  await flush();
  assert.ok(saved, by("notice").textContent);
  assert.equal(saved.zones.length, 2);
  assert.equal(saved.zones[1].name, "UI zone");
  assert.deepEqual(saved.zones[1].polygon, [
    [50, 640],
    [200, 640],
    [200, 700],
    [50, 700],
  ]);
  by("zoneSelect").value = "1";
  by("zoneSelect").dispatchEvent(new w.Event("change"));
  scale = 0.25;
  pointer("pointerdown", 50, 640);
  pointer("pointermove", 70, 620);
  pointer("pointerup", 70, 620);
  click("save");
  await flush();
  assert.deepEqual(saved.zones[1].polygon[0], [70, 620]);
  click("export");
  assert.ok(exported);
  // A remote config update must preserve a dirty local draft and its revision.
  click("newZone");
  ws.onmessage({
    data: JSON.stringify({
      type: "config",
      data: { ...clone(cfg), zones: [] },
      revision: 99,
    }),
  });
  await flush();
  assert.match(by("notice").textContent, /Конфигурация на сервере изменилась/);
  console.log(
    "UI logic checks passed: WebSocket counters, review, polygon creation, save properties, scaled vertex drag, export, draft conflict. Canvas rendering mocked; no visual acceptance claimed.",
  );
  dom.window.close();
})().catch((e) => {
  console.error(e);
  dom.window.close();
  process.exitCode = 1;
});
