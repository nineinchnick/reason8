const assert = require("node:assert/strict");
const { execFileSync } = require("node:child_process");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");
const test = require("node:test");
const vm = require("node:vm");
const { gunzipSync } = require("node:zlib");

const project = (x, z) => ({ x, y: z });
const map = { commands: { 10: "MOVE" }, el: () => ({ getContext: () => ({}) }) };
vm.runInNewContext(fs.readFileSync(path.join(__dirname, "map.js"), "utf8"), map);

test("radar alone never identifies the building and memory never moves a hidden scout", () => {
  const vision = [{ fromTick: 10, toTick: 20, sense: "radar" }];
  const evidence = { memory: { building: 7 }, forget: {} };
  assert.equal(map.contactAt({ key: "building", vision }, 10, evidence).sense, "radar");
  assert.equal(map.contactAt({ key: "building", vision }, 20, evidence).lastSeen, 7);
  assert.equal(
    map.contactAt({ key: "building", mobile: true, vision }, 20, evidence).sense,
    "unknown",
  );
});

test("hidden losses stay in memory until the team sees the square again", () => {
  const unit = { key: "tower", gone: 20, vision: [{ fromTick: 10, toTick: 15, sense: "los" }] };
  const evidence = { memory: {}, forget: { tower: 30 } };
  assert.equal(map.contactAt(unit, 20, evidence).lastSeen, 14);
  assert.equal(map.contactAt(unit, 29, evidence).sense, "memory");
  assert.equal(map.contactAt(unit, 30, evidence), null);
  assert.equal(map.contactAt(unit, 20, null), null);
});

test("inserts and uncertain queue tails never imply a direct path", () => {
  const unit = { x: 10, y: 20 };
  const tails = new Map();
  const move = { key: "scout", x: 12, z: 14, queued: true };
  const origin = (order) => map.moveOrigin(order, tails, unit, project);
  assert.equal(origin({ ...move, queue: [{ command: 20, params: [42] }] }), null);
  assert.equal(origin({ ...move, inserted: true }), null);
  assert.equal(origin(move), null);
  assert.equal(origin({ ...move, queued: false }), unit);
  assert.deepEqual(origin(move), { x: 12, y: 14 });
});

test(
  "original orders in the two saved scout clips",
  {
    skip: !process.env.REASON8_DATA_DIR && "Set REASON8_DATA_DIR to the saved validation cache",
  },
  (t) => {
    const directory = fs.mkdtempSync(path.join(os.tmpdir(), "mission-review-"));
    t.after(() => fs.rmSync(directory, { recursive: true }));
    const file = path.join(directory, "scouts.html");
    execFileSync(
      "uv",
      [
        "run",
        "python",
        "-m",
        "tools.mission_review",
        file,
        "--random",
        "0",
        "--clip",
        "10272391:8:130:265",
        "--clip",
        "9973535:2:50:135",
      ],
      { cwd: path.resolve(__dirname, "../..") },
    );
    const html = fs.readFileSync(file, "utf8");
    const encoded = html.split('type="application/octet-stream">')[1].split("</script>")[0];
    const { clips, originals } = JSON.parse(gunzipSync(Buffer.from(encoded, "base64")));
    const [glitters, isthmus] = originals;
    function contact(index, key, frame) {
      const unit = clips[index].roster.find((u) => u.key === key);
      unit.vision = clips[index].vision.filter((v) => v.key === key);
      return map.contactAt(unit, frame - 1, originals[index]);
    }

    const departure = glitters.frames.find((f) => f.frame === 4054);
    assert.deepEqual(departure.units, ["21328@2844", "29148@3342", "7387@3088"]);
    assert.deepEqual(
      departure.units.map((key) => glitters.starts[key].source),
      ["unknown", "factory", "factory"],
    );
    for (const key of departure.units) {
      const { path } = clips[0].tracks.find((track) => track.key === key);
      assert.ok(
        path.find(([frame]) => frame === 4200)[2] > path.find(([frame]) => frame === 4050)[2],
      );
    }
    assert.equal(contact(0, "31661@4372", 7328).sense, "unknown");
    assert.equal(contact(0, "31661@4372", 7343).sense, "unknown");
    assert.equal(contact(0, "31661@4372", 7344).sense, "los");
    assert.equal(contact(0, "31661@4372", 7347).sense, "los");

    const orders = (frame) => isthmus.frames.find((f) => f.frame === frame).orders;
    const party = isthmus.frames.find((f) => f.frame === 3024).units;
    const early = isthmus.frames.flatMap(({ frame, orders }) =>
      orders
        .filter(
          (o) =>
            party.includes(o.key) && clips[1].roster.find((u) => u.key === o.key).ready >= frame,
        )
        .map((o) => [frame, o.key, o.queue]),
    );
    assert.deepEqual(early, [
      [1894, "29206@1767", null],
      [1899, "29206@1767", null],
      [2038, "6080@1993", null],
    ]);
    assert.equal(party.filter((key) => isthmus.starts[key].source === "factory").length, 2);
    const direct = party.map((key) => isthmus.starts[key]).filter((s) => s.source === "direct");
    assert.deepEqual(
      direct.map((s) => [s.frame, s.destination.params]),
      [
        [1899, [5558, 29, 6741]],
        [2038, [6292, 20, 5877]],
      ],
    );
    assert.equal(contact(1, "352@466", 3024).sense, "memory");
    assert.equal(contact(1, "352@466", 3024).lastSeen, 2505);
    assert.deepEqual(orders(3024)[0].selection, [6080, 3490, 31637, 29206]);
    assert.deepEqual(
      orders(3049).map((o) => [o.key, Math.round(o.x), Math.round(o.z)]),
      [
        ["6080@1993", 5193, 6841],
        ["3490@2427", 5097, 6758],
        ["31637@1544", 5116, 6797],
        ["29206@1767", 5153, 6821],
      ],
    );
    assert.deepEqual(
      orders(3621).map((o) => [o.seq, o.command, o.queued, o.prior]),
      [
        [2413, "MOVE", false, 3613],
        [2414, "MOVE", true, 3613],
      ],
    );
    const [waypoint] = orders(3672);
    const origin = map.moveOrigin(waypoint, new Map(), { x: 0, y: 0 }, project);
    assert.deepEqual(origin, { x: 6489, y: 5365 });
    assert.equal(contact(1, "21817@3210", 3901).lastSeen, 3649);
    assert.equal(contact(1, "352@466", 3490), null);
    assert.deepEqual(isthmus.allyKills, [
      { frame: 3488, id: 352, name: "cormex", killer: 27149, ally: 1 },
    ]);
  },
);
