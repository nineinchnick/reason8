const assert = require("node:assert/strict");
const test = require("node:test");
const vm = require("node:vm");
const fs = require("node:fs");
const path = require("node:path");
const scoring = {};
vm.runInNewContext(fs.readFileSync(path.join(__dirname, "scores.js"), "utf8"), scoring);

const raid = { kind: "Raid", units: ["1@0"], start: 30, end: 90, note: "first two extractors" };
const clip = {
  sample: "random",
  start: 0,
  end: 120,
  team: 0,
  roster: [{ key: "1@0", side: "own", born: 0, gone: 121 }],
  guesses: [raid, { ...raid, start: 60 }],
};
const review = { state: "locked", missions: [raid, { ...raid, kind: "Scout" }], pairs: [0, -1] };

test("a second order on the same mission can be a false alarm and a different job a miss", () => {
  scoring.checkReviews([clip], [review]);
  const { rows } = scoring.tally([clip], [review], "random");
  assert.equal(rows.get("Raid").matched, 1);
  assert.equal(rows.get("Raid").falseAlarms, 1);
  assert.equal(rows.get("Scout").missed, 1);
  assert.throws(() => scoring.checkReviews([clip], [{ ...review, pairs: [0, 0] }]), /pairing/);
});

test("sharing a mission name alone never makes a match", () => {
  for (const change of [{ units: ["2@0"] }, { start: 91, end: 120 }, { kind: "Scout" }]) {
    assert.equal(scoring.canPair(raid, { ...raid, ...change }), false);
  }
});

test("quiet gameplay is scorable, selected and incomplete reviews stay separate", () => {
  const clips = [{ ...clip, guesses: [] }, clip, clip, { ...clip, sample: "selected" }, clip];
  const reviews = [
    { state: "locked", missions: [], pairs: [] },
    { ...review, pairs: [null, -1] },
    { state: "uncertain", missions: [], pairs: [] },
    review,
    { state: "blind", missions: [], pairs: [] },
  ];
  scoring.checkReviews(clips, reviews);
  const result = scoring.tally(clips, reviews, "random");
  assert.equal(result.total, 4);
  assert.equal(result.scored, 1);
  assert.equal(result.uncertain, 1);
  assert.equal(result.rows.size, 0);
  assert.equal(scoring.tally(clips, reviews, "selected").rows.get("Raid").matched, 1);
});

test("an empty reference still counts detector false alarms", () => {
  const result = scoring.tally(
    [clip],
    [{ state: "locked", missions: [], pairs: [-1, -1] }],
    "random",
  );
  assert.equal(result.rows.get("Raid").falseAlarms, 2);
});
