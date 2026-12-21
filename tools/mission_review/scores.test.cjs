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

const outcomes = {};
vm.runInNewContext(fs.readFileSync(path.join(__dirname, "milestones.js"), "utf8"), outcomes);

test("strikes retain their full interval while jumps and comparisons stay inside the clip", () => {
  const match = outcomes.milestoneContext({ start: 5747, end: 7628 }, { start: 6000, end: 7500 });
  assert.equal(match.start, 6000);
  assert.equal(match.end, 7500);
  assert.equal(match.before, 253);
  assert.equal(match.after, 128);
  assert.equal(match.overlap({ start: 5900, end: 5999 }), false);
  assert.equal(match.overlap({ start: 7501, end: 7630 }), false);
  assert.equal(match.overlap({ start: 6000, end: 6000 }), true);
  assert.equal(match.overlap({ start: 7499, end: 7500 }), true);
});

test("a point event overlaps an ongoing job, not the next order", () => {
  const mark = outcomes.milestoneContext({ start: 42, end: 42 }, { start: 0, end: 90 });
  assert.equal(mark.overlap({ start: 20, end: 60 }), true);
  assert.equal(mark.overlap({ start: 43, end: 60 }), false);
});

test("an uncertain or blind clip exposes no milestone panel, even after a locked one", () => {
  const panel = {
    hidden: false,
    textContent: "previous strike",
    replaceChildren() {
      this.textContent = "";
    },
  };
  outcomes.el = () => panel;
  for (const state of ["blind", "uncertain"]) {
    outcomes.review = { state };
    outcomes.renderMilestones();
    assert.equal(panel.hidden, true);
    assert.equal(panel.textContent, "");
  }
});

test("a click or a touching boundary cannot earn a match for the whole raid", () => {
  const click = { ...raid, start: 60, end: 60 };
  assert.equal(scoring.canPair(click, raid), false);
  assert.equal(scoring.canPair({ ...raid, start: 90, end: 100 }, raid), false);
  assert.equal(scoring.canPair(click, click), true);
  assert.equal(scoring.canPair({ ...raid, start: 89, end: 100 }, raid), true);
  assert.throws(
    () => scoring.checkReviews([{ ...clip, guesses: [click] }], [{ ...review, pairs: [0] }]),
    /pairing/,
  );
});

test("split candidates stay visible regardless of pairing and show timing and unit errors", () => {
  const mission = { ...raid, units: ["1@0", "2@0"] };
  const guesses = [
    { ...raid, start: 15, end: 75, units: ["1@0", "3@0"] },
    { ...raid, start: 60, end: 60 },
    { ...raid, kind: "Scout" },
    { ...raid, units: ["4@0"] },
  ];
  const comparisons = scoring.compareMissions(guesses, mission);
  assert.equal(comparisons.length, 2);
  assert.deepEqual(
    { ...comparisons[0] },
    {
      index: 0,
      startDelta: -15,
      endDelta: -15,
      timeOverlap: 45 / 75,
      shared: 1,
      extra: 1,
      missing: 1,
    },
  );
  assert.equal(comparisons[1].timeOverlap, 0);
  assert.equal(scoring.compareMissions([raid], raid)[0].timeOverlap, 1);
});

test("a split needs unique time inside the mark and applies only to raids", () => {
  const parts = [
    [60, 110],
    [10, 52],
    [40, 75],
  ].map(([start, end]) => ({ ...raid, start, end }));
  const paired = { ...review, pairs: [0, 0, 0] };
  scoring.checkReviews([{ ...clip, guesses: parts }], [paired]);
  const covered = [parts[0], { ...parts[1], end: 60 }, parts[2]];
  assert.throws(() => scoring.checkReviews([{ ...clip, guesses: covered }], [paired]), /pairing/);
  const scout = parts.map((p) => ({ ...p, kind: "Scout" }));
  assert.equal(scoring.canAssignGuess(scout, { ...review, pairs: [1, null, null] }, 1, 1), false);
  assert.equal(scoring.canAssignGuess([raid, raid], review, 1, 0), false);
});
