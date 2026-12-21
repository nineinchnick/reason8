const assert = require("node:assert/strict");
const test = require("node:test");
const { gzipSync } = require("node:zlib");
const { scoreRaids } = require("./scores_raids.cjs");

const raid = { kind: "Raid", start: 20, end: 90, units: ["a", "b"], note: "" };
const guess = { ...raid, start: 10, end: 85, units: ["a", "c"] };
const clip = {
  sample: "random",
  start: 0,
  end: 100,
  guesses: [guess],
  roster: ["a", "b", "c"].map((key) => ({ key, side: "own", born: 0, gone: 101 })),
};
const locked = { state: "locked", missions: [raid], pairs: [] };
const uncertain = { state: "uncertain", missions: [], pairs: [] };

function compare(clips, original, reviews) {
  const payload = gzipSync(JSON.stringify({ clips, fps: 30 })).toString("base64");
  const html = `<script id="data">${payload}</script>const referenceId = "a"; const bundleId = "b";`;
  const blind = {
    referenceId: "a",
    reviews: original,
    windows: clips.map(() => ({ guesses: [] })),
  };
  const paired = {
    referenceId: "a",
    bundleId: "b",
    reviews,
    windows: clips.map((c, i) => ({ guesses: reviews[i].state === "locked" ? c.guesses : [] })),
  };
  return scoreRaids(html, blind, paired);
}

test("only human pairings count, including an explicit rejection despite overlap", () => {
  const report = compare(
    [clip, clip, clip],
    [locked, locked, uncertain],
    [{ ...locked, pairs: [0] }, { ...locked, pairs: [-1] }, uncertain],
  );
  assert.deepEqual(report, {
    total: 3,
    scored: 2,
    uncertainClips: [3],
    matched: 1,
    confirmed: 1,
    suggested: 2,
    reviewed: 2,
    falseAlarms: 1,
    missed: 1,
    precision: 0.5,
    recall: 0.5,
    meetsExecutionPrecision: false,
    meetsGeneralRates: false,
    fps: 30,
    errors: [
      {
        clip: 1,
        suggestion: 1,
        mission: 1,
        startFrames: -10,
        endFrames: -5,
        missing: ["b"],
        extra: ["c"],
      },
    ],
  });
});

test("incomplete or changed reviews cannot satisfy the gate", () => {
  assert.throws(() => compare([clip], [locked], [{ ...locked, pairs: [null] }]), /Finish/);
  assert.throws(
    () => compare([clip], [locked], [{ ...locked, missions: [], pairs: [-1] }]),
    /Changed/,
  );
  const report = compare([{ ...clip, guesses: [] }], [locked], [locked]);
  assert.equal(report.precision, null);
  assert.equal(report.recall, 0);
  assert.equal(report.meetsExecutionPrecision, null);
  assert.equal(report.meetsGeneralRates, null);
});

test("missed raids affect the launch decision but do not invalidate execution examples", () => {
  const run = (hits, extras, misses) => {
    const blank = { ...locked, missions: [] };
    const original = [...Array(hits + misses).fill(locked), ...Array(extras).fill(blank)];
    const reviews = original.map((review, i) => ({
      ...review,
      pairs: i < hits ? [0] : i < hits + misses ? [] : [-1],
    }));
    return compare(
      reviews.map((r) => (r.pairs.length ? clip : { ...clip, guesses: [] })),
      original,
      reviews,
    );
  };
  const sparse = run(9, 1, 3);
  assert.equal(sparse.meetsExecutionPrecision, true);
  assert.equal(sparse.meetsGeneralRates, false);
  assert.equal(sparse.missed, 3);
  assert.equal(run(9, 1, 2).meetsGeneralRates, true);
  assert.equal(run(8, 0, 2).meetsGeneralRates, true);
  const noisy = run(8, 1, 1);
  assert.equal(noisy.meetsExecutionPrecision, false);
  assert.equal(noisy.meetsGeneralRates, false);
});

test("two advances can be correct while finding just one of two raids", () => {
  const parts = [
    { ...guess, end: 55 },
    { ...guess, start: 51 },
    { ...guess, start: 45, end: 46 },
  ];
  const marks = { ...locked, missions: [raid, { ...raid, start: 91, end: 99 }] };
  const report = compare([{ ...clip, guesses: parts }], [marks], [{ ...marks, pairs: [0, 0, -1] }]);
  assert.equal(report.confirmed, 2);
  assert.equal(report.suggested, 3);
  assert.equal(report.matched, 1);
  assert.equal(report.precision, 2 / 3);
  assert.equal(report.recall, 1 / 2);
  assert.deepEqual(
    report.errors.map((e) => e.mission),
    [1, 1],
  );
  assert.throws(
    () => compare([{ ...clip, guesses: parts }], [marks], [{ ...marks, pairs: [0, 0, 0] }]),
    /pairing/,
  );
});
