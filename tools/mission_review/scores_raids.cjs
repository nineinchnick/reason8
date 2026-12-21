const { isDeepStrictEqual } = require("node:util");
const { readFileSync } = require("node:fs");
const { gunzipSync } = require("node:zlib");
const { checkReviews, compareMissions, tally } = require("./scores.js");

if (require.main === module) {
  const [comparison, blind, paired] = process.argv.slice(2);
  if (!paired) throw Error("Expected comparison.html blind.json paired.json");
  const read = (file) => readFileSync(file, "utf8");
  const report = scoreRaids(read(comparison), JSON.parse(read(blind)), JSON.parse(read(paired)));
  console.log(JSON.stringify(report, null, 2));
}

function scoreRaids(html, blind, paired) {
  const referenceId = html.match(/const referenceId = "([^"]+)"/)?.[1];
  const bundleId = html.match(/const bundleId = "([^"]+)"/)?.[1];
  if (
    !referenceId ||
    !bundleId ||
    blind.referenceId !== referenceId ||
    paired.referenceId !== referenceId ||
    paired.bundleId !== bundleId
  ) {
    throw Error("Use both exports from the same clips and the frozen comparison");
  }
  const payload = html.match(/<script id="data"[^>]*>\s*([A-Za-z0-9+/=]+)\s*<\/script>/)?.[1];
  if (!payload) throw Error("Missing comparison data");
  const { clips, fps } = JSON.parse(gunzipSync(Buffer.from(payload, "base64")));
  checkReviews(
    clips.map((c) => ({ ...c, guesses: [] })),
    blind.reviews,
  );
  checkReviews(clips, paired.reviews);
  const errors = [];
  const uncertainClips = [];
  for (const [i, clip] of clips.entries()) {
    const original = blind.reviews[i],
      review = paired.reviews[i];
    if (clip.sample !== "random" || clip.guesses.some((g) => g.kind !== "Raid"))
      throw Error("Expected random openings with raid suggestions only");
    if (original.state !== review.state || !isDeepStrictEqual(original.missions, review.missions))
      throw Error("Changed blind review in clip " + (i + 1));
    if (review.state === "blind" || review.pairs.includes(null))
      throw Error("Finish the review and pairings for clip " + (i + 1));
    const uncertain = review.state === "uncertain";
    if (
      !isDeepStrictEqual(blind.windows[i]?.guesses, []) ||
      !isDeepStrictEqual(paired.windows[i]?.guesses, uncertain ? [] : clip.guesses)
    )
      throw Error("Unexpected suggestions in clip " + (i + 1));
    if (uncertain) {
      uncertainClips.push(i + 1);
      continue;
    }
    for (const [index, missionIndex] of review.pairs.entries()) {
      if (missionIndex === -1) continue;
      const mission = review.missions[missionIndex];
      const guess = clip.guesses[index];
      const [comparison] = compareMissions([guess], mission);
      errors.push({
        clip: i + 1,
        suggestion: index + 1,
        mission: missionIndex + 1,
        startFrames: comparison.startDelta,
        endFrames: comparison.endDelta,
        missing: mission.units.filter((key) => !guess.units.includes(key)),
        extra: guess.units.filter((key) => !mission.units.includes(key)),
      });
    }
  }
  const { scored, total, rows } = tally(clips, paired.reviews, "random");
  const { matched = 0, confirmed = 0, falseAlarms = 0, missed = 0 } = rows.get("Raid") ?? {};
  const suggested = confirmed + falseAlarms,
    reviewed = matched + missed;
  const precision = suggested ? confirmed / suggested : null;
  const recall = reviewed ? matched / reviewed : null;
  const meetsExecutionPrecision = precision === null ? null : precision >= 0.9;
  return {
    total,
    scored,
    uncertainClips,
    matched,
    confirmed,
    suggested,
    reviewed,
    falseAlarms,
    missed,
    precision,
    recall,
    meetsExecutionPrecision,
    meetsGeneralRates:
      meetsExecutionPrecision === null || recall === null
        ? null
        : meetsExecutionPrecision && recall >= 0.8,
    fps,
    errors,
  };
}

module.exports = { scoreRaids };
