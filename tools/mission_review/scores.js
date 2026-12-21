function canPair(guess, mission) {
  return sharesEvidence(guess, mission) && !pointInsideRaid(guess, mission);
}

function canAssignGuess(guesses, review, index, missionIndex) {
  const mission = review.missions[missionIndex];
  if (!mission || !canPair(guesses[index], mission)) return false;
  const parts = guesses.filter((_, i) => i === index || review.pairs[i] === missionIndex);
  if (parts.length === 1) return true;
  if (mission.kind !== "Raid") return false;

  // A turn can briefly overlap the next advance. Each part still needs some
  // time inside the reviewed raid that no other accepted part covers.
  parts.sort((a, b) => a.start - b.start);
  return parts.every((part, i) => {
    const start = Math.max(mission.start, part.start, parts[i - 1]?.end ?? mission.start);
    const end = Math.min(mission.end, part.end, parts[i + 1]?.start ?? mission.end);
    return start < end;
  });
}

function pointInsideRaid(guess, mission) {
  return (
    mission.kind === "Raid" &&
    mission.start < mission.end &&
    (guess.start === guess.end || guess.end === mission.start || guess.start === mission.end)
  );
}

function sharesEvidence(guess, mission) {
  return (
    guess.kind === mission.kind &&
    guess.start <= mission.end &&
    mission.start <= guess.end &&
    guess.units.some((key) => mission.units.includes(key))
  );
}

function compareMissions(guesses, mission) {
  const candidates = [];
  guesses.forEach((g, index) => {
    if (!sharesEvidence(g, mission)) return;
    const shared = g.units.filter((key) => mission.units.includes(key)).length;
    const intersection = Math.min(g.end, mission.end) - Math.max(g.start, mission.start);
    const span = Math.max(g.end, mission.end) - Math.min(g.start, mission.start);
    candidates.push({
      index,
      startDelta: g.start - mission.start,
      endDelta: g.end - mission.end,
      timeOverlap: span === 0 ? 1 : intersection / span,
      shared,
      extra: g.units.length - shared,
      missing: mission.units.length - shared,
    });
  });
  return candidates;
}

function checkReviews(clips, reviews) {
  if (!Array.isArray(reviews) || reviews.length !== clips.length) throw Error("Wrong clip count");
  for (const [index, review] of reviews.entries()) {
    const c = clips[index];
    const own = new Map(c.roster.filter((u) => u.side === "own").map((u) => [u.key, u]));
    if (
      !["blind", "uncertain", "locked"].includes(review.state) ||
      !Array.isArray(review.missions) ||
      !Array.isArray(review.pairs) ||
      review.pairs.length !== (review.state === "locked" ? c.guesses.length : 0)
    ) {
      throw Error("Invalid review status");
    }
    for (const m of review.missions) {
      if (
        typeof m.kind !== "string" ||
        !m.kind.trim() ||
        typeof m.note !== "string" ||
        !Number.isInteger(m.start) ||
        !Number.isInteger(m.end) ||
        m.start > m.end ||
        m.start < c.start ||
        m.end > c.end ||
        !Array.isArray(m.units) ||
        !m.units.length ||
        new Set(m.units).size !== m.units.length ||
        m.units.some(
          (key) => !own.has(key) || own.get(key).born > m.end || own.get(key).gone <= m.start,
        )
      ) {
        throw Error("Check the type, times and selected units for clip " + (index + 1));
      }
    }
    review.pairs.forEach((value, i) => {
      if (value === null || value === -1) return;
      if (!Number.isInteger(value) || !canAssignGuess(c.guesses, review, i, value))
        throw Error("Invalid mission pairing");
    });
  }
}

function tally(clips, reviews, sample) {
  const rows = new Map();
  function counts(kind) {
    if (!rows.has(kind)) rows.set(kind, { matched: 0, confirmed: 0, falseAlarms: 0, missed: 0 });
    return rows.get(kind);
  }
  let scored = 0,
    total = 0,
    uncertain = 0;
  for (const [i, c] of clips.entries()) {
    if (c.sample !== sample) continue;
    total++;
    const review = reviews[i];
    if (review.state === "uncertain") uncertain++;
    if (review.state !== "locked" || review.pairs.includes(null)) continue;
    scored++;
    review.missions.forEach((m, j) => {
      if (review.pairs.includes(j)) counts(m.kind).matched++;
      else counts(m.kind).missed++;
    });
    c.guesses.forEach((g, j) => {
      if (review.pairs[j] === -1) counts(g.kind).falseAlarms++;
      else counts(g.kind).confirmed++;
    });
  }
  return { scored, total, uncertain, rows };
}

if (typeof module !== "undefined")
  module.exports = { canAssignGuess, checkReviews, compareMissions, tally };
