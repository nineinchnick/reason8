function canPair(guess, mission) {
  return (
    guess.kind === mission.kind &&
    guess.start <= mission.end &&
    mission.start <= guess.end &&
    guess.units.some((key) => mission.units.includes(key))
  );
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
    const used = new Set();
    review.pairs.forEach((value, i) => {
      if (value === null || value === -1) return;
      if (
        !Number.isInteger(value) ||
        !review.missions[value] ||
        used.has(value) ||
        !canPair(c.guesses[i], review.missions[value])
      )
        throw Error("Invalid mission pairing");
      used.add(value);
    });
  }
}

function tally(clips, reviews, sample) {
  const rows = new Map();
  function counts(kind) {
    if (!rows.has(kind)) rows.set(kind, { matched: 0, falseAlarms: 0, missed: 0 });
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
    });
  }
  return { scored, total, uncertain, rows };
}
