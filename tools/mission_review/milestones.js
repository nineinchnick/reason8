const milestoneNames = {
  tech2: "First T2 unit",
  tech3: "First T3 unit",
  nuke: "First nuke silo",
  antinuke: "First anti-nuke",
  lrpc: "First long-range cannon",
  moho: "First advanced extractor",
  converter: "First converter",
  adv_converter: "First advanced converter",
  fusion: "First fusion",
  afus: "First advanced fusion",
  geo: "First geothermal plant",
  radar: "First radar tower",
  nano: "First construction turret",
  air: "First aircraft",
  naval: "First ship",
  first_kill: "First kill",
  first_loss: "First loss",
  first_enemy_loss: "First loss to an enemy",
  commander_kill: "Enemy commander killed",
  commander_lost: "Commander lost",
  team_died: "Team eliminated",
  resign: "Player resigned",
  eco_strike: "Economy hit",
  army_loss: "Military losses",
};

function renderMilestones() {
  const panel = el("milestones");
  panel.hidden = review.state !== "locked";
  panel.replaceChildren();
  if (panel.hidden) return;
  panel.append(node("h2", "Game milestones"));
  const record = milestones[index];
  if (!record) {
    panel.append(node("small", "No milestone data available for this player and game."));
    return;
  }
  if (record.truncated) {
    panel.append(node("b", "Milestone records stop at " + clock(record.through) + "."));
    if (record.through < clip.start) return;
  }
  if (!record.events.length) {
    panel.append(node("small", "No milestones in the recorded part of this clip."));
    return;
  }
  panel.append(
    node("small", "Reconstructed from the replay. Gold on the timeline marks these events."),
  );
  for (const mark of record.events) {
    const row = node("div");
    row.className = "entry";
    const title =
      mark.kind === "raid"
        ? "Raid on Team " + mark.victim
        : (milestoneNames[mark.kind] ?? mark.kind);
    const time = clock(mark.start) + (mark.end > mark.start ? " – " + clock(mark.end) : "");
    row.append(node("b", title + " · " + time));
    const { start, end, before, after, overlap } = milestoneContext(mark, clip);
    if (mark.side) {
      row.append(node("span", impact(mark)));
      if (before || after) {
        const outside = [];
        if (before) outside.push((before / fps).toFixed(1) + "s before");
        if (after) outside.push((after / fps).toFixed(1) + "s after");
        row.append(node("small", "Full strike includes " + outside.join(" and ") + " this clip."));
      }
      const missions = review.missions.filter(overlap);
      const guesses = clip.guesses.filter(overlap);
      row.append(node("small", "Overlapping missions · " + missionCounts(missions)));
      row.append(
        guesses.length
          ? node("small", "Overlapping guesses · " + missionCounts(guesses))
          : node("b", "No detector guess during this interval"),
      );
    }
    const controls = node("div");
    controls.className = "row";
    const order = clip.orders.findLast((o) => o.frame < start);
    if (order)
      controls.append(
        action("Prior order", () => {
          el("filter").value = "orders";
          buildEvents();
          seek(order.frame);
          choose(order.units);
        }),
      );
    controls.append(action("Jump to " + clock(start), () => seek(start)));
    if (end > start) controls.append(action("Jump to " + clock(end), () => seek(end)));
    row.append(controls);
    panel.append(row);
  }
  if (record.events.some((mark) => mark.side))
    panel.append(
      node(
        "small",
        "Values count metal plus energy divided by 60. Strike totals can include several players. Timing alone does not establish a match or affect scores.",
      ),
    );
}

function milestoneContext(mark, window) {
  const start = Math.max(mark.start, window.start);
  const end = Math.min(mark.end, window.end);
  return {
    start,
    end,
    before: start - mark.start,
    after: mark.end - end,
    overlap: (mission) => mission.start <= end && mission.end >= start,
  };
}

function missionCounts(entries) {
  const counts = new Map();
  for (const { kind } of entries) counts.set(kind, (counts.get(kind) || 0) + 1);
  return [...counts].map(([kind, n]) => (n === 1 ? kind : kind + " × " + n)).join(", ") || "none";
}

function impact(mark) {
  const side = mark.side === "eco" ? "economy" : "military";
  const victim = "Team " + (mark.victim ?? clip.team);
  const value = (amount) => Math.round(amount).toLocaleString("en-US");
  const loss = mark.loss == null ? "" : " (" + value(mark.loss) + " in unit value)";
  const credit =
    mark.credit == null
      ? ""
      : " Credit for Team " + clip.team + " across the strike was " + value(mark.credit) + ".";
  return (
    victim +
    " lost " +
    Math.round(100 * mark.share) +
    "% of its " +
    side +
    loss +
    ". " +
    "The main cause was " +
    ({ ground: "ground attacks", air: "aircraft", artillery: "artillery" }[mark.cause] ??
      mark.cause) +
    "." +
    credit
  );
}
