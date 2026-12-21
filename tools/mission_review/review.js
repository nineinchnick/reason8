function el(id) {
  return document.getElementById(id);
}
let storageKey = "reason8-review-" + bundleId;
const kinds = [
  "Raid",
  "Bombing",
  "Scout",
  "Defend economy",
  "Push",
  "Reinforce",
  "Spotting",
  "Stealth raid",
  "Lay mines",
  "Air defence",
  "Reclaim",
  "Juno support",
  "EMP support",
];
let clips,
  terrain,
  fps,
  milestones,
  originals,
  commands,
  reviews,
  index,
  clip,
  review,
  roster,
  frame,
  selected,
  editing,
  bounds;
let animation, activeEvent, eventRows;

async function openBundle() {
  const bytes = Uint8Array.from(atob(el("data").textContent), (c) => c.charCodeAt(0));
  const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"));
  const bundle = await new Response(stream).json();
  ({ clips, terrain, fps, milestones, originals, commands } = bundle);
  originals?.forEach((data, i) => {
    if (!data) return;
    clips[i].original = data.frames;
    clips[i].losses.push(...data.allyKills);
    clips[i].losses.sort((a, b) => a.frame - b.frame);
  });
  reviews = clips.map(() => ({ state: "blind", missions: [], pairs: [] }));
  if (bundle.savedReview) {
    storageKey += "-" + bundle.reviewKey;
    restore(bundle.savedReview);
  }
  try {
    const saved = localStorage.getItem(storageKey);
    if (saved) restore(JSON.parse(saved));
    el("saveState").textContent =
      saved || bundle.savedReview ? "Reviews restored" : "Ready to review";
  } catch (error) {
    warn("Cannot restore local reviews. Export a backup. " + error.message);
  }
  el("app").hidden = false;
  el("kinds").replaceChildren(...kinds.map((k) => new Option(k, k)));
  el("clips").onchange = (e) => switchClip(Number(e.target.value));
  el("back").onclick = () => switchClip(index - 1);
  el("next").onclick = () => switchClip(index + 1);
  el("filter").onchange = buildEvents;
  el("firstEvent").onclick = () => eventRows[0]?.button.click();
  window.addEventListener("beforeunload", (event) => {
    if (editing != null || el("kind").value || el("note").value) {
      event.preventDefault();
      event.returnValue = true;
    }
  });
  el("seek").oninput = (e) => seek(Number(e.target.value));
  el("prevSec").onclick = () => seek(frame - fps);
  el("nextSec").onclick = () => seek(frame + fps);
  el("play").onclick = play;
  el("clear").onclick = () => choose([]);
  el("start").onclick = () => setBounds(frame, bounds.end);
  el("end").onclick = () => setBounds(bounds.start, frame);
  el("editor").onsubmit = saveMission;
  el("cancel").onclick = resetEditor;
  el("reveal").onclick = finishReview;
  el("skip").onclick = () => {
    if (review.state === "uncertain") review.state = "blind";
    else {
      if (!discardDraft()) return;
      review.state = "uncertain";
    }
    resetEditor();
    save();
  };
  el("score").onclick = () => {
    el("results").hidden = !el("results").hidden;
    el("score").textContent = el("results").hidden ? "Scores" : "Hide scores";
    showResults();
  };
  el("export").onclick = download;
  el("load").onclick = () => el("file").click();
  el("file").onchange = importFile;
  window.addEventListener("keydown", (event) => {
    if (event.target.matches("input,button,select,textarea")) return;
    if (event.code === "Space") play();
    else if (event.key === "ArrowRight") seek(frame + fps);
    else if (event.key === "ArrowLeft") seek(frame - fps);
    else return;
    event.preventDefault();
  });
  attachMap();
  switchClip(0);
}

function switchClip(i) {
  if (clip && !discardDraft()) {
    el("clips").value = index;
    return;
  }
  pause();
  index = i;
  clip = clips[i];
  review = reviews[i];
  roster = new Map(clip.roster.map((u) => [u.key, u]));
  el("title").textContent = clip.map + " · Team " + clip.team;
  el("meta").textContent =
    "Match " + clip.match + " · " + clock(clip.start) + " – " + clock(clip.end);
  el("back").disabled = i === 0;
  el("next").disabled = i === clips.length - 1;
  el("seek").min = clip.start;
  el("seek").max = clip.end;
  el("originalOption").disabled = !clip.original;
  el("filter").value = "orders";
  frame = clip.start;
  activeEvent = null;
  selected = new Set();
  initMap();
  resetEditor();
  buildEvents();
  renderReview();
  seek(frame);
}

function clock(tick) {
  const seconds = Math.floor(tick / fps);
  return (
    Math.floor(seconds / 60) +
    ":" +
    String(seconds % 60).padStart(2, "0") +
    "." +
    Math.floor(((tick % fps) * 10) / fps)
  );
}

function play() {
  if (animation) return pause();
  if (frame >= clip.end) seek(clip.start);
  let last = performance.now(),
    at = frame;
  function advance(now) {
    at += ((now - last) * fps * Number(el("speed").value)) / 1000;
    last = now;
    if (Math.floor(at) !== frame) seek(Math.floor(at), true);
    if (frame < clip.end) animation = requestAnimationFrame(advance);
    else pause();
  }
  el("play").textContent = "Pause";
  animation = requestAnimationFrame(advance);
}

function pause() {
  cancelAnimationFrame(animation);
  animation = null;
  el("play").textContent = "Play";
}

function seek(tick, running = false) {
  if (!running) pause();
  frame = Math.min(clip.end, Math.max(clip.start, tick));
  el("seek").value = frame;
  el("hover").textContent = "Click or drag a box to select. Shift adds units. Wheel zooms.";
  el("clock").textContent = clock(frame);
  const current = eventRows?.findLast((row) => row.event.frame <= frame);
  if (activeEvent !== current) {
    activeEvent?.button.classList.remove("current");
    activeEvent = current;
    showOriginalOrder(current?.event);
    if (current) {
      current.button.classList.add("current");
      const list = el("events");
      list.scrollTop +=
        current.button.getBoundingClientRect().top - list.getBoundingClientRect().top - 55;
    }
  }
  draw();
}

function buildEvents() {
  const filter = el("filter").value;
  el("hidden").disabled = filter === "original";
  if (el("hidden").disabled) el("hidden").checked = false;
  el("orderDetail").hidden = true;
  const list = el("events");
  list.replaceChildren();
  eventRows = clip[filter].map((event) => {
    const button = node("button");
    button.append(node("time", clock(event.frame)), node("span", eventText(event)));
    button.onclick = (e) => {
      const ids =
        event.units ||
        clip.roster
          .filter(
            (u) =>
              u.side === "own" &&
              [event.source, event.target, event.id, event.killer].includes(u.id) &&
              u.born <= event.frame &&
              u.gone > event.frame - fps,
          )
          .map((u) => u.key);
      seek(event.frame);
      choose(ids, e.shiftKey);
    };
    list.append(button);
    return { button, event };
  });
  el("eventCount").textContent = eventRows.length + " recorded";
  el("firstEvent").hidden = !eventRows.length;
  el("firstEvent").textContent = filter === "orders" ? "First order" : "First event";
  if (!eventRows.length)
    list.append(
      node(
        "small",
        filter === "orders"
          ? "No new army orders here. Check Combat and Reclaim work for ongoing missions."
          : "No recorded events of this type in this clip.",
      ),
    );
  seek(frame);
}

function label(name) {
  return clip.names[name] || name;
}

function eventText(e) {
  if (e.orders) {
    const commands = new Set(e.orders.map((o) => orderPrefix(o) + o.command));
    return (
      "Frame " +
      e.frame +
      " · " +
      [...commands].join(", ") +
      " · " +
      e.units.length +
      (e.units.length === 1 ? " unit" : " units")
    );
  }
  if (e.units) {
    const names = new Set(e.units.map((key) => label(roster.get(key).name)));
    return (
      (e.queued ? "+ " : "") +
      e.command +
      " · " +
      e.units.length +
      " " +
      [...names].slice(0, 3).join(", ") +
      (names.size > 3 ? " …" : "") +
      (e.name
        ? " → " + label(e.name) + " #" + e.target
        : e.x != null
          ? " → " + e.x + ", " + e.z
          : "")
    );
  }
  if (e.ally != null)
    return label(e.name) + " #" + e.id + " lost to ally Team " + e.ally + " #" + e.killer;
  if (e.id != null)
    return label(e.name) + " #" + e.id + " lost" + (e.killer >= 0 ? " to #" + e.killer : "");
  return (
    (label(e.sourceName) || "Unknown") +
    " #" +
    e.source +
    " → " +
    label(e.targetName) +
    " #" +
    e.target +
    " · " +
    e.damage +
    (e.emp ? " +" + e.emp + " EMP" : "")
  );
}

function showOriginalOrder(event) {
  const panel = el("orderDetail");
  panel.hidden = !event?.orders;
  if (panel.hidden) return;
  const before = Math.max(0, event.frame - 1);
  panel.replaceChildren(
    node("h2", "Orders at frame " + event.frame),
    node(
      "small",
      "Queues before this frame. Click the row for team sight at " +
        before +
        ". Hollow gold squares mark buildings seen earlier. Play to follow movement.",
    ),
  );
  for (const order of event.orders) {
    const unit = roster.get(order.key);
    const start = originals[index].starts[order.key];
    const pending = unit.ready == null || unit.ready > before;
    const entry = node("div");
    entry.className = "entry";
    entry.append(
      node("b", label(unit.name) + " #" + unit.id + (pending ? " · unfinished" : "")),
      node("small", "Command " + order.seq + " · addressed to " + order.selection.join(", ")),
      node("span", orderPrefix(order) + describeCommand(order)),
      node(
        "small",
        "Prior queue" +
          (order.prior == null
            ? " unknown"
            : " at " +
              order.prior +
              " · " +
              (order.queue.map(describeCommand).join(" → ") || "empty")),
      ),
    );
    if (!pending) {
      const source = start?.source ?? "unknown";
      const issued = source === "unknown" ? "" : " at " + start.frame;
      entry.append(
        node(
          "small",
          "Start · " +
            (source === "unknown" ? source : "matches " + source) +
            issued +
            (start?.destination ? " · " + describeCommand(start.destination) : ""),
        ),
      );
    }
    panel.append(entry);
  }
}

function orderPrefix(order) {
  if (!order.inserted) return order.queued ? "Shift + " : "";
  const position = order.byIndex ? "queue index " : "command tag ";
  return "INSERT at " + position + order.insertPosition + " · ";
}

function describeCommand(order) {
  const name = commands[order.command] ?? order.command;
  const params = order.params.map((p) => Math.round(p * 100) / 100).join(", ");
  const unknown = order.command === "MOVE" && order.x == null;
  return name + " (" + params + ")" + (unknown ? " · destination unknown" : "");
}

function node(tag, text = "") {
  const element = document.createElement(tag);
  element.textContent = text;
  return element;
}

function action(text, handler) {
  const button = node("button", text);
  button.type = "button";
  button.onclick = handler;
  return button;
}

function choose(keys, append = false) {
  if (!append) selected.clear();
  keys.forEach((key) => selected.add(key));
  el("count").textContent =
    selected.size +
    " selected · " +
    Math.round([...selected].reduce((sum, key) => sum + (roster.get(key).metal || 0), 0)) +
    " metal";
  el("selected").replaceChildren(
    ...[...selected].map((key) => {
      const u = roster.get(key);
      return action(label(u.name) + " #" + u.id + " ×", () => {
        selected.delete(key);
        choose([], true);
      });
    }),
  );
  draw();
}

function discardDraft() {
  return (
    !(editing != null || el("kind").value || el("note").value) ||
    confirm("Discard the unsaved mission draft?")
  );
}

function setBounds(start, end) {
  bounds = { start, end };
  el("start").textContent = "Set start · " + clock(start);
  el("end").textContent = "Set end · " + clock(end);
}

function resetEditor() {
  editing = null;
  el("editor").reset();
  setBounds(clip.start, clip.end);
  el("cancel").hidden = true;
  el("add").textContent = "Add mission";
  choose([]);
}

function saveMission(event) {
  event.preventDefault();
  if (review.state !== "blind") return;
  const kind = el("kind").value.trim();
  const mission = {
    ...bounds,
    kind: kinds.find((k) => k.toLowerCase() === kind.toLowerCase()) || kind,
    note: el("note").value,
    units: [...selected],
  };
  if (!mission.units.length) return warn("Select participating units on the map or from an order.");
  if (mission.start > mission.end) return warn("The start must come before the end.");
  const previous = review.missions;
  const updated = previous.slice();
  updated[editing ?? updated.length] = mission;
  review.missions = updated;
  try {
    checkReviews(clips, reviews);
  } catch (error) {
    review.missions = previous;
    return warn(error.message);
  }
  resetEditor();
  save();
}

function finishReview() {
  if (review.state !== "blind" || !discardDraft()) return;
  if (
    !confirm(
      "Lock " +
        review.missions.length +
        " human missions and reveal guesses and milestones? You cannot edit this reference after seeing them.",
    )
  )
    return;
  review.state = "locked";
  review.pairs = clip.guesses.map(() => null);
  resetEditor();
  save();
}

function renderReview() {
  el("clips").replaceChildren(
    ...clips.map((c, i) => new Option(i + 1 + " · " + c.sample + " · " + reviews[i].state, i)),
  );
  el("clips").value = index;
  const blind = review.state === "blind",
    locked = review.state === "locked";
  if (locked) el("sidebar").prepend(el("missionPanel"));
  else el("sidebar").append(el("missionPanel"));
  el("mode").textContent = blind ? "Blind review" : review.state;
  el("editor").hidden = !blind;
  el("intro").hidden = !blind;
  el("finish").hidden = locked;
  el("reveal").hidden = !blind;
  el("skip").textContent = blind ? "Set aside as uncertain" : "Resume blind review";
  const list = el("annotations");
  list.replaceChildren();
  review.missions.forEach((m, i) => {
    const entry = node("div");
    entry.className = "entry";
    entry.append(
      node("b", i + 1 + ". " + m.kind + " · " + clock(m.start) + " – " + clock(m.end)),
      node(
        "small",
        m.units.length +
          (m.units.length === 1 ? " unit" : " units") +
          (m.note ? " · " + m.note : ""),
      ),
    );
    const actions = node("div");
    actions.className = "row";
    function inspect() {
      seek(m.start);
      choose(m.units);
    }
    actions.append(action("Inspect", inspect));
    if (blind)
      actions.append(
        action("Edit", () => {
          if (!discardDraft()) return;
          inspect();
          editing = i;
          el("kind").value = m.kind;
          el("note").value = m.note;
          setBounds(m.start, m.end);
          el("cancel").hidden = false;
          el("add").textContent = "Update mission";
        }),
        action("Delete", () => {
          if (!discardDraft() || !confirm("Remove this mission?")) return;
          review.missions.splice(i, 1);
          resetEditor();
          save();
        }),
      );
    if (locked && !review.pairs.includes(null) && !review.pairs.includes(i))
      actions.append(node("b", "Missed"));
    entry.append(actions);
    if (locked) showComparison(entry, m, i);
    list.append(entry);
  });
  el("compare").replaceChildren();
  if (locked) showGuesses();
  renderMilestones();
  drawTimeline();
  showResults();
}

function showComparison(entry, mission, missionIndex) {
  const candidates = compareMissions(clip.guesses, mission);
  if (!candidates.length) {
    entry.append(node("small", "No guess of this type shared time and units."));
    return;
  }
  entry.append(
    node(
      "b",
      candidates.length === 1
        ? "1 overlapping guess"
        : candidates.length + " overlapping guesses · Check for a split mission",
    ),
  );
  const span = clip.end - clip.start;
  function bar(item, name) {
    const track = node("div");
    track.className = "duration";
    const mark = node("span");
    mark.className = name;
    mark.style.left = (100 * (item.start - clip.start)) / span + "%";
    mark.style.width = (100 * (item.end - item.start)) / span + "%";
    track.append(mark);
    return track;
  }
  entry.append(node("small", "Your timing within the clip"), bar(mission, "human"));
  function offset(ticks) {
    if (ticks === 0) return "exact";
    return (Math.abs(ticks) / fps).toFixed(2) + "s " + (ticks < 0 ? "early" : "late");
  }
  for (const result of candidates) {
    const g = clip.guesses[result.index];
    const matched = review.pairs[result.index] === missionIndex;
    entry.append(
      action(
        "Guess " +
          (result.index + 1) +
          " · " +
          clock(g.start) +
          " – " +
          clock(g.end) +
          (matched ? " · paired" : ""),
        () => {
          seek(g.start);
          choose(g.units);
        },
      ),
      bar(g, "guess"),
      node("span", "Start " + offset(result.startDelta) + " · End " + offset(result.endDelta)),
      node(
        "small",
        "Time overlap " +
          (100 * result.timeOverlap).toFixed(1) +
          "% · " +
          result.shared +
          " units shared · " +
          result.missing +
          " missing · " +
          result.extra +
          " extra",
      ),
    );
    if (pointInsideRaid(g, mission))
      entry.append(node("b", "No shared duration. This cannot count as a full raid."));
  }
}

function showGuesses() {
  const list = el("compare");
  list.append(
    node(
      "h2",
      clip.guesses.length === 1 ? "1 detector guess" : clip.guesses.length + " detector guesses",
    ),
    node("small", "Pair distinct parts of a raid with the same mark. Reject duplicates."),
  );
  clip.guesses.forEach((g, i) => {
    const row = node("div");
    row.className = "entry";
    row.append(
      action(
        g.kind + " · " + clock(g.start) + " – " + clock(g.end) + " · " + g.units.length + " units",
        () => {
          seek(g.start);
          choose(g.units);
        },
      ),
    );
    const select = node("select");
    select.setAttribute("aria-label", "Pair guess " + (i + 1));
    select.add(new Option("Review this guess…", ""));
    select.add(new Option("False alarm / duplicate", -1));
    review.missions.forEach((m, j) => {
      if (canAssignGuess(clip.guesses, review, i, j))
        select.add(new Option("Match " + (j + 1) + " · " + m.kind + " at " + clock(m.start), j));
    });
    select.value = review.pairs[i] ?? "";
    select.onchange = () => {
      review.pairs[i] = select.value === "" ? null : Number(select.value);
      save();
    };
    row.append(select);
    list.append(row);
  });
}

function showResults() {
  const results = el("results");
  if (results.hidden) return;
  results.replaceChildren();
  for (const sample of ["random", "selected"]) {
    const stats = tally(clips, reviews, sample);
    if (!stats.total) continue;
    const card = node("article");
    card.append(
      node(
        "h2",
        (sample === "random" ? "Random gameplay" : "Selected examples") +
          " · " +
          stats.scored +
          " of " +
          stats.total +
          " scored · " +
          stats.uncertain +
          " uncertain",
      ),
    );
    const table = node("table");
    const header = table.insertRow();
    for (const name of [
      "Mission",
      "Found",
      "Confirmed",
      "False alarms",
      "Missed",
      "Precision",
      "Recall",
    ])
      header.append(node("th", name));
    for (const [kind, { matched, confirmed, falseAlarms, missed }] of stats.rows) {
      const row = table.insertRow();
      const percent = (hits, errors) =>
        hits + errors ? ((100 * hits) / (hits + errors)).toFixed(1) + "%" : "—";
      for (const value of [
        kind,
        matched,
        confirmed,
        falseAlarms,
        missed,
        percent(confirmed, falseAlarms),
        percent(matched, missed),
      ])
        row.insertCell().textContent = value;
    }
    card.append(
      table,
      node(
        "small",
        "Precision is the share of guesses confirmed. Recall is the share of human missions found. A dash means no examples. Only fully paired reviews count.",
      ),
    );
    results.append(card);
  }
}

function payload() {
  const scores = ["random", "selected"].map((sample) => {
    const { rows, ...counts } = tally(clips, reviews, sample);
    return { sample, ...counts, byType: Object.fromEntries(rows) };
  });
  const windows = clips.map(({ match, team, start, end, sample, guesses }, i) => ({
    match,
    team,
    start,
    end,
    sample,
    guesses: reviews[i].state === "locked" ? guesses : [],
    comparisons:
      reviews[i].state === "locked"
        ? reviews[i].missions.map((m) => compareMissions(guesses, m))
        : undefined,
    milestones: reviews[i].state === "locked" ? milestones[i] : undefined,
  }));
  return { bundleId, referenceId, reviews, windows, scores };
}

function save() {
  warn("");
  renderReview();
  try {
    localStorage.setItem(storageKey, JSON.stringify(payload()));
    el("saveState").textContent = "Saved locally";
  } catch {
    el("saveState").textContent = "Export to save";
    warn("Browser storage unavailable. Export your reviews before closing.");
  }
}

function restore(data) {
  if (data.referenceId !== referenceId)
    throw Error("This review belongs to different replay clips.");
  data.reviews.forEach((r, i) => {
    if (data.bundleId !== bundleId) {
      r.pairs = r.state === "locked" ? clips[i].guesses.map(() => null) : [];
    } else if (r.state === "locked") {
      // Old exports could pair a single click with an entire raid.
      r.pairs = r.pairs.map((m, j) =>
        r.missions[m] && clips[i].guesses[j] && pointInsideRaid(clips[i].guesses[j], r.missions[m])
          ? null
          : m,
      );
    }
  });
  checkReviews(clips, data.reviews);
  reviews = data.reviews;
}

async function importFile() {
  try {
    const file = el("file").files[0];
    if (!file || !confirm("Replace all current reviews with this backup?")) return;
    const data = JSON.parse(await file.text());
    if (reviews.some((r, i) => r.state === "locked" && data.reviews[i]?.state !== "locked"))
      throw Error("Cannot reopen a revealed clip for blind review.");
    restore(data);
    resetEditor();
    switchClip(index);
    save();
  } catch (error) {
    warn(error.message);
  } finally {
    el("file").value = "";
  }
}

function download() {
  const link = node("a");
  link.download = "missions-" + bundleId.slice(0, 10) + ".json";
  link.href = URL.createObjectURL(
    new Blob([JSON.stringify(payload(), null, 2)], { type: "application/json" }),
  );
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
}

function warn(text) {
  el("banner").hidden = !text;
  el("banner").textContent = text;
}

openBundle().catch((error) => warn("Cannot open replay. " + error.message));
