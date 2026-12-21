const map = el("map");
const ctx = map.getContext("2d");
let camera, base, markers, drag;

function attachMap() {
  el("allies").onchange = draw;
  el("hidden").onchange = draw;
  el("fit").onclick = fit;
  el("focus").onclick = focusSelection;
  el("plus").onclick = () => zoom(1.5);
  el("minus").onclick = () => zoom(1 / 1.5);
  map.onwheel = (e) => {
    e.preventDefault();
    zoom(e.deltaY < 0 ? 1.25 : 0.8, e.offsetX, e.offsetY);
  };
  map.oncontextmenu = (e) => e.preventDefault();
  map.onpointerdown = (e) => {
    map.setPointerCapture(e.pointerId);
    drag = { x: e.offsetX, y: e.offsetY, pan: e.button !== 0, cx: camera.x, cy: camera.y };
  };
  map.onpointermove = movePointer;
  map.onpointerup = endDrag;
  map.onpointercancel = () => {
    drag = null;
    draw();
  };
  window.addEventListener("resize", fit);
}

function initMap() {
  el("hover").textContent = "Click or drag a box to select. Shift adds units. Wheel zooms.";
  for (const track of clip.tracks) roster.get(track.key).path = track.path;
  const evidence = originals?.[index];
  for (const unit of evidence?.earlierUnits ?? []) roster.set(unit.key, unit);
  for (const unit of roster.values()) unit.vision = [];
  for (const v of evidence?.boundaryVision ?? []) roster.get(v.key).vision.push(v);
  for (const v of clip.vision) roster.get(v.key).vision.push(v);
  base = null;
  const terrainData = terrain[clip.map];
  if (terrainData) {
    const pixels = atob(terrainData.values);
    base = node("canvas");
    base.width = terrainData.width;
    base.height = pixels.length / base.width;
    const surface = base.getContext("2d");
    const image = surface.createImageData(base.width, base.height);
    for (let i = 0; i < pixels.length; i++) {
      const h = pixels.charCodeAt(i);
      image.data.set(h ? [h * 0.34, h * 0.42 + 15, h * 0.37 + 16, 255] : [19, 54, 76, 255], 4 * i);
    }
    surface.putImageData(image, 0, 0);
  }
  fit();
}

function fit() {
  const [width, height] = clip.size;
  const scale = Math.min(map.clientWidth / width, map.clientHeight / height);
  camera = { x: width / 2, y: height / 2, scale, min: scale };
  drawTimeline();
  draw();
}

function zoom(factor, x = map.clientWidth / 2, y = map.clientHeight / 2) {
  const previous = camera.scale;
  camera.scale = Math.max(camera.min, Math.min(camera.min * 16, previous * factor));
  camera.x += (x - map.clientWidth / 2) * (1 / previous - 1 / camera.scale);
  camera.y += (y - map.clientHeight / 2) * (1 / previous - 1 / camera.scale);
  draw();
}

function focusSelection() {
  const points = markers.filter((p) => selected.has(p.unit.key));
  if (!points.length) return warn("Select units present at this time to focus the map.");
  warn("");
  const xs = points.map((p) => p.x),
    ys = points.map((p) => p.y);
  const x = (Math.min(...xs) + Math.max(...xs)) / 2,
    y = (Math.min(...ys) + Math.max(...ys)) / 2;
  camera.x += (x - map.clientWidth / 2) / camera.scale;
  camera.y += (y - map.clientHeight / 2) / camera.scale;
  zoom(
    Math.min(
      (camera.min * 5) / camera.scale,
      (0.7 * map.clientWidth) / Math.max(1, Math.max(...xs) - Math.min(...xs)),
      (0.7 * map.clientHeight) / Math.max(1, Math.max(...ys) - Math.min(...ys)),
    ),
  );
}

function drawTimeline() {
  const strip = el("timeline");
  strip.width = strip.clientWidth;
  const pen = strip.getContext("2d");
  strip.height = 25;
  for (const [events, color, y] of [
    [clip.orders, "#0e8276", 1],
    [clip.hits, "#d9754a", 14],
  ]) {
    pen.fillStyle = color;
    for (const e of events)
      pen.fillRect(
        ((strip.width - 2) * (e.frame - clip.start)) / (clip.end - clip.start),
        y,
        2,
        10,
      );
  }
  if (review.state === "locked") {
    pen.fillStyle = "#b47b0b";
    const scale = (strip.width - 3) / (clip.end - clip.start);
    for (const mark of milestones[index]?.events ?? []) {
      const start = Math.max(mark.start, clip.start);
      const end = Math.min(mark.end, clip.end);
      pen.fillRect((start - clip.start) * scale, 10, Math.max(3, (end - start) * scale), 4);
    }
  }
}

function draw() {
  const width = map.clientWidth,
    height = map.clientHeight,
    ratio = devicePixelRatio || 1;
  if (map.width !== Math.round(width * ratio) || map.height !== Math.round(height * ratio)) {
    map.width = Math.round(width * ratio);
    map.height = Math.round(height * ratio);
  }
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  ctx.clearRect(0, 0, width, height);
  const { x, y, scale } = camera;
  const X = (v) => (v - x) * scale + width / 2,
    Z = (v) => (v - y) * scale + height / 2;
  if (base) ctx.drawImage(base, X(0), Z(0), clip.size[0] * scale, clip.size[1] * scale);
  ctx.strokeStyle = "#cde3e225";
  for (let n = 0; n <= 8; n++) {
    const a = (clip.size[0] * n) / 8,
      b = (clip.size[1] * n) / 8;
    line(X(a), Z(0), X(a), Z(clip.size[1]));
    line(X(0), Z(b), X(clip.size[0]), Z(b));
  }
  markers = [];
  const visible = new Map();
  const original = el("filter").value === "original" ? originals[index] : null;
  const decision = original && activeEvent?.event.frame === frame ? activeEvent.event : null;
  const tick = decision ? Math.max(0, frame - 1) : frame;
  for (const u of roster.values()) {
    if (u.born > tick || (u.side === "ally" && !el("allies").checked)) continue;
    if (u.side !== "enemy" && u.gone <= tick) continue;
    let sense = u.side,
      lastSeen;
    if (u.side === "enemy") {
      const contact = contactAt(u, tick, original);
      if (!contact) continue;
      ({ sense, lastSeen } = contact);
      if (sense === "unknown" && (original || !el("hidden").checked)) continue;
    }
    const position = u.path?.findLast((p) => p[0] <= tick);
    const point = {
      unit: u,
      sense,
      lastSeen,
      x: X(position?.[1] ?? u.x),
      y: Z(position?.[2] ?? u.z),
    };
    if (sense !== "memory") visible.set(u.id, point);
    markers.push(point);
  }
  for (const hit of clip.hits) {
    if (hit.frame > tick || hit.frame <= tick - fps) continue;
    const a = visible.get(hit.source),
      b = visible.get(hit.target);
    if (!a || !b) continue;
    ctx.strokeStyle = hit.emp ? "#df99ff" : "#ff8468";
    line(a.x, a.y, b.x, b.y);
  }
  if (decision) {
    ctx.strokeStyle = "#ffeda4";
    ctx.setLineDash([4, 4]);
    const project = (x, z) => ({ x: X(x), y: Z(z) });
    const destinations = new Map();
    for (const order of decision.orders) {
      const unit = visible.get(roster.get(order.key).id);
      const origin = moveOrigin(order, destinations, unit, project);
      if (order.x == null) continue;
      const to = project(order.x, order.z);
      if (origin) line(origin.x, origin.y, to.x, to.y);
      circle(to.x, to.y, 6);
      ctx.stroke();
    }
    ctx.setLineDash([]);
  }
  const last = !original && clip.orders.findLast((order) => order.frame <= frame);
  if (last && last.x != null && last.z != null && last.frame > frame - 3 * fps) {
    ctx.setLineDash([4, 4]);
    ctx.strokeStyle = "#f4efaeaa";
    for (const key of last.units) {
      const p = visible.get(roster.get(key).id);
      if (p?.unit.key === key) line(p.x, p.y, X(last.x), Z(last.z));
    }
    ctx.setLineDash([]);
    ctx.strokeStyle = "#ffeda4";
    circle(X(last.x), Z(last.z), 6);
    ctx.stroke();
  }
  for (const side of ["ally", "enemy", "own"]) {
    for (const p of markers) {
      if (p.unit.side === side && p.x >= -10 && p.x < width + 10 && p.y >= -10 && p.y < height + 10)
        drawUnit(p, tick);
    }
  }
  if (drag && !drag.pan && drag.w != null) {
    ctx.strokeStyle = "white";
    ctx.strokeRect(drag.x, drag.y, drag.w, drag.h);
  }
}

function contactAt(unit, tick, original) {
  if (tick >= (original?.forget[unit.key] ?? unit.gone)) return null;
  let lastSeen = original?.memory[unit.key];
  let radar = false;
  for (const s of unit.vision || []) {
    if (s.fromTick > tick) continue;
    if (s.toTick <= tick) {
      if (s.sense === "los") lastSeen = Math.max(lastSeen ?? -1, s.toTick - 1);
      continue;
    }
    if (tick >= unit.gone) continue;
    if (s.sense === "los") return { sense: "los" };
    radar = true;
  }
  if (radar) return { sense: "radar" };
  if (original && !unit.mobile && lastSeen != null) return { sense: "memory", lastSeen };
  return { sense: "unknown" };
}

function moveOrigin(order, destinations, unit, project) {
  const prior = destinations.get(order.key);
  // An insert or an unknown destination leaves no reliable tail to chain from.
  destinations.set(order.key, order.inserted || order.x == null ? null : order);
  if (order.inserted) return null;
  if (!order.queued) return unit;
  if (prior !== undefined) return prior && project(prior.x, prior.z);
  if (order.queue?.length === 0) return unit;
  const tail = order.queue?.at(-1);
  if (commands[tail?.command] !== "MOVE" || ![3, 6].includes(tail.params.length)) return null;
  return project(tail.params[0], tail.params[2]);
}

function drawUnit({ unit: u, x, y, sense }, tick) {
  const own = sense === "own";
  const r = (own ? 3.5 : 2.4) * Math.min(1.7, Math.sqrt(camera.scale / camera.min));
  ctx.beginPath();
  if (sense === "memory") {
    ctx.strokeStyle = "#ffd279";
    ctx.strokeRect(x - r, y - r, 2 * r, 2 * r);
    return;
  }
  if (sense === "radar") {
    ctx.moveTo(x, y - r - 1);
    ctx.lineTo(x + r + 1, y);
    ctx.lineTo(x, y + r + 1);
    ctx.lineTo(x - r - 1, y);
    ctx.closePath();
    ctx.strokeStyle = "#ffd279";
    ctx.stroke();
    return;
  }
  if (!u.mobile) ctx.rect(x - r, y - r, 2 * r, 2 * r);
  else if (u.air) {
    ctx.moveTo(x, y - r - 2);
    ctx.lineTo(x + r + 1, y + r);
    ctx.lineTo(x - r - 1, y + r);
    ctx.closePath();
  } else circle(x, y, r);
  ctx.fillStyle = { own: "#6af4c9", ally: "#96bffeab", unknown: "#d5c6e258", los: "#ff937b" }[
    sense
  ];
  ctx.strokeStyle = "#112129aa";
  if (u.ready != null && u.ready <= tick) ctx.fill();
  else ctx.strokeStyle = ctx.fillStyle;
  ctx.stroke();
  if (selected.has(u.key)) {
    circle(x, y, r + 3);
    ctx.strokeStyle = "#fff29d";
    ctx.stroke();
  }
}

function circle(x, y, r) {
  ctx.beginPath();
  ctx.arc(x, y, r, 0, 2 * Math.PI);
}

function line(x, y, a, b) {
  ctx.beginPath();
  ctx.moveTo(x, y);
  ctx.lineTo(a, b);
  ctx.stroke();
}

function nearest(e, ownOnly) {
  let point,
    distance = 11;
  for (const p of markers) {
    if (ownOnly && p.unit.side !== "own") continue;
    const d = Math.hypot(p.x - e.offsetX, p.y - e.offsetY);
    if (d < distance) {
      point = p;
      distance = d;
    }
  }
  return point;
}

function movePointer(e) {
  if (drag) {
    drag.w = e.offsetX - drag.x;
    drag.h = e.offsetY - drag.y;
    if (drag.pan) {
      camera.x = drag.cx - drag.w / camera.scale;
      camera.y = drag.cy - drag.h / camera.scale;
    }
    draw();
    return;
  }
  const p = nearest(e, false);
  el("hover").textContent = !p
    ? "Click a unit or drag a box. Shift adds units. Wheel zooms."
    : p.sense === "radar"
      ? "Radar contact"
      : label(p.unit.name) +
        " #" +
        p.unit.id +
        " · " +
        p.unit.role +
        " · Team " +
        p.unit.team +
        " · " +
        (p.sense === "memory"
          ? "last seen " + p.lastSeen + " · outside sight and radar"
          : p.sense) +
        " · " +
        p.unit.metal +
        " metal";
}

function endDrag(e) {
  if (!drag) return;
  const { x, y, pan } = drag;
  drag = null;
  if (pan) return;
  if (Math.hypot(e.offsetX - x, e.offsetY - y) < 5) {
    const p = nearest(e, true);
    if (p && e.shiftKey && selected.has(p.unit.key)) {
      selected.delete(p.unit.key);
      choose([], true);
    } else choose(p ? [p.unit.key] : [], e.shiftKey);
    return;
  }
  choose(
    markers
      .filter(
        (p) =>
          p.unit.side === "own" &&
          (p.x - x) * (p.x - e.offsetX) <= 0 &&
          (p.y - y) * (p.y - e.offsetY) <= 0,
      )
      .map((p) => p.unit.key),
    e.shiftKey,
  );
}
