"use strict";
const $ = (id) => document.getElementById(id);
const names = {
  parking: "Парковочное место",
  no_stop: "Остановка запрещена",
  exit: "Выезд",
  overstay: "Превышение времени",
  blocking_exit: "Блокировка выезда",
  free: "Свободно",
  occupied: "Занято",
  violation: "Нарушение",
  unknown: "Нет данных",
  new: "Новое",
  confirmed: "Подтверждено",
  dismissed: "Отклонено",
};
const colors = {
  free: "#73bf69",
  occupied: "#5794f2",
  violation: "#f2495c",
  unknown: "#8e8e8e",
};
let live,
  draft,
  revision,
  dirty = false,
  selected = -1,
  drawing = null,
  drag = null,
  page = 0,
  total = 0,
  currentEvent = null,
  videoURL = null,
  monitorVideoURL = null,
  monitorVideoCurrent = null,
  engineVideoName = null,
  lastVideoSync = null,
  videoSeekFromSync = false,
  videoSeekTimer = null;
let inspectedId = null;
const images = new Map();
const clone = (v) => structuredClone(v);
const date = (v) => (v ? new Date(v).toLocaleString("ru-RU") : "—");
const duration = (v) =>
  v < 60
    ? `${Math.round(v)} с`
    : `${Math.floor(v / 60)} мин ${Math.round(v % 60)} с`;
function node(tag, text, cls) {
  const e = document.createElement(tag);
  if (text !== undefined) e.textContent = text;
  if (cls) e.className = cls;
  return e;
}
function notice(text, error = false) {
  $("notice").hidden = false;
  $("notice").textContent = text;
  $("notice").className = error ? "error" : "";
}
function run(fn) {
  return (...args) =>
    Promise.resolve()
      .then(() => fn(...args))
      .catch((e) => notice(e.message, true));
}
function submit(fn) {
  return (event) => {
    event.preventDefault();
    return run(fn)();
  };
}
async function api(url, options = {}) {
  const res = await fetch(url, options);
  if (!res.ok) {
    let msg;
    try {
      const body = await res.json();
      msg =
        typeof body.detail === "string"
          ? body.detail
          : JSON.stringify(body.detail);
    } catch {
      msg = res.statusText;
    }
    throw Error(`${res.status}: ${msg}`);
  }
  return res.json();
}
const json = (method, value, headers = {}) => ({
  method,
  headers: { "Content-Type": "application/json", ...headers },
  body: JSON.stringify(value),
});
function mark() {
  dirty = true;
  $("dirty").classList.add("unsaved");
  $("dirty").textContent = "Не сохранено";
}
function setMonitorVideo(src, label, remember) {
  const player = $("monitorVideo");
  if (monitorVideoURL) URL.revokeObjectURL(monitorVideoURL);
  monitorVideoURL = src.startsWith("blob:") ? src : null;
  player.src = src;
  player.muted = true;
  lastVideoSync = null;
  $("monitorVideoName").textContent = label;
  $("monitorVideoEmpty").hidden = true;
  player.load();
  if (remember) localStorage.setItem("monitorVideo", remember);
}
function selectEngineVideo(name) {
  if (!name) return;
  engineVideoName = name;
  if (!$("monitorVideoFollow").checked || monitorVideoCurrent === name) return;
  const select = $("monitorVideoSource");
  if (![...select.options].some((option) => option.value === name)) return;
  select.value = name;
  setMonitorVideo(`/media/demo-video/${encodeURIComponent(name)}`, name, name);
  monitorVideoCurrent = name;
}
function seekVideo(target) {
  const player = $("monitorVideo");
  videoSeekFromSync = true;
  clearTimeout(videoSeekTimer);
  videoSeekTimer = setTimeout(() => {
    videoSeekFromSync = false;
  }, 1000);
  try {
    player.currentTime = target;
  } catch {
    videoSeekFromSync = false;
  }
}
function setVideoInteractive(interactive) {
  const player = $("monitorVideo");
  player.classList.toggle("locked", !interactive);
  if (interactive) player.setAttribute("controls", "");
  else player.removeAttribute("controls");
  player.title = interactive
    ? ""
    : "Синхронизировано с движком. Снимите галочку «Синхронизация», чтобы управлять вручную.";
}
function followVideo(seconds) {
  const player = $("monitorVideo");
  if (
    !$("monitorVideoFollow").checked ||
    !player.src ||
    !Number.isFinite(seconds)
  )
    return;
  const target = Math.max(0, seconds);
  const now = performance.now();
  if (lastVideoSync && now - lastVideoSync.wall >= 700) {
    const engineRate =
      (target - lastVideoSync.video) / ((now - lastVideoSync.wall) / 1000);
    if (target + 0.5 < lastVideoSync.video) player.playbackRate = 1;
    else if (engineRate > 0.1)
      player.playbackRate = Math.min(2, Math.max(0.5, engineRate));
    lastVideoSync = { video: target, wall: now };
  } else if (!lastVideoSync) lastVideoSync = { video: target, wall: now };
  if (Math.abs(player.currentTime - target) > 1) seekVideo(target);
  if (player.paused) player.play().catch(() => {});
}
async function loadMonitorVideos() {
  let videos = [];
  try {
    videos = await api("/api/v1/videos");
  } catch {}
  const select = $("monitorVideoSource");
  select.replaceChildren(node("option", "Локальный файл"));
  select.firstChild.value = "";
  videos.forEach((name) => {
    const option = node("option", name);
    option.value = name;
    select.append(option);
  });
  if (!videos.length) return;
  let saved = null;
  try {
    saved = localStorage.getItem("monitorVideo");
  } catch {}
  const requested = new URLSearchParams(location.search).get("video");
  const engineChoice =
    $("monitorVideoFollow").checked &&
    engineVideoName &&
    videos.includes(engineVideoName)
      ? engineVideoName
      : null;
  const choice =
    engineChoice ||
    (videos.includes(requested)
      ? requested
      : videos.includes(saved)
        ? saved
        : videos.includes("new_parking.mp4")
          ? "new_parking.mp4"
          : videos[0]);
  select.value = choice;
  monitorVideoCurrent = choice;
  setMonitorVideo(
    `/media/demo-video/${encodeURIComponent(choice)}`,
    choice,
    choice,
  );
}
function imageFor(ref) {
  if (!ref.image) return null;
  if (!images.has(ref.image)) {
    const im = new Image();
    images.set(ref.image, im);
    im.onload = drawAll;
    im.onerror = () =>
      notice(
        "Не удалось загрузить опорный кадр. Загрузите его в редакторе.",
        true,
      );
    im.src = `/media/reference/${encodeURIComponent(ref.image)}`;
  }
  const im = images.get(ref.image);
  return im.complete && im.naturalWidth ? im : null;
}
function zoneStatus(id) {
  return (
    live?.occupancy?.zones.find((z) => z.zone_id === id)?.status || "unknown"
  );
}
function path(ctx, points) {
  ctx.beginPath();
  points.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
  ctx.closePath();
}
function draw(canvas, cfg, editing = false) {
  if (!cfg) return;
  const ref = cfg.reference_frame;
  canvas.style.setProperty("--frame-ratio", ref.width / ref.height);
  canvas.width = ref.width;
  canvas.height = ref.height;
  const ctx = canvas.getContext("2d"),
    scale = ref.width / 1000;
  ctx.fillStyle = "#16191e";
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  const im = imageFor(ref);
  if (im) ctx.drawImage(im, 0, 0, ref.width, ref.height);
  else {
    ctx.strokeStyle = "#252a31";
    ctx.lineWidth = scale;
    for (let x = 0; x < ref.width; x += 60 * scale) {
      ctx.beginPath();
      ctx.moveTo(x, 0);
      ctx.lineTo(x, ref.height);
      ctx.stroke();
    }
    for (let y = 0; y < ref.height; y += 60 * scale) {
      ctx.beginPath();
      ctx.moveTo(0, y);
      ctx.lineTo(ref.width, y);
      ctx.stroke();
    }
    if (!cfg.zones.length) {
      ctx.fillStyle = "#b8bfca";
      ctx.font = `${18 * scale}px Segoe UI`;
      ctx.textAlign = "center";
      ctx.fillText(
        "Загрузите опорный кадр и разметьте зоны",
        ref.width / 2,
        ref.height / 2,
      );
      ctx.textAlign = "left";
    }
  }
  cfg.zones.forEach((z, i) => {
    const color = editing
      ? { parking: "#73bf69", no_stop: "#f2495c", exit: "#5794f2" }[z.type]
      : colors[zoneStatus(z.id)];
    ctx.save();
    ctx.globalAlpha = z.enabled ? 1 : 0.35;
    path(ctx, z.polygon);
    ctx.fillStyle = color + "38";
    ctx.fill();
    ctx.strokeStyle = editing && i === selected ? "#e5e7eb" : color;
    ctx.lineWidth = (editing && i === selected ? 4 : 2) * scale;
    ctx.stroke();
    const x = z.polygon.reduce((s, p) => s + p[0], 0) / z.polygon.length,
      y = z.polygon.reduce((s, p) => s + p[1], 0) / z.polygon.length;
    ctx.font = `600 ${14 * scale}px Segoe UI`;
    ctx.textAlign = "center";
    const w = ctx.measureText(z.id).width + 16 * scale;
    ctx.fillStyle = "#0d1016ee";
    ctx.fillRect(x - w / 2, y - 14 * scale, w, 24 * scale);
    ctx.fillStyle = "white";
    ctx.fillText(z.id, x, y + 3 * scale);
    if (editing && i === selected)
      z.polygon.forEach(([px, py]) => {
        ctx.beginPath();
        ctx.arc(px, py, 6 * scale, 0, Math.PI * 2);
        ctx.fillStyle = "white";
        ctx.fill();
        ctx.stroke();
      });
    ctx.restore();
  });
  if (editing && drawing) {
    ctx.beginPath();
    drawing.forEach(([x, y], i) => {
      if (i) ctx.lineTo(x, y);
      else ctx.moveTo(x, y);
    });
    ctx.strokeStyle = "#5794f2";
    ctx.lineWidth = 3 * scale;
    ctx.stroke();
    drawing.forEach(([x, y]) => {
      ctx.beginPath();
      ctx.arc(x, y, 5 * scale, 0, Math.PI * 2);
      ctx.fillStyle = "#5794f2";
      ctx.fill();
    });
  }
}
function drawAll() {
  draw($("map"), live?.config);
  draw($("editCanvas"), draft, true);
}
function renderMonitor() {
  if (!live) return;
  const zones = live.config.zones.filter((z) => z.enabled),
    parking = zones.filter((z) => z.type === "parking");
  const known = !!live.occupancy;
  $("free").textContent = known
    ? parking.filter((z) => zoneStatus(z.id) === "free").length
    : "—";
  $("occupied").textContent = known
    ? parking.filter((z) =>
        ["occupied", "violation"].includes(zoneStatus(z.id)),
      ).length
    : "—";
  $("violations").textContent = known
    ? zones.filter((z) => zoneStatus(z.id) === "violation").length
    : "—";
  $("occupancyTime").textContent = known
    ? `Состояние на ${date(live.occupancy.timestamp)}${Date.now() - Date.parse(live.occupancy.received_at) > 15000 ? " · данные устарели" : ""}`
    : "Данные от движка ещё не получены";
  $("zoneCount").textContent = zones.length;
  $("zoneList").replaceChildren();
  if (!zones.length)
    $("zoneList").append(
      node("p", "Зон пока нет. Создайте их в редакторе.", "subtle"),
    );
  zones.forEach((z) => {
    const b = node("button", undefined, "zone-item"),
      label = node("span", z.id);
    b.setAttribute("aria-pressed", String(z.id === inspectedId));
    b.dataset.zone = z.id;
    label.append(node("small", z.name));
    b.append(
      label,
      node("span", names[zoneStatus(z.id)], "badge " + zoneStatus(z.id)),
    );
    b.onclick = () => showZone(z);
    $("zoneList").append(b);
  });
  const inspected = zones.find((z) => z.id === inspectedId);
  if (inspected) showZone(inspected);
  else {
    inspectedId = null;
    $("zoneDetails").textContent = "Выберите зону на карте или в списке.";
  }
  health();
  draw($("map"), live.config);
}
function showZone(z) {
  inspectedId = z.id;
  $("zoneList")
    .querySelectorAll(".zone-item")
    .forEach((item) =>
      item.setAttribute("aria-pressed", String(item.dataset.zone === z.id)),
    );
  const occ = live.occupancy?.zones.find((x) => x.zone_id === z.id);
  $("zoneDetails").textContent =
    `${z.id} · ${z.name} · ${names[z.type]} · ${names[zoneStatus(z.id)]} · лимит ${duration(z.max_duration_sec)}${occ?.track_ids.length ? " · треки: " + occ.track_ids.join(", ") : ""}`;
}
function health() {
  const hb = live?.heartbeat,
    fresh = hb && Date.now() - Date.parse(hb.received_at) < 15000;
  $("engineState").textContent = fresh
    ? `Движок: ${hb.status === "ok" ? "на связи" : hb.status}`
    : hb
      ? "Движок: нет связи >15 с"
      : "Движок не подключён";
  $("engineState").className =
    "badge " + (fresh && hb.status === "ok" ? "" : "error");
  $("fps").textContent = fresh ? `${hb.fps.toFixed(1)} fps` : "—";
  $("latency").textContent = fresh
    ? `Задержка ${hb.latency_ms.toFixed(1)} мс`
    : "ожидание heartbeat";
  const player = $("monitorVideo");
  const occupancyFresh =
    live?.occupancy &&
    Date.now() - Date.parse(live.occupancy.received_at) < 15000;
  if (
    !fresh &&
    !occupancyFresh &&
    $("monitorVideoFollow").checked &&
    player &&
    !player.paused
  )
    player.pause();
}
function renderEditor() {
  if (!draft) return;
  const s = $("zoneSelect");
  s.replaceChildren(node("option", "— Выберите зону —"));
  s.firstChild.value = "";
  draft.zones.forEach((z, i) => {
    const o = node("option", `${z.id} · ${z.name}`);
    o.value = i;
    s.append(o);
  });
  s.value = selected < 0 ? "" : String(selected);
  const z = draft.zones[selected];
  $("zoneForm").hidden = !z;
  if (z) {
    $("zoneId").value = z.id;
    $("zoneName").value = z.name;
    $("zoneType").value = z.type;
    $("zoneDuration").value = z.max_duration_sec;
    $("zoneOverlap").value = z.min_overlap;
    $("zoneEnabled").checked = z.enabled;
    document
      .querySelectorAll("[name=classes]")
      .forEach((x) => (x.checked = z.allowed_classes.includes(x.value)));
  }
  $("dimensions").textContent =
    `${draft.reference_frame.width} × ${draft.reference_frame.height} px`;
  $("dirty").classList.toggle("unsaved", dirty);
  $("dirty").textContent = dirty ? "Не сохранено" : "Сохранено";
  $("editCanvas").classList.toggle("drawing", drawing !== null);
  $("finishZone").disabled = !drawing || drawing.length < 3;
  $("undoPoint").disabled = !drawing?.length;
  $("cancelDraw").disabled = drawing === null;
  $("editorHint").textContent = drawing
    ? `Рисование: ${drawing.length} вершин. Замкните полигон кнопкой.`
    : "Выберите зону или начните новый полигон.";
  draw($("editCanvas"), draft, true);
}
function applyState(data) {
  live = data;
  if (!dirty) {
    draft = clone(data.config);
    revision = data.revision;
    selected = -1;
    renderEditor();
  }
  renderMonitor();
  engineVideoName =
    live.occupancy?.video_name ??
    live.heartbeat?.video_name ??
    engineVideoName;
  selectEngineVideo(engineVideoName);
  const videoTime = live.occupancy?.video_time_sec ?? live.heartbeat?.video_time_sec;
  if (Number.isFinite(videoTime)) followVideo(videoTime);
}
async function loadEvents() {
  const params = new URLSearchParams({
    limit: 20,
    offset: page * 20,
    camera_id: "cam-01",
  });
  for (const [id, key] of [
    ["typeFilter", "type"],
    ["statusFilter", "status"],
  ])
    if ($(id).value) params.set(key, $(id).value);
  for (const [id, key] of [
    ["fromFilter", "from"],
    ["toFilter", "to"],
  ])
    if ($(id).value) params.set(key, new Date($(id).value).toISOString());
  const data = await api("/api/v1/events?" + params);
  total = data.total;
  $("events").replaceChildren();
  $("eventCount").textContent = `${total} событий`;
  data.items.forEach((e) => {
    const tr = node("tr");
    tr.dataset.eventId = e.event_id;
    tr.classList.toggle("selected", e.event_id === currentEvent?.event_id);
    tr.append(
      node("td", date(e.detected_at)),
      node("td", names[e.type]),
      node("td", `${e.zone_id} / #${e.track_id}`),
      node("td", duration(e.duration_sec)),
    );
    const td = node("td");
    td.append(node("span", names[e.status], "badge " + e.status));
    tr.append(td);
    const action = node("td"),
      b = node("button", "Открыть", "secondary");
    b.onclick = run(() => openEvent(e.event_id));
    action.append(b);
    tr.append(action);
    $("events").append(tr);
  });
  if (!data.items.length) {
    const td = node(
      "td",
      "Событий нет. Подключите движок или запустите демо.",
      "empty",
    );
    td.colSpan = 6;
    const tr = node("tr");
    tr.append(td);
    $("events").append(tr);
  }
  $("prev").disabled = page === 0;
  $("next").disabled = (page + 1) * 20 >= total;
  $("pageInfo").textContent = total
    ? `${page * 20 + 1}–${Math.min((page + 1) * 20, total)} из ${total}`
    : "0 событий";
}
async function openEvent(id) {
  currentEvent = await api("/api/v1/events/" + encodeURIComponent(id));
  $("events")
    .querySelectorAll("tr")
    .forEach((row) =>
      row.classList.toggle("selected", row.dataset.eventId === id),
    );
  renderEvent();
  if (!$("eventDialog").open) $("eventDialog").showModal();
}
function renderEvent() {
  const e = currentEvent;
  $("eventTitle").textContent = names[e.type];
  $("eventImages").replaceChildren();
  for (const [key, title] of [
    ["full_frame_path", "Полный кадр"],
    ["crop_path", "Фрагмент ТС"],
  ])
    if (e[key]) {
      const f = node("figure"),
        im = document.createElement("img");
      im.src = "/media/" + e[key];
      im.alt = title;
      im.onerror = () => {
        im.replaceWith(node("p", "Снимок недоступен"));
      };
      f.append(im, node("figcaption", title));
      $("eventImages").append(f);
    }
  if (!$("eventImages").children.length)
    $("eventImages").append(node("p", "Снимки к событию не приложены."));
  $("eventInfo").replaceChildren();
  for (const [k, v] of [
    ["ID", e.event_id],
    ["Зона", e.zone_id],
    ["Трек / класс", `#${e.track_id} / ${e.class_name}`],
    ["Начало", date(e.started_at)],
    ["Обнаружено", date(e.detected_at)],
    ["Завершено", date(e.ended_at)],
    ["Длительность", duration(e.duration_sec)],
    ["Уверенность", `${(e.confidence * 100).toFixed(1)} %`],
    ["Статус", names[e.status]],
  ])
    $("eventInfo").append(node("dt", k), node("dd", v));
  $("confirmEvent").disabled = e.status === "confirmed";
  $("dismissEvent").disabled = e.status === "dismissed";
  $("reopenEvent").disabled = e.status === "new";
}
async function review(status) {
  currentEvent = await api(
    "/api/v1/events/" + encodeURIComponent(currentEvent.event_id),
    json("PATCH", { status }),
  );
  renderEvent();
  await loadEvents();
}
function coordinates(event, canvas) {
  const rect = canvas.getBoundingClientRect();
  return [
    Math.max(
      0,
      Math.min(
        canvas.width,
        ((event.clientX - rect.left) * canvas.width) / rect.width,
      ),
    ),
    Math.max(
      0,
      Math.min(
        canvas.height,
        ((event.clientY - rect.top) * canvas.height) / rect.height,
      ),
    ),
  ].map((x) => Math.round(x));
}
function inside(p, poly) {
  let ok = false;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const a = poly[i],
      b = poly[j];
    if (
      a[1] > p[1] !== b[1] > p[1] &&
      p[0] < ((b[0] - a[0]) * (p[1] - a[1])) / (b[1] - a[1]) + a[0]
    )
      ok = !ok;
  }
  return ok;
}
$("map").onclick = (e) => {
  const p = coordinates(e, $("map")),
    z = live.config.zones.find((z) => inside(p, z.polygon));
  if (z) showZone(z);
};
$("editCanvas").onpointerdown = (e) => {
  if (!draft) return;
  const canvas = $("editCanvas"),
    p = coordinates(e, canvas);
  if (drawing) {
    drawing.push(p);
    renderEditor();
    return;
  }
  const z = draft.zones[selected];
  if (z) {
    const radius = (12 * canvas.width) / canvas.getBoundingClientRect().width;
    const i = z.polygon.findIndex(
      (v) => Math.hypot(v[0] - p[0], v[1] - p[1]) < radius,
    );
    if (i >= 0) {
      drag = i;
      canvas.setPointerCapture(e.pointerId);
      return;
    }
  }
  selected = draft.zones.findIndex((z) => inside(p, z.polygon));
  renderEditor();
};
$("editCanvas").onpointermove = (e) => {
  if (drag !== null) {
    draft.zones[selected].polygon[drag] = coordinates(e, $("editCanvas"));
    mark();
    draw($("editCanvas"), draft, true);
  }
};
$("editCanvas").onpointerup = $("editCanvas").onpointercancel = () => {
  drag = null;
};
$("newZone").onclick = () => {
  drawing = [];
  selected = -1;
  mark();
  renderEditor();
};
$("undoPoint").onclick = () => {
  drawing?.pop();
  renderEditor();
};
$("cancelDraw").onclick = () => {
  drawing = null;
  renderEditor();
};
$("finishZone").onclick = () => {
  if (!drawing || drawing.length < 3) return;
  let n = 1;
  while (draft.zones.some((z) => z.id === `P-${String(n).padStart(3, "0")}`))
    n++;
  draft.zones.push({
    id: `P-${String(n).padStart(3, "0")}`,
    name: "Новая зона",
    type: "parking",
    polygon: drawing,
    anchor: "bottom_center",
    min_overlap: 0.1,
    max_duration_sec: 120,
    allowed_classes: [],
    enabled: true,
  });
  selected = draft.zones.length - 1;
  drawing = null;
  mark();
  renderEditor();
};
$("zoneSelect").onchange = () => {
  selected = $("zoneSelect").value === "" ? -1 : Number($("zoneSelect").value);
  renderEditor();
};
function applyProperties() {
  const z = draft.zones[selected];
  if (!z) return;
  if (!$("zoneForm").reportValidity())
    throw Error("Проверьте свойства выбранной зоны.");
  if (draft.zones.some((v, i) => i !== selected && v.id === $("zoneId").value))
    throw Error("Такой ID уже используется.");
  Object.assign(z, {
    id: $("zoneId").value,
    name: $("zoneName").value,
    type: $("zoneType").value,
    max_duration_sec: Number($("zoneDuration").value),
    min_overlap: Number($("zoneOverlap").value),
    enabled: $("zoneEnabled").checked,
    allowed_classes: [
      ...document.querySelectorAll("[name=classes]:checked"),
    ].map((e) => e.value),
  });
}
$("zoneForm").oninput = mark;
$("zoneForm").onsubmit = submit(() => {
  applyProperties();
  mark();
  renderEditor();
  notice("Свойства применены к черновику. Сохраните конфигурацию на сервер.");
});
$("deleteZone").onclick = () => {
  if (selected < 0) return;
  draft.zones.splice(selected, 1);
  selected = -1;
  mark();
  renderEditor();
};
$("save").onclick = run(async () => {
  if (drawing !== null)
    throw Error("Сначала завершите или отмените рисование.");
  applyProperties();
  const cfg = await api(
    "/api/v1/config",
    json("PUT", draft, { "If-Match": String(revision) }),
  );
  dirty = false;
  const data = await api("/api/v1/state");
  applyState(data);
  notice(
    `Сохранено ${cfg.zones.length} зон. Движку нужно перечитать конфигурацию.`,
  );
});
$("export").onclick = () => {
  const blob = new Blob([JSON.stringify(draft, null, 2)], {
      type: "application/json",
    }),
    url = URL.createObjectURL(blob),
    a = document.createElement("a");
  a.href = url;
  a.download = "roi_config.json";
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
};
$("configFile").onchange = run(async (e) => {
  const f = e.target.files[0];
  if (!f) return;
  if (f.size > 1024 * 1024) throw Error("JSON больше 1 МБ");
  const cfg = JSON.parse(await f.text());
  if (
    cfg.schema_version !== "1.0" ||
    cfg.camera_id !== "cam-01" ||
    !Array.isArray(cfg.zones) ||
    !cfg.reference_frame ||
    !Number.isInteger(cfg.reference_frame.width) ||
    !Number.isInteger(cfg.reference_frame.height) ||
    cfg.reference_frame.width < 1 ||
    cfg.reference_frame.height < 1 ||
    cfg.reference_frame.width > 8192 ||
    cfg.reference_frame.height > 8192 ||
    cfg.zones.some(
      (z) =>
        !Array.isArray(z.polygon) ||
        z.polygon.length < 3 ||
        z.polygon.some(
          (p) =>
            !Array.isArray(p) ||
            p.length !== 2 ||
            p.some((v) => !Number.isFinite(v)),
        ),
    )
  )
    throw Error("Неверная структура roi_config.json");
  cfg.zones = cfg.zones.map((z) => ({
    anchor: "bottom_center",
    min_overlap: 0.1,
    max_duration_sec: 120,
    allowed_classes: [],
    enabled: true,
    ...z,
  }));
  if (
    cfg.zones.some(
      (z) =>
        !Array.isArray(z.allowed_classes) ||
        !["parking", "no_stop", "exit"].includes(z.type) ||
        typeof z.id !== "string" ||
        typeof z.name !== "string",
    )
  )
    throw Error("Проверьте ID, название, тип и классы зон в JSON.");
  draft = cfg;
  selected = -1;
  drawing = null;
  mark();
  renderEditor();
  notice(
    "Импортирован черновик. Загрузите соответствующий кадр, затем сохраните для полной проверки.",
  );
  e.target.value = "";
});
async function uploadFrame(blob) {
  const info = await api("/api/v1/reference-frame", {
    method: "POST",
    headers: { "Content-Type": blob.type },
    body: blob,
  });
  if (
    draft.zones.length &&
    (draft.reference_frame.width !== info.width ||
      draft.reference_frame.height !== info.height)
  ) {
    if (
      !confirm(
        "Размер кадра изменился. Удалить зоны из черновика и разметить заново?",
      )
    )
      return;
    draft.zones = [];
    selected = -1;
  }
  draft.reference_frame = {
    width: info.width,
    height: info.height,
    image: info.image,
  };
  drawing = null;
  mark();
  renderEditor();
  notice("Кадр загружен. Сохраните конфигурацию после разметки.");
}
$("frameFile").onchange = run(async (e) => {
  const file = e.target.files[0];
  if (!file) return;
  if (file.type.startsWith("video/")) {
    if (videoURL) URL.revokeObjectURL(videoURL);
    videoURL = URL.createObjectURL(file);
    $("video").src = videoURL;
    $("videoBox").hidden = false;
    notice(
      "Перемотайте видео на нужный момент и нажмите «Использовать текущий кадр».",
    );
  } else await uploadFrame(file);
  e.target.value = "";
});
$("capture").onclick = run(async () => {
  const v = $("video");
  if (!v.videoWidth) throw Error("Дождитесь загрузки видео.");
  v.pause();
  const c = document.createElement("canvas");
  c.width = v.videoWidth;
  c.height = v.videoHeight;
  c.getContext("2d").drawImage(v, 0, 0);
  const blob = await new Promise((r) => c.toBlob(r, "image/jpeg", 0.92));
  await uploadFrame(blob);
});
$("video").onerror = () =>
  notice(
    "Браузер не смог открыть видео. Используйте поддерживаемый MP4 или загрузите JPEG/PNG кадр.",
    true,
  );
$("monitorVideoFile").onchange = (e) => {
  const file = e.target.files[0];
  if (!file) return;
  if (!file.type.startsWith("video/")) {
    notice("Выберите видеофайл (MP4 или WebM).", true);
    return;
  }
  $("monitorVideoSource").value = "";
  $("monitorVideoFollow").checked = false;
  setVideoInteractive(true);
  monitorVideoCurrent = null;
  try {
    localStorage.removeItem("monitorVideo");
  } catch {}
  const url = URL.createObjectURL(file);
  setMonitorVideo(url, file.name);
  $("monitorVideo").play().catch(() => {});
  e.target.value = "";
  e.target.blur();
};
$("monitorVideoSource").onchange = (e) => {
  const name = e.target.value;
  if (!name) return;
  monitorVideoCurrent = name;
  setMonitorVideo(`/media/demo-video/${encodeURIComponent(name)}`, name, name);
  if (
    engineVideoName &&
    name !== engineVideoName &&
    $("monitorVideoFollow").checked
  ) {
    $("monitorVideoFollow").checked = false;
    setVideoInteractive(true);
    notice("Синхронизация выключена: выбрано другое видео.");
  }
  const videoTime =
    live?.occupancy?.video_time_sec ?? live?.heartbeat?.video_time_sec;
  if (Number.isFinite(videoTime)) followVideo(videoTime);
};
$("monitorVideoFollow").onchange = () => {
  const player = $("monitorVideo");
  const enabled = $("monitorVideoFollow").checked;
  setVideoInteractive(!enabled);
  if (!enabled) {
    player.playbackRate = 1;
    return;
  }
  selectEngineVideo(engineVideoName);
  const videoTime =
    live?.occupancy?.video_time_sec ?? live?.heartbeat?.video_time_sec;
  if (Number.isFinite(videoTime)) followVideo(videoTime);
};
$("monitorVideo").addEventListener("seeked", () => {
  clearTimeout(videoSeekTimer);
  videoSeekFromSync = false;
});
$("monitorVideo").addEventListener("seeking", () => {
  if (videoSeekFromSync || !$("monitorVideoFollow").checked) return;
  const videoTime =
    live?.occupancy?.video_time_sec ?? live?.heartbeat?.video_time_sec;
  if (Number.isFinite(videoTime)) seekVideo(videoTime);
});
$("monitorVideo").onloadedmetadata = () => {
  const videoTime =
    live?.occupancy?.video_time_sec ?? live?.heartbeat?.video_time_sec;
  if (Number.isFinite(videoTime)) followVideo(videoTime);
  else {
    try {
      $("monitorVideo").currentTime = 0.01;
    } catch {}
  }
};
$("monitorVideo").onerror = () =>
  notice(
    "Браузер не смог открыть видео. Используйте MP4 (H.264) или WebM.",
    true,
  );
setVideoInteractive(!$("monitorVideoFollow").checked);
document.querySelectorAll(".tab").forEach(
  (b) =>
    (b.onclick = () => {
      document
        .querySelectorAll(".tab")
        .forEach((x) => x.classList.toggle("active", x === b));
      $("monitor").hidden = b.dataset.tab !== "monitor";
      $("editor").hidden = b.dataset.tab !== "editor";
      if (b.dataset.tab !== "monitor" && !$("monitorVideo").paused)
        $("monitorVideo").pause();
      drawAll();
    }),
);
$("filters").onsubmit = submit(async () => {
  page = 0;
  await loadEvents();
});
$("prev").onclick = run(async () => {
  page--;
  await loadEvents();
});
$("next").onclick = run(async () => {
  page++;
  await loadEvents();
});
$("closeDialog").onclick = () => $("eventDialog").close();
$("confirmEvent").onclick = run(() => review("confirmed"));
$("dismissEvent").onclick = run(() => review("dismissed"));
$("reopenEvent").onclick = run(() => review("new"));
window.addEventListener("beforeunload", (e) => {
  if (dirty) {
    e.preventDefault();
    e.returnValue = "";
  }
});
let retry = 1000,
  socket;
function connect() {
  socket = new WebSocket(
    `${location.protocol === "https:" ? "wss:" : "ws:"}//${location.host}/ws/live`,
  );
  socket.onopen = () => {
    retry = 1000;
    $("wsState").textContent = "WebSocket · Онлайн";
    $("wsState").className = "badge";
  };
  socket.onclose = () => {
    $("wsState").textContent = "WebSocket · переподключение…";
    $("wsState").className = "badge error";
    setTimeout(connect, retry);
    retry = Math.min(retry * 2, 15000);
  };
  socket.onerror = () => socket.close();
  socket.onmessage = run(async (message) => {
    const m = JSON.parse(message.data);
    if (m.type === "state" || m.type === "resync") {
      applyState(m.data);
      await loadEvents();
    } else if (m.type === "config") {
      live.config = m.data;
      live.revision = m.revision;
      live.occupancy = null;
      if (!dirty) {
        draft = clone(m.data);
        revision = m.revision;
        selected = -1;
        renderEditor();
      } else
        notice(
          "Конфигурация на сервере изменилась. Перед сохранением экспортируйте черновик и перезагрузите страницу.",
          true,
        );
      renderMonitor();
    } else if (m.type === "heartbeat") {
      live.heartbeat = m.data;
      engineVideoName = m.data.video_name ?? engineVideoName;
      selectEngineVideo(engineVideoName);
      followVideo(m.data.video_time_sec);
      health();
    } else if (m.type === "occupancy") {
      live.occupancy = m.data;
      engineVideoName = m.data.video_name ?? engineVideoName;
      selectEngineVideo(engineVideoName);
      followVideo(m.data.video_time_sec);
      renderMonitor();
    } else if (m.type === "event" || m.type === "event_updated") {
      await loadEvents();
      if (currentEvent?.event_id === m.data.event_id) {
        currentEvent = m.data;
        renderEvent();
      }
    }
  });
}
setInterval(() => {
  if (live) renderMonitor();
}, 5000);
run(async () => {
  applyState(await api("/api/v1/state"));
  await loadEvents();
  await loadMonitorVideos();
  connect();
})();
