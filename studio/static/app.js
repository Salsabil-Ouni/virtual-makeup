"use strict";
const $ = selector => document.querySelector(selector);
const $$ = selector => [...document.querySelectorAll(selector)];
const TABS = {
  lips: ["lipstick"],
  eyes: ["eyeshadow", "glitter", "eyeliner", "lashes", "eyebrows"],
  face: ["foundation", "acne remover", "contour", "blush", "highlight"],
};
const STYLE_NAMES = { wing: "winged" };
const OPTION_NAMES = { matte: "Matte", gloss: "Gloss", shimmer: "Shimmer" };

// Said when a makeup is added or changed, then every few seconds while a face is on screen.
const FEATURE_COMPLIMENTS = {
  lipstick: ["That lip colour was made for you", "Your lips look gorgeous in this shade"],
  eyeshadow: ["Your eyes are glowing", "That shade makes your eyes pop"],
  glitter: ["You sparkle so beautifully", "A little glitter and you shine"],
  eyeliner: ["That liner is so sharp on you", "Your eyes look stunning with that line"],
  lashes: ["Those lashes are to die for", "One blink and everyone is charmed"],
  eyebrows: ["Your brows frame your face perfectly", "Brows on point, you look amazing"],
  foundation: ["Your skin looks radiant", "So smooth and fresh, lovely"],
  "acne remover": ["Your skin is glowing", "Clear and lovely, though you were already beautiful"],
  contour: ["Those cheekbones, wow", "Beautifully sculpted, it really suits you"],
  blush: ["Such a sweet rosy glow", "That blush looks adorable on you"],
  highlight: ["You are absolutely radiant", "You catch the light like a star"],
  look: ["This whole look is stunning on you", "You wear this look beautifully", "Ready for the red carpet"],
};
const COMPLIMENTS = ["You look amazing", "Gorgeous, simply gorgeous", "You are glowing today",
  "That face deserves a photo", "So pretty", "You look wonderful", "Confidence looks great on you",
  "Absolutely stunning", "You light up the screen", "Beautiful, inside and out"];
const SMILE_COMPLIMENTS = ["What a beautiful smile", "That smile is everything", "Keep smiling, it suits you"];
const COMPLIMENT_EVERY = 5000;  // ms

let config, state, lookVersion = -1, frameId = 0, bitmap = null, comparing = false, split = 0.5;
let busyUntil = 0;  // do not overwrite a control the user is moving

// ---------------------------------------------------------------- server calls
async function api(path, data) {
  const options = data === undefined ? {} : { method: "POST", headers: { "X-Studio": "1" } };
  if (data instanceof FormData) options.body = data;
  else if (data !== undefined) {
    options.headers["Content-Type"] = "application/json";
    options.body = JSON.stringify(data);
  }
  const response = await fetch(path, options);
  const result = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(result.error || "The request failed.");
  return result;
}

function toast(message) {
  const box = $("#toast");
  box.textContent = message;
  box.hidden = false;
  clearTimeout(toast.timer);
  toast.timer = setTimeout(() => { box.hidden = true; }, 3500);
}

const attempt = promise => promise.catch(error => toast(error.message));

// ---------------------------------------------------------------- video
const view = $("#view"), ctx = view.getContext("2d");

function draw() {
  if (!bitmap) return;
  const width = bitmap.width / 2, height = bitmap.height;
  if (view.width !== width || view.height !== height) { view.width = width; view.height = height; }
  ctx.drawImage(bitmap, width, 0, width, height, 0, 0, width, height);  // right half: made up
  if (!comparing) return;
  const x = split * width, unit = height / 720;
  if (x > 0) ctx.drawImage(bitmap, 0, 0, x, height, 0, 0, x, height);  // left half: original
  ctx.fillStyle = "#fff";
  ctx.fillRect(x - 2 * unit, 0, 4 * unit, height);
  ctx.beginPath();
  ctx.arc(x, height / 2, 20 * unit, 0, 7);
  ctx.fill();
  ctx.fillStyle = "#ec5f9a";
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.font = `bold ${22 * unit}px sans-serif`;
  ctx.fillText("↔", x, height / 2);
  ctx.font = `bold ${20 * unit}px sans-serif`;
  ctx.fillStyle = "#fff";
  ctx.shadowColor = "#4a2038";
  ctx.shadowBlur = 8;
  ctx.fillText("Before", 48 * unit, height - 24 * unit);
  ctx.fillText("After", width - 44 * unit, height - 24 * unit);
  ctx.shadowBlur = 0;
}

async function frames() {
  while (true) {
    try {
      const response = await fetch(`/api/frame?after=${frameId}`);
      if (response.status === 200) {
        frameId = Number(response.headers.get("X-Frame-Id"));
        const next = await createImageBitmap(await response.blob());
        if (bitmap) bitmap.close();
        bitmap = next;
        if (state && (state.source || state.ended)) draw();
      }
    } catch {
      await new Promise(resolve => setTimeout(resolve, 800));
    }
  }
}

function drag(event) {
  const box = view.getBoundingClientRect();
  const scale = Math.min(box.width / view.width, box.height / view.height);  // object-fit: contain
  const shown = view.width * scale;
  split = Math.min(1, Math.max(0, (event.clientX - box.left - (box.width - shown) / 2) / shown));
  draw();
}
view.addEventListener("pointerdown", event => { if (comparing) { view.setPointerCapture(event.pointerId); drag(event); } });
view.addEventListener("pointermove", event => { if (comparing && event.buttons) drag(event); });

// ---------------------------------------------------------------- controls
function element(tag, attributes = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attributes)) {
    if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
    else if (key === "style") node.style.cssText = value;
    else node.setAttribute(key, value);
  }
  node.append(...children);
  return node;
}

const controls = {};
const COPY_FEATURES = ["lipstick", "eyeshadow", "blush", "eyeliner", "lashes"];  // in the Magic tab
const LOOK_FEATURES = ["lipstick", "eyeshadow", "glitter", "eyeliner", "lashes", "eyebrows",
  "blush", "contour", "highlight", "foundation", "acne remover"];  // under the ready-made looks
let copyTuning, lookTuning;
let openedLook = null, wantedLook = null, seenPreset;  // the look whose sliders are shown

function sendEffect(name, changes) {
  busyUntil = Date.now() + 600;
  Object.assign(state.look[name], changes);
  paint(name);
  attempt(api("/api/effect", { name, ...changes }));
}

function buildControl(name) {
  const c = controls[name] = {};
  c.toggle = element("input", { type: "checkbox", class: "switch", "aria-label": name,
    onchange: () => sendEffect(name, { on: c.toggle.checked }) });
  const head = element("header", {}, c.toggle, element("strong", {}, name));
  c.label = element("small");
  head.append(c.label);
  if (name !== "acne remover") {
    c.color = element("input", { type: "color", title: "Any colour",
      oninput: () => sendEffect(name, { color: c.color.value.toUpperCase(), on: true }) });
    head.append(c.color);
  }
  let timer = null;
  c.range = element("input", { type: "range", min: 0, max: 100, "aria-label": `${name} strength`,
    oninput: () => {
      busyUntil = Date.now() + 600;
      c.range.style.setProperty("--fill", `${c.range.value}%`);
      clearTimeout(timer);
      timer = setTimeout(() => sendEffect(name, { intensity: c.range.value / 100, on: true }), 60);
    } });
  const body = element("div", { class: "body" }, c.range);
  c.styles = (config.styles[name] || []).map(style => {
    const button = element("button", { onclick: () => sendEffect(name, { style, on: true }) }, STYLE_NAMES[style] || style);
    button.dataset.value = style;
    return button;
  });
  if (c.styles.length) body.append(element("div", { class: "styles" }, ...c.styles));
  c.shades = (config.palettes[name] || []).map(shade => {
    const button = element("button", { title: shade.name, "aria-label": shade.name, style: `background:${shade.color}`,
      onclick: () => sendEffect(name, { color: shade.color, on: true }) });
    button.dataset.value = shade.color;
    button.dataset.name = shade.name;
    return button;
  });
  if (config.options[name]) body.append(buildOptions(name, c));
  if (c.shades.length) {
    const list = element("div", { class: "shades" });
    let family = "";
    for (const [i, shade] of config.palettes[name].entries()) {
      if (shade.family && shade.family !== family) {
        family = shade.family;
        list.append(element("span", { class: "family" }, family));
      }
      list.append(c.shades[i]);
    }
    body.append(list);
  }
  c.card = element("div", { class: "control" }, head, body);
  return c.card;
}

// Extra sliders: matte, gloss, shimmer.
function buildOptions(name, c) {
  const box = element("div", { class: "options" });
  const send = changes => sendEffect(name, { options: { ...state.look[name].options, ...changes }, on: true });
  c.sliders = {};
  for (const [key, label] of Object.entries(OPTION_NAMES)) {
    let timer = null;
    const range = element("input", { type: "range", min: 0, max: 100, "aria-label": label,
      oninput: () => {
        busyUntil = Date.now() + 600;
        range.style.setProperty("--fill", `${range.value}%`);
        clearTimeout(timer);
        timer = setTimeout(() => send({ [key]: range.value / 100 }), 60);
      } });
    c.sliders[key] = range;
    box.append(element("label", {}, element("span", {}, label), range));
  }
  return box;
}

// A short version of a control, beside a copied photo or under a ready-made look.
function buildTuner(name, kind, group) {
  const c = controls[name];
  const toggle = element("input", { type: "checkbox", class: "switch", "aria-label": `${kind} ${name}`,
    onchange: () => sendEffect(name, { on: toggle.checked }) });
  const colour = name === "acne remover" ? null : element("input", { type: "color", title: `${name} colour`,
    oninput: () => sendEffect(name, { color: colour.value.toUpperCase(), on: true }) });
  let timer = null;
  const range = element("input", { type: "range", min: 0, max: 100, "aria-label": `${kind} ${name} strength`,
    oninput: () => {
      busyUntil = Date.now() + 600;
      range.style.setProperty("--fill", `${range.value}%`);
      group.base[name] = range.value / 100 / (group.overall.value / 100);
      clearTimeout(timer);
      timer = setTimeout(() => sendEffect(name, { intensity: range.value / 100, on: true }), 60);
    } });
  (c.tuners ||= []).push({ toggle, colour, range });
  return element("div", { class: "tuner" }, toggle, element("strong", {}, name), colour || element("span"), range);
}

// Rows of tuners under one "strength of the whole look" slider.
function tunerGroup(kind, names, overall, rows) {
  const group = { overall, base: {} };  // base: strength of each feature at 100 %
  group.rows = Object.fromEntries(names.map(name => [name, buildTuner(name, kind, group)]));
  rows.append(...Object.values(group.rows));
  const fill = () => overall.style.setProperty("--fill", `${(overall.value - 20) / 1.3}%`);
  let timer = null;
  overall.addEventListener("input", () => {
    fill();
    clearTimeout(timer);
    timer = setTimeout(() => {
      for (const name of names) {
        if (state.look[name].on && group.base[name] !== undefined)
          sendEffect(name, { intensity: Math.min(1, group.base[name] * overall.value / 100) });
      }
    }, 60);
  });
  group.reset = base => {
    group.base = base;
    overall.value = 100;
    fill();
  };
  return group;
}

function openLook(name) {
  openedLook = name;
  wantedLook = null;
  const names = LOOK_FEATURES.filter(feature => state.look[feature].on);
  lookTuning.reset(Object.fromEntries(names.map(feature => [feature, state.look[feature].intensity])));
  for (const [feature, row] of Object.entries(lookTuning.rows)) row.hidden = !names.includes(feature);
  names.forEach(paint);
  $("#look-title").textContent = `Adjust ${name}`;
  $("#look-tune").hidden = false;
  for (const button of $$("#presets button")) button.classList.toggle("on", button.dataset.value === name);
}

function closeLook() {
  openedLook = wantedLook = null;
  $("#look-tune").hidden = true;
  for (const button of $$("#presets button")) button.classList.remove("on");
}

function paint(name) {
  const c = controls[name], value = state.look[name];
  for (const tuner of c.tuners || []) {
    tuner.toggle.checked = value.on;
    if (tuner.colour) tuner.colour.value = value.color.toLowerCase();
    tuner.range.value = Math.round(value.intensity * 100);
    tuner.range.style.setProperty("--fill", `${tuner.range.value}%`);
  }
  c.toggle.checked = value.on;
  c.card.classList.toggle("off", !value.on);
  c.range.value = Math.round(value.intensity * 100);
  c.range.style.setProperty("--fill", `${c.range.value}%`);
  if (c.color) c.color.value = value.color.toLowerCase();
  for (const button of c.styles) button.classList.toggle("on", button.dataset.value === value.style);
  let shade = "";
  for (const button of c.shades) {
    const chosen = button.dataset.value === value.color;
    button.classList.toggle("on", chosen);
    if (chosen) shade = button.dataset.name;
  }
  c.label.textContent = shade;
  if (c.sliders) {
    for (const [key, range] of Object.entries(c.sliders)) {
      range.value = Math.round(value.options[key] * 100);
      range.style.setProperty("--fill", `${range.value}%`);
    }
  }
}

function buildPanel() {
  for (const [tab, names] of Object.entries(TABS)) $(`#tab-${tab}`).append(...names.map(buildControl));
  copyTuning = tunerGroup("copied", COPY_FEATURES, $("#overall"), $("#tune-rows"));
  lookTuning = tunerGroup("look", LOOK_FEATURES, $("#look-overall"), $("#look-rows"));
  for (const [name, colours] of Object.entries(config.presets)) {
    const dots = element("div", { class: "dots" }, ...colours.slice(-4).map(c => element("i", { style: `background:${c}` })));
    const button = element("button", { onclick: () => attempt(api("/api/preset", { name }).then(() => {
      wantedLook = name;  // its sliders open with the next state
      busyUntil = 0;
    })) }, dots, name);
    button.dataset.value = name;
    $("#presets").append(button);
  }
  for (const scenario of config.scenarios) $("#scenario").append(element("option", { value: scenario }, scenario));
  $("#pose").append(...["yaw", "pitch", "roll"].map(axis => element("div", {},
    element("span", {}, { yaw: "Turn", pitch: "Nod", roll: "Tilt" }[axis]),
    element("span", { class: "bar" }, element("i", { id: `pose-${axis}` })),
    element("b", { id: `pose-${axis}-value` }, "–"))));
}

// ---------------------------------------------------------------- compliments
let lookSeen = null, smilesSeen = 0, complimentAt = 0, lastCompliment = "", lastAdded = "";

function compliment(lines) {
  const choices = lines.filter(line => line !== lastCompliment);
  lastCompliment = choices[Math.floor(Math.random() * choices.length)];
  complimentAt = Date.now();
  const box = $("#compliment");
  box.textContent = `${lastCompliment} ♡`;
  box.hidden = false;
  box.classList.remove("pop");
  void box.offsetWidth;  // restart the animation
  box.classList.add("pop");
}

// Watching the server's look covers clicks, ready-made looks, copied looks and gestures alike.
function updateCompliments(insight, watching) {
  const look = Object.fromEntries(Object.entries(state.look).map(
    ([name, v]) => [name, v.on ? `${v.color} ${v.style}` : ""]));
  const added = lookSeen ? Object.keys(look).filter(name => look[name] && look[name] !== lookSeen[name]) : [];
  lookSeen = look;
  const smiles = (insight.counts || {}).smile || 0, smiled = smiles > smilesSeen;
  smilesSeen = smiles;
  if (!$("#compliments").checked) return;  // checked after the above, so nothing old pops up later
  // Dragging the colour picker changes one feature many times: do not flicker.
  if (added.length && (added.join() !== lastAdded || Date.now() - complimentAt > 2000)) {
    lastAdded = added.join();
    compliment(FEATURE_COMPLIMENTS[added.length > 1 ? "look" : added[0]]);
  } else if (watching && smiled) compliment(SMILE_COMPLIMENTS);
  else if (Date.now() - complimentAt >= COMPLIMENT_EVERY) {
    if (watching) compliment(COMPLIMENTS);
    else $("#compliment").hidden = true;
  }
}

// The on/off choice is remembered by this browser; storage can be blocked, hence the try.
try { $("#compliments").checked = localStorage.getItem("compliments") !== "off"; } catch {}
$("#compliments").addEventListener("change", event => {
  try { localStorage.setItem("compliments", event.target.checked ? "on" : "off"); } catch {}
  complimentAt = 0;  // switched back on: speak at the next update
  if (!event.target.checked) $("#compliment").hidden = true;
});

// ---------------------------------------------------------------- state
let galleryKey = "";
async function refreshGallery() {
  const files = await api("/api/gallery");
  if (files.join() === galleryKey) return;
  galleryKey = files.join();
  $("#gallery").replaceChildren(...files.map(file => element("a",
    { href: `/exports/${encodeURIComponent(file)}`, target: "_blank", title: file },
    file.endsWith(".jpg") ? element("img", { src: `/exports/${encodeURIComponent(file)}`, alt: file }) : "🎞️")));
}

let lastMessage = "";
function apply(next) {
  state = next;
  const insight = state.insights || {}, live = Boolean(state.source) && !state.ended;
  if (state.look_version !== lookVersion && Date.now() > busyUntil) {
    lookVersion = state.look_version;
    Object.keys(controls).forEach(paint);
    for (const button of $$("#presets button"))
      button.classList.toggle("on", button.dataset.value === (openedLook || state.preset));
  }
  // A look chosen anywhere (button, wink, shade match) opens its sliders.
  if (seenPreset !== undefined && state.preset && state.preset !== seenPreset) wantedLook = state.preset;
  seenPreset = state.preset;
  if (wantedLook && state.preset === wantedLook) openLook(wantedLook);
  for (const input of $$("[data-setting]")) input.checked = state.settings[input.dataset.setting];
  if (document.activeElement !== $("#filter")) $("#filter").value = state.settings.filter;

  $("#welcome").hidden = live || state.ended;
  view.hidden = !(live || state.ended);
  const dot = $("#chip-track .dot"), label = $("#chip-track b");
  dot.className = "dot " + (!live ? "" : insight.face ? "ok" : "warn");
  label.textContent = !live ? (state.ended ? "Finished" : "Camera off") : state.paused ? "Paused"
    : insight.face ? "Face tracked" : "Searching";
  $("#chip-fps").textContent = live && state.fps ? `${Math.round(state.fps)} fps` : "–";

  $("#alerts").replaceChildren(...(live && !state.paused ? insight.alerts || [] : []).map(t => element("span", {}, t)));
  $("#countdown").hidden = !state.countdown;
  $("#countdown").textContent = state.countdown || "";
  $("#badge").hidden = !(state.recording || state.sampling);
  $("#badge").textContent = state.sampling ? `● ${state.sampling.scenario} ${state.sampling.seconds}s` : "● REC";
  $("#record").classList.toggle("on", state.recording);
  $("#sample").textContent = state.sampling ? "Stop the test recording" : "Start the test recording";
  if (state.message && state.message !== lastMessage) toast(state.message);
  lastMessage = state.message;
  updateCompliments(insight, live && !state.paused && Boolean(insight.face));

  for (const axis of ["yaw", "pitch", "roll"]) {
    const value = insight.pose ? insight.pose[axis] : 0;
    $(`#pose-${axis}`).style.left = `${50 + Math.max(-45, Math.min(45, value)) / 45 * 50}%`;
    $(`#pose-${axis}-value`).textContent = insight.pose ? `${value}°` : "–";
  }
  const counts = insight.counts || {};
  $("#s-detect").textContent = insight.detection_rate !== undefined ? `${Math.round(insight.detection_rate * 100)}%` : "–";
  $("#s-cover").textContent = insight.occlusion !== undefined ? `${Math.round(insight.occlusion * 100)}%` : "–";
  $("#s-blink").textContent = counts.blink || 0;
  $("#s-smile").textContent = counts.smile || 0;
  $("#events").replaceChildren(...(insight.events || []).map(e =>
    element("li", {}, element("span", {}, e.name), element("span", {}, `${e.time}s`))));
  const t = state.timings;
  $("#timings").textContent = `Per frame: tracking ${t.track} ms, occlusion ${t.occlusion} ms, makeup ${t.render} ms`;

  const job = state.export;
  $("#export-progress").hidden = !job.running;
  $("#export-progress").value = job.progress;
  const result = $("#export-result");
  if (job.error) result.textContent = job.error;
  else if (job.file && result.dataset.file !== job.file) {
    result.dataset.file = job.file;
    result.replaceChildren(element("a", { href: `/exports/${job.file}`, class: "button", download: "" }, "Download the video"));
  }
}

async function poll() {
  let count = 0;
  while (true) {
    try {
      apply(await api("/api/state"));
      if (count++ % 8 === 0) await refreshGallery();
    } catch {
      $("#chip-track b").textContent = "Studio stopped";
    }
    await new Promise(resolve => setTimeout(resolve, 250));
  }
}

// ---------------------------------------------------------------- actions
function upload(path, input, then) {
  input.onchange = async () => {
    if (!input.files.length) return;
    const file = input.files[0], data = new FormData();
    data.append("file", file);
    input.value = "";
    toast("Working on it…");
    attempt(api(path, data).then(result => then(result, file)));
  };
  input.click();
}

const actions = {
  camera: () => { toast("Opening the camera…"); return api("/api/camera", {}); },
  video: () => upload("/api/video", $("#video-file"), () => toast("Video opened")),
  pause: () => api("/api/pause", {}),
  stop: () => api("/api/stop", {}),
  snapshot: () => api("/api/snapshot", {}).then(refreshGallery),
  record: () => api("/api/record", {}).then(refreshGallery),
  clear: () => api("/api/clear", {}).then(closeLook),
  export: () => api("/api/export", {}),
  sample: () => api("/api/sample", { scenario: $("#scenario").value, split: $("#split").value, consent: $("#consent").checked }),
  compare: () => {
    comparing = !comparing;
    $("#compare").classList.toggle("on", comparing);
    draw();
  },
  reference: () => upload("/api/reference", $("#reference-file"), (result, file) => {
    URL.revokeObjectURL($("#reference-preview").src);  // shown from the browser's memory only,
    $("#reference-preview").src = URL.createObjectURL(file);  // and only once its colours were read
    toast("Look copied ♡");
    closeLook();
    copyTuning.reset(Object.fromEntries(COPY_FEATURES.map(name => [name, result.strengths[name] ?? state.look[name].intensity])));
    $("#tune").hidden = false;
    busyUntil = 0;  // show the new values straight away
  }),
  shade: async () => {
    const r = await api("/api/shade");
    $("#shade-result").replaceChildren(
      element("p", { style: "margin-top:10px" }, `Skin tone: ${r.tone}, ${r.undertone} undertone.`),
      ...r.shades.map((s, i) => element("div", { class: "shade" }, element("i", { style: `background:${s.hex}` }),
        element("div", {}, element("b", {}, s.name), element("small", {}, `${i === 0 ? "Best match" : "Also close"} · colour distance ${s.delta_e}`)),
        element("button", { style: "margin-left:auto", onclick: () => attempt(api("/api/effect",
          { name: "foundation", color: s.hex, on: true, intensity: 0.45 })) }, "Try"))),
      element("button", { class: "wide", onclick: () => attempt(api("/api/preset", { name: r.look })) }, `Try the ${r.look} look`));
  },
};

document.addEventListener("click", event => {
  const act = event.target.closest("[data-act]");
  if (act) attempt(Promise.resolve(actions[act.dataset.act]()));
  const tab = event.target.closest("[data-tab]");
  if (tab) {
    $$(".tabs button").forEach(b => b.classList.toggle("active", b === tab));
    $$(".tab").forEach(p => p.classList.toggle("active", p.id === `tab-${tab.dataset.tab}`));
  }
});
for (const input of $$("[data-setting]"))
  input.addEventListener("change", () => attempt(api("/api/settings", { [input.dataset.setting]: input.checked })));
$("#filter").addEventListener("change", event => attempt(api("/api/settings", { filter: event.target.value })));
document.addEventListener("keydown", event => {
  if (event.target.closest("input, select, button, a")) return;
  if (event.code === "Space") { event.preventDefault(); attempt(actions.pause()); }
  if (event.key === "c") actions.compare();
  if (event.key === "s") attempt(actions.snapshot());
});

(async () => {
  config = await api("/api/config");
  buildPanel();
  poll();
  frames();
})();
