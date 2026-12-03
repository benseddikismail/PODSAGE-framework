/* PODSAGE web client. Plain JavaScript, no build step.
   One screen = one thing to do. Routes live in the URL hash so Back and refresh work:
     #/                     ask for a topic
     #/s/<id>/<step>        a lesson: warmup | story | listen | check
     #/progress  #/teach  #/lab/<review|evaluate> */

/* ---------------------------------------------------------------- helpers */
const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
function h(tag, attrs, ...kids) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v === null || v === undefined || v === false) continue;
    if (k === "class") el.className = v;
    else if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else if (k === "html") el.innerHTML = v;
    else el.setAttribute(k, v === true ? "" : v);
  }
  el.append(...kids.flat(9).filter((k) => k || k === 0));
  return el;
}
const put = (el, ...kids) => (el.replaceChildren(...kids.flat(9).filter((k) => k || k === 0)), el);
async function api(path, body, method) {
  const r = await fetch(path, body ? { method: method || "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) } : { method: method || "GET" });
  if (!r.ok) throw Object.assign(new Error(`The server answered ${r.status}`), { status: r.status });
  return (r.headers.get("content-type") || "").includes("json") ? r.json() : r.text();
}
function toast(msg, ms = 3500) { const t = h("div", { class: "toast" }, msg); $("#toasts").append(t); setTimeout(() => t.remove(), ms); }
const pct = (x) => (x === null || x === undefined ? "–" : `${Math.round(x * 100)}%`);
const nice = (s) => String(s || "").replaceAll("_", " ");
const cap = (s) => (s = nice(s)) && s[0].toUpperCase() + s.slice(1);
const clock = (s) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;
const day = (ts) => new Date(ts * 1000).toLocaleDateString([], { month: "short", day: "numeric" });
const bar = (x, ok) => h("div", { class: `bar ${ok ? "ok" : ""}` }, h("i", { style: `width:${Math.round((x || 0) * 100)}%` }));
const slug = (s) => s.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-+|-+$/g, "").slice(0, 60) || "concept";
/* Split on line breaks; if the model wrote one long block, start a new paragraph every three sentences. */
const paras = (t) => (t || "").split(/\n+/).filter((p) => p.trim()).flatMap((p) => {
  const s = p.split(/(?<=[.!?]["'”’]?)\s+(?=["'“‘A-Z])/);
  return p.split(" ").length < 110 || s.length < 5 ? [p] : Array.from({ length: Math.ceil(s.length / 3) }, (_, i) => s.slice(i * 3, i * 3 + 3).join(" "));
}).map((p) => h("p", null, p));
const app = $("#app");
let learner = localStorage.getItem("learner") || null;

/* ---------------------------------------------------------------- router */
const go = (hash) => { if (location.hash === hash) route(); else location.hash = hash; };
async function route() {
  const [, page = "", a, b] = (location.hash || "#/").split("/");
  const nav = { s: "learn", "": "learn" }[page] || page;
  $$("#nav a").forEach((x) => { x.classList.toggle("on", x.dataset.nav === nav); x.toggleAttribute("aria-current", x.dataset.nav === nav); });
  app.classList.toggle("wide", page === "lab");
  closePanel();
  if (page !== "s") leaveLesson();
  try {
    if (page === "s") await lessonPage(a, b);
    else if (page === "progress") await progressPage();
    else if (page === "teach") teachPage(a ? decodeURIComponent(a) : "");
    else if (page === "lab") await labPage(a || "review");
    else await homePage();
  } catch (e) {
    console.error(e);
    put(app, h("h1", null, "Something went wrong"), h("p", null, e.status === 404 ? "This page or lesson doesn't exist any more." : `${e.message}. Check that the PODSAGE server is running, then try again.`),
      h("button", { onclick: () => route() }, "Try again"));
  }
}
addEventListener("hashchange", route);

async function init() {
  $("#learner").addEventListener("change", (e) => {
    if (e.target.value === "+") { e.target.value = learner; return $("#learnerDialog").showModal(); }
    learner = e.target.value; localStorage.setItem("learner", learner); go("#/");
  });
  $("#learnerForm").addEventListener("submit", createLearner);
  addEventListener("keydown", (e) => e.key === "Escape" && closePanel());
  await loadLearners();
  route();
}
async function loadLearners() {
  const ls = await api("/api/learners").catch(() => []);
  if (!ls.some((l) => l.id === learner)) learner = ls[0]?.id;
  put($("#learner"), ls.map((l) => h("option", { value: l.id }, l.name)), h("option", { value: "+" }, "Add a learner…"));
  $("#learner").value = learner;
}
async function createLearner(e) {
  if (e.submitter?.value !== "ok") return;
  const f = new FormData(e.target);
  const r = await api("/api/learners", {
    name: f.get("name"), age: +f.get("age"), reading_grade: +f.get("reading_grade"), desired_challenge: f.get("desired_challenge"),
    interests: String(f.get("interests")).split(",").map((s) => s.trim()).filter(Boolean), accessibility: f.getAll("acc"),
    consent: { store_behavior: f.get("store_behavior") ? 1 : 0, store_content: 1, leaderboard: 0 },
  });
  learner = r.id; localStorage.setItem("learner", learner); e.target.reset();
  await loadLearners(); go("#/");
}

/* ---------------------------------------------------------------- home */
const STARTERS = ["Why is the sky blue?", "How do vaccines work?", "Black holes", "Photosynthesis", "How do planes fly?"];
async function homePage() {
  const st = await api(`/api/learners/${learner}/state`);
  const recs = st.sessions.length ? await api(`/api/learners/${learner}/recommendations`) : [];
  const topic = h("input", { id: "topic", required: true, autocomplete: "off", "aria-label": "Topic", placeholder: "Ask a question or name a topic" });
  const goal = h("input", { placeholder: "For example: prepare for my biology test" });
  const full = h("input", { type: "checkbox" });
  const btn = h("button", null, "Make my lesson");
  const ideas = recs.length ? recs.map((r) => r.topic || r.label) : STARTERS;
  put(app,
    h("h1", null, "What do you want to understand?"),
    h("form", { onsubmit: async (e) => {
      e.preventDefault(); btn.disabled = true;
      try { const r = await api("/api/sessions", { learner_id: learner, topic: topic.value.trim(), goal: goal.value, profile: full.checked ? "full" : "fast" }); go(`#/s/${r.session_id}/warmup`); }
      catch (err) { toast(err.message); btn.disabled = false; }
    } },
      h("div", { class: "ask" }, topic, btn),
      h("div", { class: "chips" }, ideas.map((t) => h("button", { type: "button", onclick: () => { topic.value = t; topic.focus(); } }, t))),
      h("details", null, h("summary", null, "Options"), h("label", null, "What is it for?", goal),
        h("label", { class: "tick" }, full, "Take longer and compare more versions"))),
    h("p", { class: "soft" }, "You get a short story, a podcast about it and a quick check, written for you from sources you can open. The story takes about two minutes to make."),
    st.due_reviews.length ? [h("h2", null, "Ready to review"), reviewList(st.due_reviews)] : null,
    st.sessions.length ? [h("h2", null, "Your lessons"), lessonList(st.sessions.slice(0, 5))] : null);
  topic.focus({ preventScroll: true });
}
const lessonList = (ss) => h("ul", { class: "list" }, ss.map((s) => h("li", null, h("a", { class: "item", href: `#/s/${s.id}/story` },
  h("b", null, cap(s.topic)), h("span", { class: "soft" }, s.status === "complete" ? `${s.mode === "review" ? "Review · " : ""}${day(s.created_at)}` : nice(s.status))))));
const reviewList = (rs) => h("ul", { class: "list" }, rs.map((r) => h("li", { class: "row between" },
  h("div", null, h("b", null, cap(r.label)), h("div", { class: "soft small" }, `Estimated chance you still remember it: ${pct(r.retrievability)}`)),
  h("button", { onclick: async () => { const x = await api(`/api/learners/${learner}/reviews/${r.concept}/start`, {}); go(`#/s/${x.session_id}/warmup`); } }, "Review"))));

/* ---------------------------------------------------------------- lesson */
const STEPS = [["warmup", "Warm up"], ["story", "Story"], ["listen", "Listen"], ["check", "Check"]];
// What the pipeline is doing, in words a learner would use, and roughly how far along it is.
const STAGES = { start: [.03, "Looking up sources"], learner: [.05, "Looking up sources"], council: [.2, "Checking the facts and planning how to explain it"], brief: [.42, "Writing warm-up questions"],
  prequestions: [.48, "Writing two versions of your story"], stories: [.52, "Writing two versions of your story"], story_selection: [.62, "Picking the better version"], story: [.72, "Writing your questions"],
  assessment: [.8, "Writing the podcast conversation"], podcast: [.82, "Writing the podcast conversation"], script: [.92, "Recording and mixing the podcast"], audio: [.95, "Recording and mixing the podcast"], record: [.99, "Finishing"] };
let L = null; // the open lesson

function leaveLesson() { if (!L) return; L.es?.close(); L.audio?.pause(); L = null; }
async function lessonPage(id, step) {
  if (L?.id !== id) {
    leaveLesson();
    L = { id, d: {}, events: [], at: 0, label: "Starting", running: true, warm: 0, check: 0, deferred: [] };
    try { L.d = await api(`/api/sessions/${id}`); L.running = L.d.status === "running"; }
    catch (e) { if (e.status !== 404) throw e; put(app, h("h1", null, "This lesson was interrupted"), h("p", null, "The server stopped while it was being made, so there is nothing to open."), h("a", { href: "#/" }, "Make a new one")); L = null; return; }
    normalise();
    if (L.running) listenForProgress();
  }
  L.step = STEPS.some(([k]) => k === step) ? step : "story";
  if (!ready(L.step)) L.step = "warmup";
  drawLesson();
}
/* Bring live events and the saved session into one shape. */
function normalise() {
  const d = L.d;
  if (d.story_view) d.story = d.story_view;
  d.script = d.selected_script || d.script;
  const a = d.answers || {}, next = (items) => { const i = (items || []).findIndex((q) => !a[q.id]); return i < 0 ? (items || []).length : i; };
  if (d.prequestions?.length && !L.warm) L.warm = next(d.prequestions);
  if (d.assessment?.length && !L.check) L.check = next(d.assessment);
}
function listenForProgress() {
  const me = L;
  me.es = new EventSource(`/api/sessions/${me.id}/events`);
  me.es.onmessage = async (m) => {
    const ev = JSON.parse(m.data);
    if (L !== me || ev.stage === "keepalive") return;
    const was = STEPS.map(([k]) => ready(k)).join();
    if (ev.council) me.events.push(ev.council);
    if (STAGES[ev.stage]) { const [p, label] = STAGES[ev.stage]; if (p >= me.at) { me.at = p; me.label = label; } }
    if (ev.stage === "brief") { me.d.brief = ev.brief; me.d.claims = ev.claims; }
    if (ev.stage === "prequestions") me.d.prequestions = ev.items;
    if (ev.stage === "story") me.d.story = ev.story;
    if (ev.stage === "assessment") me.d.assessment = ev.items;
    if (ev.stage === "script") me.d.script = ev.script;
    if (ev.audio?.available) me.d.audio = ev.audio;
    if (ev.stage === "done" || ev.stage === "error") {
      me.es.close(); me.running = false;
      const d = await api(`/api/sessions/${me.id}`).catch(() => ({ status: "error" }));
      if (L !== me) return;
      me.d = { ...me.d, ...d }; normalise();
    }
    // Never redraw what the learner is reading, answering or playing; only refresh the frame around it.
    const changed = was !== STEPS.map(([k]) => ready(k)).join();
    if (!me.running && (me.d.status === "blocked" || me.d.status === "error")) return drawLesson();
    if (me.waiting && (changed || ev.stage === "prequestions")) return drawLesson();
    drawFrame();
  };
}
const ready = (k) => ({ warmup: true, story: !!L.d.story, listen: !!(L.d.audio?.available || (!L.running && L.d.script)), check: !!L.d.assessment?.length }[k]);

function drawLesson() {
  put(app, h("div", { id: "frame" }), h("div", { id: "step" }));
  drawFrame();
  const box = $("#step"), d = L.d;
  L.waiting = false;
  if (d.status === "blocked") return put(box, h("h1", null, "I can't make this lesson"), h("p", null, d.blocked), h("a", { href: "#/" }, "Choose another topic"));
  if (d.status === "error") return put(box, h("h1", null, "This lesson couldn't be finished"), h("p", null, "Something failed while it was being made. Trying again usually works."), h("a", { href: "#/" }, "Start again"));
  ({ warmup: warmStep, story: storyStep, listen: listenStep, check: checkStep })[L.step](box);
  scrollTo(0, 0);
}
function drawFrame() {
  const f = $("#frame"); if (!f) return;
  const i = STEPS.findIndex(([k]) => k === L.step);
  storyNext();
  put(f,
    h("div", { class: "row between small" }, h("span", { class: "soft" }, cap(L.d.topic)), h("button", { class: "link small", onclick: openPanel }, "How this was made")),
    h("ol", { class: "steps" }, STEPS.map(([k, name], j) => h("li", null, h("button", { class: `${j < i ? "done" : ""} ${k === L.step ? "on" : ""}`, disabled: !ready(k), "aria-current": k === L.step ? "step" : null, onclick: () => go(`#/s/${L.id}/${k}`) }, name)))),
    L.running ? h("div", { class: "working small" }, h("span", null, `${L.label}…`), bar(L.at)) : null);
}
const nextButton = (k, label) => h("div", { class: "next" }, h("button", { onclick: () => go(`#/s/${L.id}/${k}`) }, label));

function warmStep(box) {
  const qs = L.d.prequestions || [];
  const waitStory = () => {
    L.waiting = true;
    put(box, h("h1", null, L.d.story ? "Your story is ready" : "Your story is on its way"),
      L.d.story ? nextButton("story", "Read the story") : h("p", { class: "soft" }, "It opens here as soon as it's written. The podcast follows a little later."));
    if (L.d.story) $("button", box).focus();
  };
  if (!qs.length) {
    L.waiting = true;
    if (!L.running) return waitStory();
    return put(box, h("h1", null, "Getting your lesson ready"), h("p", null, "In about a minute you'll get two quick questions to warm up. Guessing is fine: trying first makes the answer easier to remember."));
  }
  if (L.warm >= qs.length) return waitStory();
  question(box, qs[L.warm], { pre: true, count: `Warm-up ${L.warm + 1} of ${qs.length}`, done: () => { L.warm++; warmStep(box); } });
}

function storyStep(box) {
  const s = L.d.story;
  put(box, h("h1", null, s.title), s.disclaimer ? h("div", { class: "note warn small" }, s.disclaimer) : null,
    h("div", { class: `story ${L.d.delivery?.dyslexia_friendly ? "roomy" : ""}` }, paras(s.text)),
    s.fictional_elements?.length ? h("p", { class: "soft small" }, `Made up for this story: ${s.fictional_elements.join("; ")}.`) : null,
    s.facts?.length ? h("details", { ontoggle: (e) => e.target.open && signal("source_opened") }, h("summary", null, `Check the facts (${s.facts.length})`),
      h("p", { class: "small soft" }, "Open a source and decide for yourself whether it backs up the statement."),
      h("ol", { class: "facts" }, s.facts.map((f) => h("li", null, f.text, " ", f.citation?.url ? h("a", { href: f.citation.url, target: "_blank", rel: "noreferrer" }, f.citation.title) : h("span", { class: "soft" }, f.citation?.title),
        h("div", null, h("button", { class: "quiet", onclick: (e) => judge(f.id, "supports", e) }, "Backs it up"), h("button", { class: "quiet", onclick: (e) => judge(f.id, "does_not_support", e) }, "Doesn't")))))) : null,
    h("div", { class: "next row", id: "storyNext" }));
  storyNext();
  if (!L.read) { L.read = true; signal("story_read"); }
}
/* Kept separate so it can update while the learner is still reading. */
function storyNext() {
  const el = $("#storyNext"); if (!el) return;
  put(el, ready("listen") ? h("button", { onclick: () => go(`#/s/${L.id}/listen`) }, "Listen to the podcast") : L.running ? h("span", { class: "soft" }, "The podcast is still being recorded. A button will appear here when it's ready.") : null,
    ready("check") ? h("button", { class: "quiet", onclick: () => go(`#/s/${L.id}/check`) }, "Skip to the check") : null);
}
async function judge(id, verdict, e) {
  const box = e.target.parentElement;
  const r = await api(`/api/sessions/${L.id}/sources/evaluate`, { learner_id: L.d.learner_id, claim_id: id, verdict });
  put(box, h("span", { class: "small soft" }, verdict === "supports" ? `Checked. +${r.points} points` : `Sent to a reviewer. +${r.points} points`));
}

/* ---------------------------------------------------------------- lesson: podcast */
const ICON = { play: '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M7 4.5v15l12-7.5z"/></svg>', pause: '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M6 4.5h4v15H6zM14 4.5h4v15h-4z"/></svg>' };
function listenStep(box) {
  const { script: sc, audio: a } = L.d;
  const names = { host: sc.host.name, guest: sc.guest.name }, flat = sc.segments.flatMap((s) => s.turns);
  const lines = []; let k = 0;
  const transcript = sc.segments.map((s) => [h("div", { class: "chapter" }, s.title), s.turns.map((t) => {
    const i = k++, timed = a?.turns?.[i], words = timed?.words?.length ? timed.words : null;
    const spans = words ? words.map((w) => h("span", { "data-s": w.s }, w.w)) : [];
    const b = h("button", { class: `line ${t.speaker}`, disabled: !a?.available, title: "Play from here", onclick: () => jump(timed.start, true) }, h("b", null, names[t.speaker]),
      h("span", null, words ? spans.flatMap((x) => [x, " "]) : t.text, t.reaction && a?.reactions?.some((r) => r.turn_index === i) ? h("em", null, `(${names[t.speaker === "host" ? "guest" : "host"]}: ${t.reaction})`) : null));
    lines.push({ b, spans, timed }); return b;
  })]);
  if (!a?.available) return put(box, h("h1", null, sc.episode_title), h("div", { class: "note warn small" }, `No audio for this lesson: ${a?.reason || "it was not recorded"}. You can read the conversation instead.`), transcript, ready("check") ? nextButton("check", "Continue to the check") : null);

  L.audio ||= Object.assign(new Audio(a.url), { preload: "auto" });
  const au = L.audio, total = a.duration_s;
  const btn = h("button", { class: "play", "aria-label": "Play", html: ICON.play, onclick: () => (au.paused ? au.play() : au.pause()) });
  const pos = h("input", { type: "range", min: 0, max: total, step: .1, value: au.currentTime, "aria-label": "Position", oninput: () => jump(+pos.value) });
  const now = h("span", null, clock(au.currentTime)), chap = h("span", null, "");
  const think = h("div", { class: "think", hidden: true }, "Your turn. What do you think? The answer comes next.");
  const speed = h("select", { class: "speed", "aria-label": "Speed", onchange: () => (au.playbackRate = +speed.value) }, [.8, .9, 1, 1.15, 1.3].map((v) => h("option", { value: v, selected: v === (au.playbackRate || 1) }, `${v}×`)));
  function jump(t, play) { if (t < au.currentTime - 2 && au.currentTime > 3) signal(play ? "replay" : "seek_back", { to: t }); au.currentTime = t; if (play) au.play(); }
  let active = -1, pausedAt = 0;
  au.ontimeupdate = () => {
    const t = au.currentTime; pos.value = t; now.textContent = clock(t);
    const chs = a.chapters || []; chap.textContent = chs.filter((c) => c.start <= t).pop()?.title || "";
    const i = lines.findIndex(({ timed: x }) => x && t >= x.start - .1 && t < x.end + Math.max(.2, (x.gap_after_ms || 0) / 1000));
    if (i !== active) { lines[active]?.b.classList.remove("on"); lines[i]?.b.classList.add("on"); active = i; }
    const x = lines[i];
    if (x?.spans.length) { const w = x.spans.filter((s) => +s.dataset.s <= t).pop(); $(".now", box)?.classList.remove("now"); w?.classList.add("now"); }
    think.hidden = !(x && flat[i].beat === "think" && t > x.timed.end);
  };
  au.onplay = () => { btn.innerHTML = ICON.pause; btn.setAttribute("aria-label", "Pause"); if (pausedAt && Date.now() - pausedAt > 8000) signal("long_pause"); };
  au.onpause = () => { btn.innerHTML = ICON.play; btn.setAttribute("aria-label", "Play"); pausedAt = Date.now(); };
  au.onended = () => signal("audio_complete");
  au.onerror = () => toast("The audio file couldn't be loaded.");
  const open = sc.production?.transcript_first;
  put(box, h("h1", null, sc.episode_title),
    h("div", { class: "player" }, h("div", { class: "row" }, btn, h("div", { class: "scrub" }, pos, h("div", { class: "times small soft" }, now, chap, h("span", null, clock(total)))), speed), think),
    h("p", { class: "soft small", style: "margin-top:.8rem" }, `${names.host} and ${names.guest} are AI voices. `, h("a", { href: a.url, download: `${slug(sc.episode_title)}.${a.url.split(".").pop()}` }, "Download the episode")),
    h("details", { open: open || null }, h("summary", null, "Read along"), h("p", { class: "small soft" }, "Select a line to play from there."), transcript),
    ready("check") ? nextButton("check", "Continue to the check") : null);
  if (!au.paused) au.onplay();
  au.ontimeupdate();
}
async function signal(type, payload = {}) {
  if (!L) return;
  const topic = L.d.topic, lid = L.d.learner_id || learner;
  try {
    const r = await api(`/api/learners/${lid}/events`, { session_id: L.id, type, concept: slug(topic), label: topic, payload });
    if (r.clarifying_question) clarify(lid, r.clarifying_question);
  } catch (e) { console.warn(e); }
}
function clarify(lid, q) {
  const answer = (confused) => async () => { t.remove(); await api(`/api/learners/${lid}/clarify`, { concept: q.concept, confused }); toast(confused ? "Thanks. Your next lesson on this will explain it another way." : "Good to know."); };
  const t = h("div", { class: "toast q" }, q.text, h("div", { class: "row" }, h("button", { onclick: answer(true) }, "It was unclear"), h("button", { class: "quiet", onclick: answer(false) }, "I've got it")));
  $("#toasts").append(t);
}

/* ---------------------------------------------------------------- lesson: questions, one at a time */
function question(box, q, { pre, count, done }, attempt = 1) {
  const shown = Date.now(), open = q.format !== "mcq";
  const text = open ? h("textarea", { "aria-label": "Your answer", placeholder: "Explain it as if to a friend" }) : null;
  const sure = [["Guessing", 1], ["Fairly sure", 3], ["Certain", 5]];
  const out = h("div", { "aria-live": "polite" });
  const btn = h("button", { onclick: submit }, "Check my answer");
  put(box, h("div", { class: "q" }, h("p", { class: "soft small" }, count), h("h1", null, q.stem),
    open ? text : q.options.map((o, i) => h("label", { class: "opt" }, h("input", { type: "radio", name: "opt", value: i }), h("span", null, o))),
    h("div", { class: "sure row" }, h("span", { class: "soft" }, "How sure are you?"), h("span", { class: "seg" }, sure.map(([n, v]) => h("label", null, h("input", { type: "radio", name: "sure", value: v, checked: v === 3 }), n)))),
    btn, out));
  async function submit() {
    const pick = $("input[name=opt]:checked", box);
    if (open ? !text.value.trim() : !pick) return toast(open ? "Write a sentence or two first." : "Choose an answer first.");
    btn.disabled = true; btn.textContent = open ? "Reading your answer…" : "Checking…";
    let r;
    try { r = await api(`/api/sessions/${L.id}/answers`, { item_id: q.id, response: open ? text.value : +pick.value, confidence: +$("input[name=sure]:checked", box).value, latency_ms: Date.now() - shown, attempt }); }
    catch (e) { btn.disabled = false; btn.textContent = "Check my answer"; return toast(`${e.message}. Your answer wasn't saved; try again.`); }
    $$("input,textarea", box).forEach((x) => (x.disabled = true)); btn.remove();
    if (r.deferred_feedback) L.deferred.push({ stem: q.stem, text: r.deferred_feedback });
    if (r.session_outcome) L.d.outcome = r.session_outcome;
    (r.new_badges || []).forEach((b) => toast(`New badge: ${b.name}`, 5000));
    const cont = h("button", { onclick: done }, "Continue");
    put(out, h("div", { class: `note ${r.correct && !pre ? "good" : ""}` }, h("p", null, pre ? "Saved. Look out for the answer in the story." : r.feedback), r.missing?.length ? h("p", { class: "small" }, `To add: ${r.missing.join("; ")}`) : null),
      h("div", { class: "row" }, cont, r.can_retry && !pre ? h("button", { class: "quiet", onclick: () => question(box, q, { pre, count, done }, 2) }, "Try it again") : null));
    cont.focus();
  }
}
function checkStep(box) {
  const qs = L.d.assessment;
  if (L.check < qs.length) return question(box, qs[L.check], { count: `Question ${L.check + 1} of ${qs.length}`, done: () => { L.check++; checkStep(box); } });
  const o = L.d.outcome, a = L.d.answers, right = o ? Math.round(o.post_accuracy * qs.length) : a ? qs.filter((q) => a[q.id]?.score >= .6).length : null;
  if (!L.deferred.length) L.deferred = (L.d.prequestions || []).filter((q) => a?.[q.id]?.feedback).map((q) => ({ stem: q.stem, text: a[q.id].feedback }));
  put(box, h("h1", null, "Lesson finished"), right === null ? null : h("p", null, `You got about ${right} of ${qs.length} on the first try. I'll suggest a short review just before you're likely to forget it.`),
    L.deferred.length ? h("details", { open: true }, h("summary", null, "Answers to the warm-up"), L.deferred.map((x) => h("div", { class: "note small" }, h("b", null, x.stem), h("p", null, x.text)))) : null,
    h("h3", null, "How was this lesson?"), h("div", { class: "row" }, [["Not helpful", 1], ["Okay", 3], ["Really helpful", 5]].map(([n, v]) => h("button", { class: "quiet", onclick: async (e) => { await api(`/api/sessions/${L.id}/feedback`, { rating: v }); put(e.target.parentElement, h("span", { class: "soft" }, "Thanks. This shapes your next lesson.")); } }, n))),
    h("h2", null, "What next?"), h("div", { class: "row" }, h("a", { href: `#/teach/${encodeURIComponent(L.d.topic)}` }, "Explain it in your own words"), h("a", { href: "#/" }, "Learn something else"), h("a", { href: "#/progress" }, "See my progress")));
}

/* ---------------------------------------------------------------- "How this was made" */
function closePanel() { $("#panel").hidden = true; }
function openPanel() {
  const d = L.d, sj = d.story_judging, claims = d.evidence?.claims || d.claims || [], trace = d.council ? [...(d.council.trace || []), ...(sj?.trace || []), ...(d.script_judging?.trace || [])] : L.events, m = d.metrics;
  const b = d.brief, p = $("#panel"), win = sj?.decision?.winner;
  const x = h("button", { class: "quiet", onclick: closePanel }, "Close");
  put(p, h("div", { class: "row between" }, h("h2", { style: "margin:0" }, "How this was made"), x),
    h("p", { class: "soft small", style: "margin-top:.6rem" }, "A group of AI reviewers, the Evidence Council, checks the facts, plans the lesson and picks the best version."),
    claims.length ? h("details", { open: true }, h("summary", null, `Statements taken from sources (${claims.length})`), h("ol", { class: "small" }, claims.map((c) => h("li", null, c.text, " ", c.citation?.url ? h("a", { href: c.citation.url, target: "_blank", rel: "noreferrer" }, c.citation.title) : c.citation?.title, c.status === "contested" ? " (disputed by a reviewer)" : "")))) : null,
    b ? h("details", null, h("summary", null, "The plan for you"), h("p", null, b.big_idea), h("table", null, [["Story type", nice(b.narrative_form)], ["Depth", b.explanation_depth], ["Teaching approach", nice(b.strategy)], ["Goals", (b.learning_objectives || []).join("; ")], ["Common mix-ups", (b.misconceptions || []).join("; ") || "none found"]].map(([k, v]) => h("tr", null, h("th", null, k), h("td", null, v))),
      (b.narrative_elements || []).map((e) => h("tr", null, h("th", null, "Story element"), h("td", null, `${e.element}. Why: ${e.learning_function}`))))) : null,
    trace.length ? h("details", { open: !d.council || null }, h("summary", null, `The council's discussion (${trace.length} messages)`), trace.map((t) => h("div", { class: "say small" }, h("b", null, t.agent), t.text))) : null,
    sj && d.stories ? h("details", null, h("summary", null, `Versions that were compared (${d.stories.length})`), h("div", { class: "scroll" }, scoreTable(sj)), d.stories.map((s) => h("details", null, h("summary", null, `${s.id}: ${s.title}${s.id === win ? " (chosen)" : ""}`), paras(s.text),
      s.id !== win ? h("button", { class: "quiet", onclick: async (e) => { await api(`/api/sessions/${L.id}/feedback`, { preferred: s.id, rejected: win }); e.target.replaceWith(h("span", { class: "soft" }, "Saved. Your choice is kept as a human preference.")); } }, "I prefer this version") : null))) : null,
    m ? h("details", null, h("summary", null, "Time and effort"), h("p", { class: "small" }, `${Math.round(m.latency_s)} seconds, ${m.llm_calls} model calls.`), h("table", null, Object.entries(m.stage_latency_s || {}).filter(([, v]) => v > .5).map(([k, v]) => h("tr", null, h("td", null, cap(k.replace(/#\d+/, " (again)"))), h("td", { class: "num" }, `${v} s`)))),
      d.audio?.metrics ? h("details", null, h("summary", null, "Audio measurements"), h("pre", null, JSON.stringify(d.audio.metrics, null, 1))) : null) : null);
  p.hidden = false; x.focus();
}
function scoreTable(sj) {
  const ids = Object.keys(sj.scores), dims = Object.keys(sj.scores[ids[0]].dims);
  return h("table", null, h("tr", null, h("th", null, "Judges' average, 1 to 5"), ids.map((i) => h("th", { class: "num" }, i))), dims.map((k) => h("tr", null, h("td", null, cap(k)), ids.map((i) => h("td", { class: "num" }, sj.scores[i].dims[k])))),
    h("tr", null, h("td", null, "Overall, 0 to 1"), ids.map((i) => h("td", { class: "num" }, sj.scores[i].composite))));
}

/* ---------------------------------------------------------------- progress */
async function progressPage() {
  const [d, graph] = await Promise.all([api(`/api/learners/${learner}/state`), api(`/api/learners/${learner}/graph`)]);
  const s = d.state, g = d.gamification, cs = Object.values(s.k.concepts).filter((c) => c.observations > 0).sort((a, b) => b.mastery - a.mastery);
  const tune = (days) => h("button", { class: "quiet", onclick: async () => { await api(`/api/learners/${learner}/clock`, { days }); progressPage(); } }, `Skip ${days} day${days > 1 ? "s" : ""}`);
  put(app, h("h1", null, "My progress"),
    d.due_reviews.length ? [h("h2", null, "Ready to review"), reviewList(d.due_reviews)] : null,
    h("h2", null, "What I know"),
    cs.length ? h("ul", { class: "list" }, cs.map((c) => h("li", null, h("div", { class: "row between" }, h("b", null, cap(c.label)), h("span", { class: "soft small" }, c.next_review ? `Review ${c.next_review < s.now ? "now" : day(c.next_review)}` : "")), h("div", { style: "margin:.4rem 0" }, bar(c.mastery, c.mastery >= .8)),
      h("div", { class: "soft small" }, `${pct(c.mastery)} understood, based on ${c.observations} answer${c.observations > 1 ? "s" : ""}`, c.misconceptions.length ? `. To clear up: ${c.misconceptions[0]}` : "")))) : h("p", { class: "soft" }, "Finish a lesson's check and what you know will show up here."),
    h("h2", null, "Points and badges"), h("p", null, h("b", null, g.points), " points", g.badges.length ? `. Badges: ${g.badges.map((b) => b.name).join(", ")}` : ". No badges yet", "."),
    h("p", { class: "soft small" }, "You earn points for answering, explaining, fixing mistakes and checking sources, not for listening."),
    h("label", { class: "tick" }, h("input", { type: "checkbox", checked: !!d.consent.leaderboard, onchange: async (e) => { await api(`/api/learners/${learner}/consent`, { leaderboard: e.target.checked ? 1 : 0 }, "PUT"); progressPage(); } }), "Show me on the leaderboard"),
    g.leaderboard ? h("table", null, g.leaderboard.map((r) => h("tr", null, h("td", null, r.name), h("td", { class: "num" }, `${r.points} this week`)))) : null,
    d.sessions.length ? [h("h2", null, "All lessons"), lessonList(d.sessions)] : null,
    h("details", null, h("summary", null, "What PODSAGE thinks about how I learn"),
      h("table", null, [["Confidence", s.c.calibration_label === "unknown" ? "Not enough answers yet" : cap(s.c.calibration_label)], ["Engagement", pct(s.e.engagement)], ["Interests", s.p.interests.join(", ") || "none yet"],
        ["Reading level", `grade ${s.x.reading_grade}`], ["Support", s.x.accessibility.map(nice).join(", ") || "none chosen"], ["Story types that worked", Object.entries(d.bandit_affinity).sort((a, b) => b[1] - a[1]).map(([k]) => nice(k)).join(", ") || "still learning"]].map(([k, v]) => h("tr", null, h("th", null, k), h("td", null, v)))), knowledgeMap(graph)),
    h("details", null, h("summary", null, "Demo: skip ahead in time"), h("p", { class: "soft small" }, "Moves this learner's clock forward to show forgetting and spaced reviews."), h("div", { class: "row" }, tune(1), tune(7), tune(30))));
}
function knowledgeMap(g) {
  const ns = g.nodes || [], es = g.links || []; if (ns.length < 2) return null;
  const W = 660, H = 400, at = {}, esc = (s) => String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;");
  ns.forEach((n, i) => { const a = (2 * Math.PI * i) / ns.length - Math.PI / 2; const r = i % 2 ? 1 : .62; at[n.id] = [W / 2 + 250 * r * Math.cos(a), H / 2 + 165 * r * Math.sin(a)]; }); // two rings keep labels apart
  const col = { prerequisite: "#1d4ed8", semantic: "#b6bdc9", conflict: "#b45309" };
  return h("div", null, h("h3", null, "How the ideas connect"), h("div", { html: `<svg viewBox="0 0 ${W} ${H}" width="100%" role="img" aria-label="Map of concepts">${es.filter((e) => at[e.source] && at[e.target]).map((e) => { const [a, b] = at[e.source], [c, d] = at[e.target]; return `<line x1="${a}" y1="${b}" x2="${c}" y2="${d}" stroke="${col[e.type] || "#b6bdc9"}" stroke-width="1.5" ${e.type === "conflict" ? 'stroke-dasharray="5 4"' : ""}/>`; }).join("")}${ns.map((n) => { const [x, y] = at[n.id]; return `<circle cx="${x}" cy="${y}" r="8" fill="${n.kind === "belief" ? "#fff6e5" : n.mastery >= .6 ? "#0f7a4d" : n.mastery ? "#9db8ff" : "#fff"}" stroke="#5c6370"/><text x="${x}" y="${y + 23}" font-size="12" text-anchor="middle" fill="#16181d">${esc((n.label || n.id).slice(0, 30))}</text>`; }).join("")}</svg>` }),
    h("p", { class: "small soft" }, "Blue line: needed first. Grey line: related. Dashed line: a mix-up to clear up. Green dot: well understood."));
}

/* ---------------------------------------------------------------- teach it */
function teachPage(topic) {
  const concept = h("input", { required: true, value: topic, placeholder: "Photosynthesis" }), text = h("textarea", { required: true, rows: 8, placeholder: "Explain it as if to a friend who has never heard of it" }), audio = h("input", { type: "checkbox" }), btn = h("button", null, "Get feedback"), out = h("div", { "aria-live": "polite" });
  put(app, h("h1", null, "Teach it"), h("p", { class: "soft" }, "Explaining an idea is one of the best ways to find out whether you understand it."),
    h("form", { onsubmit: async (e) => {
      e.preventDefault(); btn.disabled = true; put(out, h("p", { class: "soft" }, audio.checked ? "Reading your explanation and recording the podcast. This takes about a minute…" : "Reading your explanation…"));
      try {
        const r = await api("/api/studio", { learner_id: learner, concept: concept.value, text: text.value, render_audio: audio.checked }), f = r.feedback;
        put(out, h("h2", null, "Feedback"), h("p", null, `Accuracy ${f.accuracy}/5, clarity ${f.clarity}/5, completeness ${f.completeness}/5. +${r.points} points.`),
          f.pii_removed ? h("div", { class: "note warn small" }, "I removed personal details such as an email address or phone number.") : null,
          h("h3", null, "What works"), h("ul", null, f.strengths.map((x) => h("li", null, x))), h("h3", null, "What to improve"), h("ul", null, f.suggestions.map((x) => h("li", null, x))),
          f.misconceptions.length ? [h("h3", null, "Possible mix-ups"), h("ul", null, f.misconceptions.map((x) => h("li", null, x)))] : null,
          r.audio?.available ? [h("h3", null, "Your podcast"), h("audio", { controls: true, src: r.audio.url, style: "width:100%" })] : r.audio ? h("p", { class: "soft" }, `The podcast couldn't be recorded: ${r.audio.reason}`) : null,
          h("p", { class: "soft small" }, "A person reviews your explanation before anyone else can see it."));
      } catch (err) { put(out, h("div", { class: "note warn" }, `${err.message}. Your text is still here; try again.`)); }
      btn.disabled = false;
    } }, h("label", null, "Topic", concept), h("label", null, "Your explanation", text), h("label", { class: "tick" }, audio, "Turn it into a podcast"), btn), out);
}

/* ---------------------------------------------------------------- lab (for researchers and reviewers) */
async function labPage(tab) {
  const health = await api("/api/health"), body = h("div");
  put(app, h("h1", null, "Lab"), h("p", { class: "soft" }, "For reviewers and researchers. Learners never need this page."),
    h("div", { class: "tabs" }, [["review", "Review queue"], ["evaluate", "Evaluation"]].map(([k, n]) => h("button", { class: k === tab ? "on" : "", onclick: () => go(`#/lab/${k}`) }, n))), body,
    h("p", { class: "soft small", style: "margin-top:3rem" }, `Language model: ${health.llm}. Voices: ${health.tts}. Sources stored: ${health.sources}.`));
  await (tab === "evaluate" ? labEvaluate(body) : labReview(body));
}
async function labReview(box) {
  const [q, st] = await Promise.all([api("/api/review"), api("/api/preferences/stats")]);
  const show = (p) => p.artifact?.text || p.text || p.artifact?.segments?.map((s) => s.turns.map((t) => `${t.speaker}: ${t.text}`).join("\n")).join("\n\n") || p.claim?.text || JSON.stringify(p, null, 1);
  put(box, h("p", null, q.length ? `${q.length} item${q.length > 1 ? "s" : ""} waiting. Items arrive here when judges disagree, a topic is sensitive, a learner disputes a source, or a learner writes something to share.` : "Nothing is waiting for review."),
    q.map((it) => {
      const fix = h("textarea", { rows: 3 }), rank = h("input", { placeholder: (it.payload.candidates || []).join(", ") });
      const save = (status) => async () => { await api(`/api/review/${it.id}/decision`, { status, correction: fix.value, ranking: rank.value.split(",").map((s) => s.trim()).filter(Boolean) }); toast("Saved"); labReview(box); };
      return h("div", { class: "card" }, h("b", null, `${cap(it.kind)}: ${it.payload.topic || it.payload.concept || ""}`), h("p", { class: "soft small" }, it.reason), h("pre", null, show(it.payload)),
        h("details", null, h("summary", null, "Correct or rank"), h("label", null, "Corrected text", fix), it.kind === "story" && it.payload.candidates?.length > 1 ? h("label", null, "Best to worst", rank) : null),
        h("div", { class: "row" }, h("button", { onclick: save("approved") }, "Approve"), h("button", { class: "quiet", onclick: save("corrected") }, "Save correction"), h("button", { class: "quiet", onclick: save("rejected") }, "Reject")));
    }),
    h("h2", null, "Preference data"), st.length ? h("table", null, h("tr", null, h("th", null, "From"), h("th", null, "About"), h("th", { class: "num" }, "Pairs")), st.map((r) => h("tr", null, h("td", null, r.source), h("td", null, r.kind), h("td", { class: "num" }, r.n)))) : h("p", { class: "soft" }, "None yet."),
    h("p", { class: "small" }, h("a", { href: "/api/preferences/export", target: "_blank" }, "Export human choices and learning outcomes"), " · ", h("a", { href: "/api/preferences/export?sources=council", target: "_blank" }, "Export AI council rankings (kept separate)")));
}
async function labEvaluate(box) {
  const [reps, ss, sum] = await Promise.all([api("/api/eval/reports"), api("/api/sessions"), api("/api/ratings/summary")]);
  const topic = h("input", { value: "photosynthesis", required: true }), audio = h("input", { type: "checkbox" }), log = h("pre", { hidden: true }), btn = h("button", null, "Run evaluation");
  const profs = [["young_novice", "10-year-old beginner"], ["teen_misconception", "Teenager with a misconception"], ["adult_expert", "Adult expert"], ["accessibility", "Learner who needs slower speech and simpler layout"]].map(([v, n]) => h("label", { class: "tick" }, h("input", { type: "checkbox", value: v, checked: true }), n));
  const done = ss.filter((s) => s.status === "complete" && !s.learner_id.startsWith("cf_")), pick = h("select", null, done.map((s) => h("option", { value: s.id }, `${cap(s.topic)}, ${day(s.created_at)}`)));
  const score = (name, v) => { const s = h("select", null, [1, 2, 3, 4, 5].map((n) => h("option", { selected: n === v }, n))); return [s, h("label", null, name, s)]; };
  const [nat, natL] = score("Podcast sounds natural", 3), [intl, intL] = score("Podcast is easy to understand", 4), [st, stL] = score("Story overall", 4);
  put(box, h("p", null, "Makes the same lesson for different learners from the same facts, then checks that the explanation adapts while the facts stay put. Takes roughly 3 minutes per learner."),
    h("form", { onsubmit: async (e) => {
      e.preventDefault(); btn.disabled = true; log.hidden = false; log.textContent = "Starting…";
      const { job_id } = await api("/api/eval/run", { topic: topic.value, profiles: profs.map((p) => $("input", p)).filter((i) => i.checked).map((i) => i.value), audio: audio.checked });
      const t = setInterval(async () => { const j = await api(`/api/eval/jobs/${job_id}`).catch(() => null); if (!j) return; log.textContent = `${j.log.join("\n")}\n${j.status === "running" ? "Working…" : j.error || "Finished"}`; if (j.status !== "running") { clearInterval(t); btn.disabled = false; if (box.isConnected) labEvaluate(box); } }, 3000);
    } }, h("label", null, "Topic", topic), h("fieldset", null, h("legend", null, "Learners"), profs), h("label", { class: "tick" }, audio, "Record the podcasts too"), btn), log,
    h("h2", null, "Rate an episode yourself"), done.length ? h("form", { onsubmit: async (e) => { e.preventDefault(); const r = (target, ratings) => api("/api/ratings", { session_id: pick.value, target, rater: learner, ratings }); await r("podcast", { naturalness: +nat.value, intelligibility: +intl.value }); await r("story", { overall: +st.value }); toast("Rating saved"); labEvaluate(box); } },
      h("label", null, "Episode", pick), h("div", { class: "cols" }, natL, intL, stL), h("button", { class: "quiet" }, "Save rating")) : h("p", { class: "soft" }, "Make a lesson first."),
    h("p", { class: "soft small" }, `${sum.n_ratings} ratings so far. Naturalness ${sum.podcast_mos.naturalness ?? "–"}, intelligibility ${sum.podcast_mos.intelligibility ?? "–"} (out of 5).`),
    h("h2", null, "Reports"), reps.length ? reps.map((r, i) => h("details", { open: i === 0 || null }, h("summary", null, r.name), h("div", { class: "scroll", html: md(r.markdown) }))) : h("p", { class: "soft" }, "No reports yet."));
}
/* Just enough Markdown for our own reports: headings, tables, code, bullets. */
function md(text) {
  const esc = (s) => s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/\*\*(.+?)\*\*/g, "<b>$1</b>").replace(/`(.+?)`/g, "<code>$1</code>"), L_ = text.split("\n");
  let out = "";
  for (let i = 0; i < L_.length; i++) {
    const l = L_[i];
    if (l.startsWith("```")) { const b = []; while (++i < L_.length && !L_[i].startsWith("```")) b.push(L_[i]); out += `<pre>${esc(b.join("\n"))}</pre>`; }
    else if (l.startsWith("|")) { const r = []; for (; L_[i]?.startsWith("|"); i++) if (!/^\|[-\s|:]+\|$/.test(L_[i])) r.push(L_[i]); i--; out += `<table>${r.map((x, k) => `<tr>${x.slice(1, -1).split("|").map((c) => (k ? `<td>${esc(c.trim())}</td>` : `<th>${esc(c.trim())}</th>`)).join("")}</tr>`).join("")}</table>`; }
    else if (/^#+ /.test(l)) out += `<h3>${esc(l.replace(/^#+ /, ""))}</h3>`;
    else if (l.trim()) out += `<p>${esc(l)}</p>`;
  }
  return out;
}
init();
