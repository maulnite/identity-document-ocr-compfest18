// Numbers come from artifacts/reports/reproduction.json, raw_image_diagnostic.json,
// models/name_ranker.json and experiments/catalog.json in this repository.

const tip = document.getElementById("tip");
function showTip(e, html) { tip.innerHTML = html; tip.classList.add("on"); moveTip(e); }
function moveTip(e) { tip.style.left = Math.min(e.clientX + 14, innerWidth - 280) + "px"; tip.style.top = (e.clientY + 14) + "px"; }
function hideTip() { tip.classList.remove("on"); }

/* ---------- pipeline steps ---------- */
const STEPS = [
  { t: "Clean the photo",
    plain: "Photos come from phones: too dark, washed out or huge. The photo is resized, and <b>dark or low-contrast photos get their contrast boosted</b> so the letters stand out.",
    tech: "Longest side capped at 1600 px. Three input variants: <b>raw, grayscale, grayscale + CLAHE</b>. The research run read all three; the image-only path uses raw by default, and <code>auto</code> switches to CLAHE when brightness &lt; 65 or contrast &lt; 30.",
    chips: ["OpenCV", "CLAHE", "Quality check"] },
  { t: "Find and read the text",
    plain: "One model <b>draws a box around every line of text</b>, a second model <b>reads what is inside each box</b>. Every line keeps its position and how sure the model was.",
    tech: "<b>PP-OCRv6 Medium</b> text detector (max side 960) and recogniser through RapidOCR on ONNX Runtime, 2 CPU threads. The research system used a hybrid with an <b>OpenOCR SVTRv2</b> recogniser. Output per line: text, confidence, 4-point box.",
    chips: ["PP-OCRv6", "SVTRv2 (research)", "ONNX Runtime"] },
  { t: "Recognise the document",
    plain: "Every document type keeps the name in a different place, so the system first works out <b>what kind of document this is</b> from the words, the layout and the machine-readable zone.",
    tech: "Evidence-driven routing on text, layout and MRZ cues. Routes include <b>MyKad, MRZ passports/IDs (TD3/TD1), EU driving licence, Chile, Czech, Spain, HK/mainland permit, Ukraine passport</b>, and an Unknown route that returns partial fields and asks for review.",
    chips: ["Layout routing", "MRZ", "9+ routes"] },
  { t: "Pick out the fields",
    plain: "A specialist for each document type picks the name, birth date and address. For Malaysian cards a small <b>trained model chooses which text lines are the name</b>. Birth dates in the MRZ are <b>verified with check digits</b>.",
    tech: "<b>RandomForest</b> (500 trees, depth 10) ranks 1–2 adjacent OCR lines using <b>15 features</b>: position, size, OCR confidence, letter/digit share, street keywords, distance from the ID-number line. Text and labels are never features. On an identity-disjoint holdout of 26 cards, name exact match went <b>15.4% → 46.2%</b>.",
    chips: ["scikit-learn", "RandomForest", "MRZ check digits"] },
  { t: "Return fields + evidence",
    plain: "The answer is the three fields, plus <b>everything a reviewer needs</b>: the text that was read, where it was, which route was used, and <b>why a person should double-check it</b>.",
    tech: "JSON with <code>name</code>, <code>birth_date</code>, <code>address</code>, <code>route</code>, <code>ocr_items</code> (text, confidence, box), <code>quality</code>, <code>needs_review</code>, <code>review_reasons</code> and latency. Confidence is not treated as the probability that a field is correct.",
    chips: ["Structured JSON", "Review reasons", "Human in the loop"] },
];
const panel = document.getElementById("stepPanel");
function renderStep(i) {
  const s = STEPS[i];
  panel.innerHTML = `<div><div class="tag">Step ${i + 1} · in plain words</div><h3>${s.t}</h3><p>${s.plain}</p></div>
    <div class="tech"><div class="tag">Technically</div><p>${s.tech}</p><div class="chips">${s.chips.map(c => `<span class="chip">${c}</span>`).join("")}</div></div>`;
  document.querySelectorAll(".step").forEach((b, j) => { b.classList.toggle("active", j === i); b.setAttribute("aria-selected", j === i); });
}
document.querySelectorAll(".step").forEach(b => b.addEventListener("click", () => renderStep(+b.dataset.step)));
renderStep(0);

/* ---------- field chart ---------- */
const FIELDS = [
  { k: "Name", v: 46.20, h: "Name exact match on 632 labeled photos." },
  { k: "Date of birth", v: 70.41, h: "Date of birth exact match on 632 labeled photos." },
  { k: "Address", v: 83.70, alt: 25.00, h: "All 632 rows. 520 documents have no address, and correctly leaving it empty counts as a match.", ha: "Only the 112 documents that actually show an address. Character similarity is about 83%, but every character must match." },
  { k: "All three at once", v: 37.66, h: "Full record exact match: name, birth date and address all exactly right." },
];
let addrMode = "all";
const fc = document.getElementById("fieldChart");
function renderFields() {
  fc.innerHTML = "";
  FIELDS.forEach(f => {
    const val = f.k === "Address" && addrMode === "present" ? f.alt : f.v;
    const help = f.k === "Address" && addrMode === "present" ? f.ha : f.h;
    const row = document.createElement("div");
    row.className = "hbar";
    row.innerHTML = `<span class="name">${f.k}</span><span class="track"><span class="fill" style="width:0"></span></span><span class="val">${val.toFixed(1)}%</span>`;
    const track = row.querySelector(".track");
    track.addEventListener("mousemove", e => showTip(e, `<b style="color:#fff">${f.k}: ${val.toFixed(2)}%</b><br>${help}`));
    track.addEventListener("mouseleave", hideTip);
    fc.appendChild(row);
    requestAnimationFrame(() => requestAnimationFrame(() => { row.querySelector(".fill").style.width = val + "%"; }));
  });
  document.getElementById("addrNote").innerHTML = addrMode === "all"
    ? "Address looks strong only because <b>520 of 632 documents have no address</b>, and leaving it empty counts as correct. Switch the toggle to see the hard case."
    : "On the <b>112 documents that do show an address</b>, only 1 in 4 is read exactly right. This is the weakest part of the system.";
}
document.querySelectorAll("[data-addr]").forEach(b => b.addEventListener("click", () => {
  addrMode = b.dataset.addr;
  document.querySelectorAll("[data-addr]").forEach(x => x.classList.toggle("on", x === b));
  renderFields();
}));
renderFields();

/* ---------- stage chart (line, values from reproduction.json) ---------- */
const STAGES = [
  { s: "Latin-name selection", m: 63.71, n: 40.51, d: 69.62, sim: 77.61 },
  { s: "Address formatting", m: 64.61, n: 40.51, d: 69.62, sim: 77.65 },
  { s: "Name-span ranking", m: 66.51, n: 46.20, d: 69.62, sim: 79.34 },
  { s: "Route peer refinement", m: 66.51, n: 46.20, d: 69.62, sim: 79.70 },
  { s: "Unknown-layout consensus", m: 66.77, n: 46.20, d: 70.41, sim: 81.28 },
];
(function stageChart() {
  const W = 520, H = 250, L = 40, R = 16, T = 18, B = 46, lo = 62, hi = 68;
  const x = i => L + i * (W - L - R) / (STAGES.length - 1);
  const y = v => T + (hi - v) / (hi - lo) * (H - T - B);
  let g = "";
  for (let v = lo; v <= hi; v += 2) g += `<line x1="${L}" x2="${W - R}" y1="${y(v)}" y2="${y(v)}"/>`;
  let ax = "";
  for (let v = lo; v <= hi; v += 2) ax += `<text x="${L - 8}" y="${y(v) + 4}" text-anchor="end">${v}%</text>`;
  STAGES.forEach((s, i) => ax += `<text x="${x(i)}" y="${H - 22}" text-anchor="middle">${i + 1}</text>`);
  ax += `<text x="${(L + W - R) / 2}" y="${H - 4}" text-anchor="middle">refinement stage</text>`;
  const path = STAGES.map((s, i) => `${i ? "L" : "M"}${x(i)},${y(s.m)}`).join(" ");
  let dots = "", hits = "";
  STAGES.forEach((s, i) => {
    dots += `<circle cx="${x(i)}" cy="${y(s.m)}" r="5" fill="#0f2e2a" stroke="#f8f9f4" stroke-width="2"/>`;
    hits += `<rect class="hit" data-i="${i}" x="${x(i) - 40}" y="${T}" width="80" height="${H - T - B}"/>`;
  });
  const lab = `<text class="vl" x="${x(0)}" y="${y(STAGES[0].m) + 20}" text-anchor="middle">63.7%</text>
               <text class="vl" x="${x(4)}" y="${y(STAGES[4].m) - 12}" text-anchor="end">66.8%</text>`;
  const el = document.getElementById("stageChart");
  el.innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Macro Field EM rises from 63.7% to 66.8% over five stages">
    <g class="grid">${g}</g><g class="axis">${ax}</g>
    <path d="${path}" fill="none" stroke="#0f2e2a" stroke-width="2"/>${dots}${lab}${hits}</svg>`;
  el.querySelectorAll(".hit").forEach(r => {
    const s = STAGES[+r.dataset.i];
    r.addEventListener("mousemove", e => showTip(e, `<b style="color:#fff">${+r.dataset.i + 1}. ${s.s}</b><br>Macro Field EM ${s.m.toFixed(2)}%<br>Name ${s.n.toFixed(2)}% · DOB ${s.d.toFixed(2)}%<br>Edit similarity ${s.sim.toFixed(2)}%`));
    r.addEventListener("mouseleave", hideTip);
  });
})();

/* ---------- experiment timeline ---------- */
const EXP = [
  [1, "frozen_inputs", "Hybrid OCR and identity linking", "OCR on three versions of each photo, plus a Siamese network to link photos of the same person."],
  [2, "historical_source", "Visual document linking", "DINOv2 image features as extra evidence that two photos show the same identity."],
  [3, "historical_source", "Face identity evidence", "YOLO face detection + ArcFace embeddings for identity linking."],
  [4, "historical_source", "Fuzzy address consensus", "Merge address guesses from several photos by fuzzy and embedding agreement."],
  [5, "historical_source", "Address region OCR", "Re-read only the area where the address usually sits."],
  [6, "historical_source", "Weak address-span selection", "Choose address lines with weak supervision."],
  [7, "historical_source", "Address template audit", "Audit layout templates and the address errors left over."],
  [8, "historical_source", "Supervised address ranking", "A trained ranker for MyKad address candidates."],
  [9, "historical_source", "Address format consensus", "Normalise address formatting by agreement between candidates."],
  [10, "historical_source", "Visual evidence guard", "Reject a repair when the OCR evidence for it is weak."],
  [11, "historical_source", "Guarded format consensus", "Format repair combined with the evidence guard."],
  [12, "historical_source", "Targeted address re-OCR", "GPU re-recognition of address candidates."],
  [13, "historical_source", "Format-only guard", "Only allow changes to spacing and separators."],
  [14, "historical_source", "Malaysian address re-OCR", "Extend targeted re-OCR to Malaysian address cards."],
  [15, "frozen_inputs", "Document-layout specialists", "Parsers per country and layout, field proposals and targeted OCR."],
  [16, "historical_source", "Generic peer consensus", "Leave-one-out voting between photos of the same identity."],
  [17, "historical_source", "Spanish name components", "Vote on each part of Spanish double surnames separately."],
  [18, "historical_source", "Chilean birth-date consensus", "Cross-photo birth-date voting for Chilean IDs."],
  [19, "historical_source", "Extended template consensus", "Extend route-specific peer voting to more layouts."],
  [20, "frozen_inputs", "Permit and Ukraine consensus", "The frozen checkpoint the final chain starts from."],
  [21, "historical_source", "Latin-name prototype", "Explore choosing the Latin spelling when a name has two scripts."],
  [22, "reproduced", "Latin-name selection", "Route-specific gate with a non-regression check."],
  [23, "reproduced", "Address formatting", "Fix MyKad label and house-number separators (NO.12 → NO 12)."],
  [24, "reproduced", "Name-span ranking", "RandomForest over one- or two-line OCR candidates."],
  [25, "reproduced", "Route peer refinement", "Fuzzy leave-one-out name medoids on two routes."],
  [26, "reproduced", "Unknown-layout consensus", "Peer name and birth-date medoids for unknown generic IDs."],
];
const STL = { reproduced: "Reproduced", frozen_inputs: "Frozen input", historical_source: "History" };
const tl = document.getElementById("timeline");
tl.innerHTML = EXP.map(([n, st, t, d]) => `<li class="tl" data-st="${st}"><span class="n">${String(n).padStart(2, "0")}</span><div><h4>${t}</h4><p>${d}</p></div><span class="st ${st}">${STL[st]}</span></li>`).join("");
document.querySelectorAll("[data-f]").forEach(b => b.addEventListener("click", () => {
  document.querySelectorAll("[data-f]").forEach(x => x.classList.toggle("on", x === b));
  tl.querySelectorAll(".tl").forEach(li => li.classList.toggle("hide", b.dataset.f !== "all" && li.dataset.st !== b.dataset.f));
}));

/* ---------- live demo ----------
   Online (GitHub Pages) the page calls the Hugging Face Space through the Gradio JS client.
   When served by web/server.py (local preview) it uses the same-origin /api instead. */
const SPACE_URL = "https://maulnite-identity-document-ocr.hf.space";
let backend = null;
async function pickBackend() {
  if (backend) return backend;
  try {
    const r = await fetch("api/health", { cache: "no-store" });
    if (r.ok && (r.headers.get("content-type") || "").includes("json")) return (backend = "local");
  } catch (e) { /* static hosting */ }
  return (backend = "space");
}
async function readDocument(blob, prep) {
  if ((await pickBackend()) === "local") {
    const form = new FormData();
    form.append("image", blob, "image.png"); form.append("preprocess", prep);
    const r = await fetch("api/read", { method: "POST", body: form });
    const data = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(data.detail || `Server error ${r.status}`);
    return data;
  }
  // Plain Gradio REST API (no cookies, so cross-origin calls from GitHub Pages are allowed).
  const up = new FormData();
  up.append("files", blob, "image.png");
  const ur = await fetch(`${SPACE_URL}/gradio_api/upload`, { method: "POST", body: up });
  if (!ur.ok) throw new Error(`upload failed (${ur.status})`);
  const [path] = await ur.json();
  const cr = await fetch(`${SPACE_URL}/gradio_api/call/read`, {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ data: [{ path, meta: { _type: "gradio.FileData" } }, prep] }),
  });
  if (!cr.ok) throw new Error(`request failed (${cr.status})`);
  const { event_id } = await cr.json();
  const text = await (await fetch(`${SPACE_URL}/gradio_api/call/read/${event_id}`)).text();
  const done = text.match(/event: complete\ndata: (.*)/);
  if (!done) {
    const err = text.match(/event: error\ndata: (.*)/);
    let msg = "the OCR server did not return a result";
    try { msg = JSON.parse(err[1]) || msg; } catch (e) { /* keep default */ }
    throw new Error(typeof msg === "string" ? msg : JSON.stringify(msg));
  }
  return JSON.parse(done[1])[0];
}

(function demo() {
  const $ = id => document.getElementById(id);
  const run = $("run"), status = $("status"), canvas = $("canvas"), ctx = canvas.getContext("2d");
  const wrap = canvas.parentElement, busy = $("busy"), busyText = $("busyText");
  let blob = null, img = null, prep = "raw", timer = null;

  function setImage(b, label) {
    blob = b;
    const url = URL.createObjectURL(b);
    const im = new Image();
    im.onload = () => { img = im; draw([]); run.disabled = false; status.textContent = label + " ready. Press Read document."; clearResult(); };
    im.src = url;
  }
  function draw(lines) {
    if (!img) return;
    const scale = Math.min(1, 1400 / Math.max(img.width, img.height));
    canvas.width = Math.round(img.width * scale); canvas.height = Math.round(img.height * scale);
    ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
    wrap.classList.add("has-img");
    const k = scale * (img.width / (window._srvW || img.width));
    ctx.lineWidth = Math.max(2, canvas.width / 450);
    lines.forEach(l => {
      ctx.beginPath();
      l.bbox.forEach(([x, y], i) => i ? ctx.lineTo(x * k, y * k) : ctx.moveTo(x * k, y * k));
      ctx.closePath();
      ctx.fillStyle = "rgba(155,220,170,0.28)"; ctx.fill();
      ctx.strokeStyle = "#0f2e2a"; ctx.stroke();
    });
  }
  function clearResult() {
    document.querySelectorAll("#fields td").forEach(td => { td.textContent = "—"; td.classList.add("empty"); });
    $("reasons").innerHTML = ""; $("lines").innerHTML = ""; $("linesSum").textContent = "All text lines";
  }
  function select(btn) {
    document.querySelectorAll("#specimens button").forEach(b => b.classList.toggle("on", b === btn));
    $("drop").classList.remove("on");
  }

  document.querySelectorAll("#specimens button").forEach(btn => btn.addEventListener("click", async () => {
    select(btn);
    const r = await fetch(btn.dataset.src);
    setImage(await r.blob(), btn.querySelector("span").textContent);
  }));
  const drop = $("drop"), file = $("file");
  function useFile(f) {
    if (!f || !f.type.startsWith("image/")) { status.textContent = "Please choose an image file."; return; }
    if (f.size > 8 * 1024 * 1024) { status.textContent = "That image is larger than 8 MB."; return; }
    select(null); drop.classList.add("on"); setImage(f, "Your image");
  }
  file.addEventListener("change", () => useFile(file.files[0]));
  ["dragenter", "dragover"].forEach(ev => drop.addEventListener(ev, e => { e.preventDefault(); drop.classList.add("over"); }));
  ["dragleave", "drop"].forEach(ev => drop.addEventListener(ev, e => { e.preventDefault(); drop.classList.remove("over"); }));
  drop.addEventListener("drop", e => useFile(e.dataTransfer.files[0]));
  document.querySelectorAll("#prep button").forEach(b => b.addEventListener("click", () => {
    prep = b.dataset.v; document.querySelectorAll("#prep button").forEach(x => x.classList.toggle("on", x === b));
  }));

  run.addEventListener("click", async () => {
    if (!blob) return;
    run.disabled = true; clearResult(); draw([]);
    const t0 = Date.now();
    busy.classList.add("on");
    timer = setInterval(() => {
      const s = Math.round((Date.now() - t0) / 1000);
      busyText.innerHTML = `Reading the document… ${s}s<br><small style="font-weight:500">Free CPU server: a run can take up to a minute, longer if the server was asleep.</small>`;
    }, 500);
    try {
      const data = await readDocument(blob, prep);
      window._srvW = data.width;
      draw(data.lines);
      document.querySelectorAll("#fields td").forEach(td => {
        const v = data[td.dataset.f]; td.textContent = v || "not found"; td.classList.toggle("empty", !v);
      });
      $("reasons").innerHTML = `<b>Why a person should still check it</b><ul>${data.review_reasons.map(x => `<li>${x}</li>`).join("")}</ul>`;
      $("linesSum").textContent = `All ${data.lines.length} text lines the model read`;
      $("lines").innerHTML = data.lines.map(l => `<li>${l.text.replace(/</g, "&lt;")} <span>${l.confidence.toFixed(2)}</span></li>`).join("");
      status.textContent = `Done: ${data.lines.length} text lines in ${(data.latency_ms / 1000).toFixed(1)} s of model time.`;
    } catch (e) {
      status.textContent = (e && e.message === "Failed to fetch") ? "Could not reach the OCR server." : ("Something went wrong: " + ((e && (e.message || e.title)) || "the OCR server did not answer") + ". If the server was asleep, try again in a minute.");
    } finally {
      clearInterval(timer); busy.classList.remove("on"); run.disabled = false;
    }
  });
})();
