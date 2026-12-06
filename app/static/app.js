"use strict";
const $ = (s) => document.querySelector(s);
const esc = (v) => String(v ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
let ME = null, WS = null, PAGE = 1, SOUND = true, streamOn = false;

async function api(path, opts = {}) {
  const r = await fetch(path, { credentials: "same-origin", headers: { "Content-Type": "application/json" }, ...opts });
  if (r.status === 401) { showLogin(); throw new Error("401"); }
  if (!r.ok) { let m = r.statusText; try { m = (await r.json()).detail || m; } catch (_) {} throw new Error(m); }
  return r.json();
}

// ---------- auth
function showLogin() { $("#login").classList.remove("hidden"); }
$("#loginForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  const f = new FormData(e.target);
  try {
    ME = await api("/api/login", { method: "POST", body: JSON.stringify({ username: f.get("username"), password: f.get("password") }) });
    $("#login").classList.add("hidden"); $("#loginErr").textContent = ""; init();
  } catch (err) { $("#loginErr").textContent = err.message; }
});
$("#logoutBtn").onclick = async () => { await api("/api/logout", { method: "POST" }); location.reload(); };

// ---------- tabs
document.querySelectorAll("nav button").forEach((b) => b.onclick = () => {
  document.querySelectorAll("nav button").forEach((x) => x.classList.toggle("active", x === b));
  document.querySelectorAll(".tab").forEach((t) => t.classList.toggle("hidden", t.id !== "tab-" + b.dataset.tab));
  if (b.dataset.tab === "history") loadEvents();
  if (b.dataset.tab === "settings") loadSettings();
  if (b.dataset.tab === "evaluation") loadEvaluation();
});

// ---------- websocket
function connectWS() {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  WS = new WebSocket(`${proto}://${location.host}/ws/alerts`);
  WS.onmessage = (m) => {
    const d = JSON.parse(m.data);
    if (d.type === "status") renderStatus(d);
    else if (d.type === "alert") onAlert(d);
    else if (d.type === "suspect") onSuspect(d);
    else if (d.type === "system") onSystem(d);
    else if (d.type === "ack") { $("#alertBanner").classList.add("hidden"); loadRecent(); }
  };
  WS.onclose = () => setTimeout(connectWS, 2000);
}
setInterval(() => WS && WS.readyState === 1 && WS.send("ping"), 20000);

function renderStatus(s) {
  $("#camState").textContent = s.state + (s.source ? ` (${s.source.split(/[\\/]/).pop()})` : "");
  $("#fps").textContent = s.running ? s.fps.toFixed(1) : "—";
  $("#e2e").textContent = s.running ? `${s.e2e_ms} ms` : "—";
  $("#lat").textContent = s.running ? `${s.pose_ms} / ${s.cls_ms} ms` : "—";
  $("#queue").textContent = s.running && s.queue_ms != null ? `${s.queue_ms} ms` : "—";
  $("#camErr").textContent = s.error || "";
  const tr = s.tracks || [];
  $("#nTracks").textContent = tr.length;
  $("#tracks").innerHTML = tr.length ? tr.map((t) => `
    <div class="t"><b>#${t.track_id}</b><span class="pill ${esc(t.level || t.state)}" title="trạng thái máy: ${esc(t.state)}">${esc(t.level || t.state)}</span>
      <div class="bar"><div style="width:${t.p == null ? 0 : (t.p * 100).toFixed(0)}%"></div></div>
      <span>${t.p == null ? "–" : t.p.toFixed(2)}</span></div>`).join("")
    : '<p class="muted">Không có ai trong khung hình.</p>';
  const running = s.running || s.state === "SYSTEM_ERROR";
  if (running && !streamOn) { $("#stream").src = "/api/stream/" + s.camera_id + "?t=" + Date.now(); streamOn = true; }
  if (!running && streamOn) { streamOn = false; }
  $("#noStream").classList.toggle("hidden", running);
  renderCamBar(s);
}

// ---------- thanh camera trên Dashboard
let CAM = null;
function sourceLabel(src) {
  if (src == null || src === "") return "Chưa kết nối camera";
  const m = String(src).match(/^https?:\/\/([\d.A-Za-z-]+):4747\/(video|mjpegfeed)/);
  if (m) return `📱 Điện thoại ${m[1]}`;
  if (/^\d+$/.test(String(src))) return `💻 Webcam ${src}`;
  if (/^(rtsp|https?):\/\//i.test(src)) return `📡 ${src}`;
  return `🎞 ${String(src).split(/[\\/]/).pop()}`;
}
function renderCamBar(s) {
  CAM = s;
  const admin = ME && ME.role === "admin";
  const on = s.running || s.state === "SYSTEM_ERROR";
  const stateTxt = { RUNNING: "đang chạy", SYSTEM_ERROR: "mất kết nối — đang thử lại", ENDED: "hết video", STOPPED: "đã dừng" };
  $("#camLabel").textContent = s.source ? `${sourceLabel(s.source)} · ${stateTxt[s.state] || s.state}` +
    (s.rotate ? ` · xoay ${s.rotate}°` : "") : "Chưa kết nối camera";
  $("#camDot").className = "dot " + (s.state === "RUNNING" ? "on" : s.state === "SYSTEM_ERROR" ? "err" : "");
  $("#rotBtn").classList.toggle("hidden", !(admin && on));
  $("#stopCam").classList.toggle("hidden", !(admin && on));
  $("#openConnect").textContent = on ? "Đổi camera" : "Kết nối camera";
  renderRec(s.recording || { recording: false }, admin && s.state === "RUNNING");
}
$("#rotBtn").onclick = async () => {
  const r = (((CAM && CAM.rotate) || 0) + 90) % 360;
  try { renderCamBar(await api("/api/cameras", { method: "POST", body: JSON.stringify({ action: "rotate", rotate: r }) })); }
  catch (e) { alert(e.message); }
};
$("#stopCam").onclick = async () => {
  try { renderStatus(await api("/api/cameras", { method: "POST", body: JSON.stringify({ action: "stop" }) })); } catch (_) {}
};

// ---------- ghi clip thử nghiệm
let REC = { recording: false }, SCEN = null;
const REC_HOW = {
  FALL: "Đứng yên ~3 giây → <b>ngã lên nệm</b> → <b>nằm yên ≥ 5 giây</b> → đứng dậy → bấm <b>Dừng ghi</b>. Mỗi clip đúng 1 cú ngã.",
  ADL: "Đứng yên ~3 giây → làm động tác → giữ ~5 giây → trở lại bình thường → bấm <b>Dừng ghi</b>. <b>Không</b> ngã trong clip này.",
  NORMAL: "Sinh hoạt tự nhiên 10–30 phút (đi lại, ngồi, dọn dẹp, dùng điện thoại…), <b>không ngã</b>. Dùng để đo báo động giả/giờ.",
};
const LABEL_VI = { FALL: "Ngã", ADL: "Dễ nhầm (không ngã)", NORMAL: "Sinh hoạt dài" };
const mmss = (x) => `${String(Math.floor(x / 60)).padStart(2, "0")}:${String(Math.floor(x % 60)).padStart(2, "0")}`;
function renderRec(r, canRec) {
  REC = r;
  $("#recBtn").classList.toggle("hidden", !(canRec || r.recording));
  $("#recBtn").textContent = r.recording ? "⏹ Dừng ghi" : "⏺ Ghi clip";
  $("#recBtn").classList.toggle("danger", !!r.recording);
  $("#recBadge").classList.toggle("hidden", !r.recording);
  if (r.recording) {
    $("#recTime").textContent = mmss(r.seconds || 0);
    $("#recBadge").title = `${r.scenario_name} · ${r.frames} frame` + (r.dropped ? ` · bỏ ${r.dropped}` : "");
  }
  $("#rotBtn").disabled = !!r.recording;
}
async function loadScenarios() {
  if (SCEN) return SCEN;
  const d = await api("/api/recordings");
  SCEN = d.scenarios;
  const groups = ["FALL", "ADL", "NORMAL"].map((L) => `<optgroup label="${LABEL_VI[L]}">` +
    SCEN.filter((x) => x.label === L).map((x) => `<option value="${esc(x.id)}">${esc(x.name)}</option>`).join("") + "</optgroup>");
  $("#rScenario").innerHTML = groups.join("");
  return SCEN;
}
function showHow() {
  const sc = (SCEN || []).find((x) => x.id === $("#rScenario").value);
  $("#rHow").innerHTML = sc ? `<span class="pill ${sc.label === "FALL" ? "ALERT" : "INFO"}">${LABEL_VI[sc.label]}</span> ${REC_HOW[sc.label]}` : "";
}
$("#rScenario").onchange = showHow;
$("#recBtn").onclick = async () => {
  if (REC.recording) {
    try {
      const d = await api("/api/recordings", { method: "POST", body: JSON.stringify({ action: "stop" }) });
      renderRec({ recording: false }, true);
      const sv = d.saved || {};
      if (!sv.empty) alert(`Đã lưu clip ${sv.stem || ""} (${sv.duration_s ?? "?"} s, ${sv.n_frames ?? "?"} frame).` +
        `\nCảnh báo lúc ghi: ${(sv.alerts_live || []).length}.\nXem ở tab Đánh giá → Clip thử nghiệm.`);
    } catch (e) { alert(e.message); }
    return;
  }
  try { await loadScenarios(); } catch (e) { alert(e.message); return; }
  $("#rErr").textContent = ""; showHow();
  $("#recDlg").classList.remove("hidden"); $("#rScenario").focus();
};
const closeRec = () => $("#recDlg").classList.add("hidden");
$("#rClose").onclick = closeRec;
$("#recDlg").addEventListener("click", (e) => { if (e.target.id === "recDlg") closeRec(); });
document.addEventListener("keydown", (e) => { if (e.key === "Escape" && !$("#recDlg").classList.contains("hidden")) closeRec(); });
$("#rGo").onclick = async () => {
  if (!$("#rConsent").checked) { $("#rErr").textContent = "Cần xác nhận người trong hình đã đồng ý."; return; }
  try {
    const r = await api("/api/recordings", { method: "POST", body: JSON.stringify({
      action: "start", scenario: $("#rScenario").value, note: $("#rNote").value, consent: true }) });
    renderRec(r, true); closeRec();
  } catch (e) { $("#rErr").textContent = e.message; }
};
async function loadRecordings() {
  const d = await api("/api/recordings");
  const admin = ME && ME.role === "admin";
  const rows = d.recordings || [];
  $("#recTable").innerHTML = rows.length ? "<tr><th>Clip</th><th>Kịch bản</th><th>Nhãn</th><th>Thời lượng</th><th>FPS</th><th>Cảnh báo lúc ghi</th><th></th></tr>" +
    rows.map((r) => `<tr><td>${esc(r.stem)}</td><td>${esc(r.scenario_name)}${r.note ? `<br><span class="muted small">${esc(r.note)}</span>` : ""}</td>
      <td><span class="pill ${r.label === "FALL" ? "ALERT" : "INFO"}">${esc(LABEL_VI[r.label] || r.label)}</span></td>
      <td>${mmss(r.duration_s || 0)}</td><td>${r.fps_est ?? ""}</td>
      <td>${(r.alerts_live || []).length}${r.label === "FALL" ? ((r.alerts_live || []).length ? " ✓" : " ✗ bỏ sót") : ((r.alerts_live || []).length ? " ✗ báo nhầm" : " ✓")}</td>
      <td>${admin ? `<button class="ghost small" data-del="${esc(r.stem)}">Xóa</button>` : ""}</td></tr>`).join("")
    : "<tr><td class=\"muted\">Chưa có clip nào.</td></tr>";
  document.querySelectorAll("#recTable [data-del]").forEach((b) => b.onclick = async () => {
    if (!confirm(`Xóa clip ${b.dataset.del}? Không khôi phục được.`)) return;
    try { await api("/api/recordings/" + encodeURIComponent(b.dataset.del), { method: "DELETE" }); loadRecordings(); } catch (e) { alert(e.message); }
  });
  try {
    const ev = await api("/api/recordings/eval");
    $("#recEval").innerHTML = ev && ev.summary ? `<p class="small"><b>Lần đánh giá gần nhất</b> (${esc(ev.created)}): ` +
      `ngã bắt được <b>${ev.summary.fall_detected}/${ev.summary.n_fall}</b> · clip dễ nhầm bị báo <b>${ev.summary.adl_with_fp}/${ev.summary.n_adl}</b> · ` +
      `báo động giả <b>${ev.summary.fa_per_hour ?? "—"}</b>/giờ trên ${ev.summary.neg_hours} giờ không ngã.</p>` : "";
  } catch (_) { $("#recEval").innerHTML = ""; }
}

// ---------- trình kết nối camera
let CKIND = "phone", CROT = 0, CIMG = null;
const IP_RE = /^[A-Za-z0-9.-]+$/;
function setKind(k) {
  CKIND = k;
  document.querySelectorAll("#connect .choice").forEach((b) => {
    b.classList.toggle("active", b.dataset.kind === k); b.setAttribute("aria-selected", b.dataset.kind === k);
  });
  document.querySelectorAll("#connect .pane").forEach((p) => p.classList.toggle("hidden", p.dataset.pane !== k));
  $("#cPreviewBox").classList.add("hidden"); CIMG = null; $("#cMsg").textContent = ""; $("#cMsg").className = "muted small";
}
document.querySelectorAll("#connect .choice").forEach((b) => b.onclick = () => setKind(b.dataset.kind));
function setRot(r) {
  CROT = r;
  document.querySelectorAll("#connect .seg button").forEach((b) => {
    const on = Number(b.dataset.rot) === r; b.classList.toggle("active", on); b.setAttribute("aria-checked", on);
  });
  drawPreview();
}
document.querySelectorAll("#connect .seg button").forEach((b) => b.onclick = () => setRot(Number(b.dataset.rot)));
function drawPreview() {
  if (!CIMG) return;
  const c = $("#cCanvas"), ctx = c.getContext("2d"), w = CIMG.naturalWidth, h = CIMG.naturalHeight;
  const swap = CROT === 90 || CROT === 270;
  c.width = swap ? h : w; c.height = swap ? w : h;
  ctx.save(); ctx.translate(c.width / 2, c.height / 2); ctx.rotate(CROT * Math.PI / 180);
  ctx.drawImage(CIMG, -w / 2, -h / 2); ctx.restore();
}
function cSource() {
  if (CKIND === "webcam") return $("#cCam").value;
  if (CKIND === "video") return $("#cVideo").value;
  const ip = $("#cIp").value.trim().replace(/^https?:\/\//, "").replace(/[:/].*$/, "");
  const port = $("#cPort").value.trim();
  if (!ip || !IP_RE.test(ip)) throw new Error("Nhập WiFi IP hiện trong app DroidCam (ví dụ 192.168.1.165).");
  if (port && !/^\d+$/.test(port)) throw new Error("Port chỉ gồm chữ số (mặc định 4747).");
  return "droidcam:" + ip + (port && port !== "4747" ? ":" + port : "");
}
function cMsg(t, cls = "muted") { $("#cMsg").textContent = t; $("#cMsg").className = cls + " small"; }
async function openConnect() {
  let d = { videos: [], prefs: {} };
  try { d = await api("/api/cameras"); } catch (_) {}
  $("#cVideo").innerHTML = d.videos.map((v) => `<option value="${esc(v.path)}">${esc(v.name)}</option>`).join("")
    || '<option value="">(chưa có video mẫu)</option>';
  const p = d.prefs || {}, src = String(p.source || "");
  if (p.droid_ip) { const [ip, port] = String(p.droid_ip).split(":"); $("#cIp").value = ip; $("#cPort").value = port || ""; }
  $("#cAuto").checked = p.autoconnect !== false;
  setKind(src.startsWith("droidcam:") || !src ? "phone" : /^\d+$/.test(src) ? "webcam" : "video");
  if (/^\d+$/.test(src)) $("#cCam").value = src;
  if (CKIND === "video" && src) $("#cVideo").value = src;
  setRot(Number(p.rotate || 0));
  $("#connect").classList.remove("hidden");
  (CKIND === "phone" ? $("#cIp") : $("#cGo")).focus();
}
function closeConnect() { $("#connect").classList.add("hidden"); }
["#openConnect", "#openConnect2", "#openConnect3"].forEach((id) => $(id).onclick = openConnect);
$("#cClose").onclick = closeConnect;
$("#connect").addEventListener("click", (e) => { if (e.target.id === "connect") closeConnect(); });
document.addEventListener("keydown", (e) => { if (e.key === "Escape" && !$("#connect").classList.contains("hidden")) closeConnect(); });
$("#cIp").addEventListener("keydown", (e) => { if (e.key === "Enter") $("#cProbe").click(); });

$("#cProbe").onclick = async () => {
  let source;
  try { source = cSource(); } catch (e) { cMsg(e.message, "err"); return; }
  $("#cProbe").disabled = true; cMsg("Đang kết nối thử… (tối đa ~10 giây)");
  try {
    const r = await api("/api/cameras/probe", { method: "POST", body: JSON.stringify({ source }) });
    if (!r.ok) { cMsg(r.error, "err"); $("#cPreviewBox").classList.add("hidden"); return; }
    CIMG = new Image();
    CIMG.onload = () => {
      $("#cPreviewBox").classList.remove("hidden");
      $("#cSuggest").className = (r.suggested_rotate != null ? "ok" : "warn") + " small";
      if (r.suggested_rotate != null) {
        setRot(r.suggested_rotate);
        $("#cSuggest").textContent = r.suggested_rotate ? `Đã tự chọn xoay ${r.suggested_rotate}° (nhận ra người rõ nhất).` : "Hình đã đúng chiều.";
      } else { drawPreview(); $("#cSuggest").textContent = "Chưa thấy người trong hình — hãy đứng vào khung rồi bấm Kiểm tra lại, hoặc tự chọn chiều."; }
      cMsg(`✔ Kết nối được (${r.width}×${r.height}). Kiểm tra chiều hình rồi bấm Kết nối.`, "ok");
    };
    CIMG.src = r.preview;
  } catch (e) { cMsg(e.message, "err"); }
  finally { $("#cProbe").disabled = false; }
};
$("#cGo").onclick = async () => {
  let source;
  try { source = cSource(); } catch (e) { cMsg(e.message, "err"); return; }
  if (!source) { cMsg("Chưa chọn nguồn.", "err"); return; }
  $("#cGo").disabled = true; cMsg("Đang kết nối…");
  try {
    const s = await api("/api/cameras", { method: "POST", body: JSON.stringify({
      action: "start", source, rotate: CROT, loop: CKIND === "video" ? $("#cLoop").checked : true,
      autoconnect: $("#cAuto").checked }) });
    if (!s.running) { cMsg(s.error || "Không kết nối được.", "err"); return; }
    renderStatus(s); closeConnect();
    document.querySelector('nav button[data-tab="dashboard"]').click();
  } catch (e) { cMsg(e.message, "err"); }
  finally { $("#cGo").disabled = false; }
};

function beep() {
  if (!SOUND) return;
  try {
    const ctx = new (window.AudioContext || window.webkitAudioContext)();
    [0, 0.35, 0.7].forEach((dt) => {
      const o = ctx.createOscillator(), g = ctx.createGain();
      o.frequency.value = 880; o.connect(g); g.connect(ctx.destination);
      g.gain.setValueAtTime(0.25, ctx.currentTime + dt); g.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + dt + 0.3);
      o.start(ctx.currentTime + dt); o.stop(ctx.currentTime + dt + 0.3);
    });
  } catch (_) {}
}

function onAlert(d) {
  beep();
  const b = $("#alertBanner");
  b.innerHTML = `⚠ CẢNH BÁO TÉ NGÃ — ${esc(d.camera_id)} • người #${esc(d.track_id)} • rủi ro ${esc(d.risk_score)} •
    ${esc(d.detected_at.replace("T", " ").slice(0, 19))}
    <button onclick="ackEvent(${Number(d.id)})">Xác nhận đã xem</button>
    <button onclick="ackEvent(${Number(d.id)}, true)">Báo động giả</button>`;
  b.classList.remove("hidden");
  loadRecent();
}

let suspectTimer = null;
function onSuspect(d) {  // mục 16.1: SUSPECT chỉ hiển thị vàng — không âm thanh, không gửi tin
  const n = $("#suspectNote");
  n.textContent = `SUSPECT — người #${d.track_id} p=${d.p} (chưa đủ lượt xác nhận) • ${String(d.at).slice(11, 19)}`;
  n.classList.remove("hidden");
  clearTimeout(suspectTimer);
  suspectTimer = setTimeout(() => n.classList.add("hidden"), 6000);
}

function onSystem(d) {
  if (d.state === "SYSTEM_ERROR") $("#camErr").textContent = "SYSTEM_ERROR: " + d.message;
}

async function ackEvent(id, falseAlarm = false) {
  const notes = falseAlarm ? (prompt("Ghi chú (tùy chọn):") || "") : "";
  await api(`/api/events/${id}/ack`, { method: "POST", body: JSON.stringify({ notes, false_alarm: falseAlarm }) });
  $("#alertBanner").classList.add("hidden");
  loadRecent(); if (!$("#tab-history").classList.contains("hidden")) loadEvents();
}
window.ackEvent = ackEvent;

async function loadRecent() {
  const d = await api("/api/events?size=5&level=ALERT");
  $("#recent").innerHTML = d.items.length ? d.items.map((e) => `
    <div class="recent-item">${e.thumbnail ? `<img src="${e.thumbnail}" alt="">` : ""}
      <div><b>#${e.id}</b> ${esc(e.detected_at.replace("T", " ").slice(0, 19))}<br>
      <span class="muted small">người #${esc(e.track_id)} • ${esc(e.risk_score)}</span></div>
      <span class="pill ${esc(e.status)}" style="margin-left:auto">${esc(e.status)}</span></div>`).join("")
    : '<p class="muted">Chưa có sự kiện.</p>';
}

// ---------- history
async function loadEvents() {
  const q = new URLSearchParams({ page: PAGE, size: 15 });
  if ($("#fFrom").value) q.set("date_from", $("#fFrom").value);
  if ($("#fTo").value) q.set("date_to", $("#fTo").value);
  if ($("#fStatus").value) q.set("status", $("#fStatus").value);
  if ($("#fLevel").value) q.set("level", $("#fLevel").value);
  const d = await api("/api/events?" + q);
  $("#evBody").innerHTML = d.items.map((e) => `<tr>
    <td>${e.id}</td><td>${esc(e.detected_at.replace("T", " ").slice(0, 19))}</td><td>${esc(e.camera_id)}</td>
    <td>#${esc(e.track_id)}</td><td><span class="pill ${esc(e.level)}">${esc(e.level)}</span></td><td>${Number(e.risk_score).toFixed(2)}</td>
    <td>${e.thumbnail ? `<a href="${e.thumbnail}" target="_blank"><img src="${e.thumbnail}" alt=""></a>` : "—"}</td>
    <td><span class="pill ${esc(e.status)}">${esc(e.status)}</span>
      ${e.acknowledged_by ? `<div class="muted small">${esc(e.acknowledged_by)} ${esc((e.acknowledged_at || "").slice(11, 19))}</div>` : ""}
      ${e.notes ? `<div class="muted small">${esc(e.notes)}</div>` : ""}</td>
    <td>${e.status === "NEW" && e.level === "ALERT" ? `<button onclick="ackEvent(${e.id})">Xác nhận</button>
        <button class="ghost" onclick="ackEvent(${e.id}, true)">Báo giả</button>` : ""}</td></tr>`).join("")
    || '<tr><td colspan="9" class="muted">Không có sự kiện.</td></tr>';
  const pages = Math.max(1, Math.ceil(d.total / d.size));
  $("#pageInfo").textContent = `Trang ${d.page}/${pages} • ${d.total} sự kiện`;
  $("#prev").disabled = PAGE <= 1; $("#next").disabled = PAGE >= pages;
}
$("#fApply").onclick = () => { PAGE = 1; loadEvents(); };
$("#prev").onclick = () => { PAGE--; loadEvents(); };
$("#next").onclick = () => { PAGE++; loadEvents(); };

// ---------- settings
async function loadSettings() {
  const [s, logs] = await Promise.all([api("/api/settings"), api("/api/logs")]);
  $("#sTheta").value = s.engine.threshold; $("#sK").value = s.engine.confirm_k;
  const PRESET_NAMES = { can_bang: "Cân bằng (mặc định)", uu_tien_phat_hien: "Ưu tiên phát hiện (ít bỏ sót)" };
  const presets = s.presets || {};
  $("#sPreset").innerHTML = `<option value="">— tự chỉnh —</option>` + Object.entries(presets).map(([k, p]) =>
    `<option value="${esc(k)}">${esc(PRESET_NAMES[k] || k)} — θ=${p.threshold}, k=${p.confirm_k}</option>`).join("");
  const cur = Object.entries(presets).find(([, p]) => p.threshold == s.engine.threshold && p.confirm_k == s.engine.confirm_k);
  $("#sPreset").value = cur ? cur[0] : "";
  $("#sPresetDesc").textContent = cur ? presets[cur[0]].mo_ta : "";
  $("#sPreset").onchange = () => {
    const p = presets[$("#sPreset").value];
    if (p) { $("#sTheta").value = p.threshold; $("#sK").value = p.confirm_k; }
    $("#sPresetDesc").textContent = p ? p.mo_ta + " — bấm Lưu để áp dụng" : "";
  };
  $("#sCool").value = s.engine.cooldown_s; $("#sFps").value = s.target_fps;
  $("#sBlur").checked = s.privacy.blur_faces !== false; $("#sClip").checked = !!s.privacy.save_clip;
  $("#sSound").checked = s.sound !== false;
  $("#pwUser").value = ME.username;
  $("#logs").innerHTML = logs.map((l) => `<div>${esc(l.at.slice(0, 19).replace("T", " "))} [${esc(l.level)}] ${esc(l.message)}</div>`).join("");
  const admin = ME.role === "admin";
  document.querySelectorAll("#tab-settings input, #tab-settings select, #startBtn, #stopBtn, #openConnect3, #saveSettings")
    .forEach((el) => { if (!["pwNew", "pwUser"].includes(el.id)) el.disabled = !admin; });
}
$("#startBtn").onclick = async () => {
  const source = $("#srcCustom").value.trim();
  if (!source) { alert("Nhập địa chỉ nguồn, hoặc dùng nút Kết nối camera."); return; }
  try {
    const s = await api("/api/cameras", { method: "POST", body: JSON.stringify({
      action: "start", source, rotate: parseInt($("#srcRotate").value), loop: true }) });
    if (!s.running) { alert(s.error || "Không kết nối được."); return; }
    document.querySelector('nav button[data-tab="dashboard"]').click();
  } catch (e) { alert(e.message); }
};
$("#stopBtn").onclick = () => api("/api/cameras", { method: "POST", body: JSON.stringify({ action: "stop" }) });
$("#saveSettings").onclick = async () => {
  try {
    await api("/api/settings", { method: "PUT", body: JSON.stringify({
      threshold: parseFloat($("#sTheta").value), confirm_k: parseInt($("#sK").value),
      cooldown_s: parseFloat($("#sCool").value), target_fps: parseFloat($("#sFps").value),
      blur_faces: $("#sBlur").checked, save_clip: $("#sClip").checked, sound: $("#sSound").checked }) });
    SOUND = $("#sSound").checked;
    $("#settingsMsg").textContent = "Đã lưu."; setTimeout(() => $("#settingsMsg").textContent = "", 2000);
  } catch (e) { $("#settingsMsg").textContent = e.message; }
};
$("#pwSave").onclick = async () => {
  try { await api("/api/users/password", { method: "POST", body: JSON.stringify({ username: $("#pwUser").value, password: $("#pwNew").value }) });
    $("#pwMsg").textContent = "Đã đổi mật khẩu."; $("#pwNew").value = "";
  } catch (e) { $("#pwMsg").textContent = e.message; }
};

// ---------- evaluation
const fmt = (v) => (v === "" || v == null || v === "nan") ? "—" : v;
async function loadEvaluation() {
  loadRecordings().catch(() => {});
  if (!EVAL_OPTS) loadEvalOptions().catch((e) => { $("#eWarn").textContent = e.message; });
  const d = await api("/api/evaluation");
  if (d.final_model) {
    const rows = Object.entries(d.final_model).map(([k, v]) => {
      const e = v.event;
      return `<tr><td>${esc(k)}</td><td>${v.n_clips}</td><td>${e.precision.toFixed(3)}</td><td>${e.recall.toFixed(3)}</td>
        <td>${e.f1.toFixed(3)}</td><td>${e.tp}/${e.fn}/${e.fp}/${e.tn}</td>
        <td>${e.false_alarms_per_hour == null ? "—" : e.false_alarms_per_hour.toFixed(2)}</td>
        <td>${e.delay_median_s == null ? "—" : e.delay_median_s.toFixed(2) + " s"}</td></tr>`;
    }).join("");
    $("#finalModel").innerHTML = `<div class="scroll"><table class="events"><thead><tr><th>Tập</th><th>Clip</th>
      <th>Precision</th><th>Recall</th><th>F1</th><th>TP/FN/FP/TN</th><th>FA/giờ</th><th>Trễ (median)</th></tr></thead>
      <tbody>${rows}</tbody></table></div>`;
  }
  const cols = ["pose", "name", "dataset", "T", "feature_set", "split", "ev_precision", "ev_recall", "ev_f1", "ev_f1_ci95",
                "evx_f1", "clip_auprc", "ext_f1", "ext_tp_fn_fp_tn", "ext_delay_median_s", "fvtest_f1",
                "win_f1", "n_params", "latency_ms"];
  $("#expTable").innerHTML = `<thead><tr>${cols.map((c) => `<th>${c}</th>`).join("")}</tr></thead><tbody>` +
    d.experiments.map((r) => `<tr>${cols.map((c) => `<td>${esc(fmt(r[c]))}</td>`).join("")}</tr>`).join("") + "</tbody>";
  $("#figs").innerHTML = d.figures.map((f) => `<a href="/api/figures/${encodeURIComponent(f)}" target="_blank">
    <img src="/api/figures/${encodeURIComponent(f)}" alt="${esc(f)}" loading="lazy"></a>`).join("") || '<p class="muted">Chưa có.</p>';
  if (d.failures.length) {
    const fc = Object.keys(d.failures[0]);
    $("#failTable").innerHTML = `<thead><tr>${fc.map((c) => `<th>${esc(c)}</th>`).join("")}</tr></thead><tbody>` +
      d.failures.map((r) => `<tr>${fc.map((c) => `<td>${esc(r[c])}</td>`).join("")}</tr>`).join("") + "</tbody>";
  }
}

// ---------- F07: chạy đánh giá offline
let EVAL_OPTS = null;
async function loadEvalOptions() {
  EVAL_OPTS = await api("/api/evaluation/options");
  const ds = Object.keys(EVAL_OPTS.datasets);
  $("#eDataset").innerHTML = ds.map((d) => `<option>${esc(d)}</option>`).join("");
  const fillSplits = () => {
    $("#eSplit").innerHTML = (EVAL_OPTS.datasets[$("#eDataset").value] || []).map((s) => `<option>${esc(s)}</option>`).join("");
  };
  $("#eDataset").onchange = fillSplits; fillSplits();
  const NAMES = { can_bang: "Cân bằng (mặc định)", uu_tien_phat_hien: "Ưu tiên phát hiện", mac_dinh: "Mặc định của model" };
  $("#ePreset").innerHTML = Object.entries(EVAL_OPTS.presets).map(([k, p]) =>
    `<option value="${esc(k)}">${esc(NAMES[k] || k)} (θ=${p.threshold}, k=${p.confirm_k})</option>`).join("");
}

function prSvg(curves) {
  const W = 320, H = 240, P = 34;
  const x = (r) => P + r * (W - P - 10), y = (p) => H - P - p * (H - P - 10);
  const colors = { clip: "#2a78d6", window: "#eb6834" };
  let s = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Đường Precision-Recall">`;
  for (const t of [0, 0.25, 0.5, 0.75, 1]) {
    s += `<line x1="${x(0)}" x2="${x(1)}" y1="${y(t)}" y2="${y(t)}" stroke="#e1e0d9" stroke-width="1"/>`;
    s += `<text x="${P - 4}" y="${y(t) + 3}" font-size="9" text-anchor="end" fill="#898781">${t}</text>`;
    s += `<text x="${x(t)}" y="${H - P + 14}" font-size="9" text-anchor="middle" fill="#898781">${t}</text>`;
  }
  s += `<text x="${(x(0) + x(1)) / 2}" y="${H - 4}" font-size="10" text-anchor="middle" fill="#52514e">Recall</text>`;
  s += `<text x="10" y="${(y(0) + y(1)) / 2}" font-size="10" text-anchor="middle" fill="#52514e" transform="rotate(-90 10 ${(y(0) + y(1)) / 2})">Precision</text>`;
  let ly = 18;
  for (const [k, c] of Object.entries(curves)) {
    const pts = c.recall.map((r, i) => `${x(r).toFixed(1)},${y(c.precision[i]).toFixed(1)}`).join(" ");
    s += `<polyline fill="none" stroke="${colors[k]}" stroke-width="2" points="${pts}"/>`;
    s += `<line x1="${W - 120}" x2="${W - 104}" y1="${ly}" y2="${ly}" stroke="${colors[k]}" stroke-width="2"/>`;
    s += `<text x="${W - 100}" y="${ly + 3}" font-size="9" fill="#52514e">${k === "clip" ? "cấp clip" : "cấp window"} AP=${c.auprc.toFixed(2)}</text>`;
    ly += 14;
  }
  return s + "</svg>";
}

async function runEval() {
  const body = { dataset: $("#eDataset").value, split: $("#eSplit").value, preset: $("#ePreset").value };
  if ($("#eTheta").value) body.threshold = parseFloat($("#eTheta").value);
  if ($("#eK").value) body.confirm_k = parseInt($("#eK").value);
  $("#eRun").disabled = true; $("#eResult").innerHTML = '<p class="muted">Đang chạy…</p>'; $("#eWarn").textContent = "";
  try {
    const r = await api("/api/evaluation/run", { method: "POST", body: JSON.stringify(body) });
    const e = r.event;
    $("#eWarn").textContent = r.warning || "";
    const f = (v, d = 3) => v == null ? "—" : Number(v).toFixed(d);
    const fails = r.failures.map((c) => `<tr><td>${esc(c.clip_id)}</td><td><span class="pill ${c.outcome === "FN" ? "ALERT" : "SUSPECT"}">${c.outcome}</span></td>
      <td>${esc(c.scenario)}</td><td>${c.duration_s}</td><td>${c.max_p}</td><td>${c.n_windows}</td><td>${c.alerts}</td><td>${esc(c.co_che)}</td></tr>`).join("");
    $("#eResult").innerHTML = `
      <div class="eval-grid">
        <div><h4>${esc(r.dataset)} / ${esc(r.split)} — ${r.n_clips} clip — θ=${r.engine.threshold}, k=${r.engine.confirm_k}</h4>
          <table class="events"><tbody>
            <tr><td>Precision</td><td><b>${f(e.precision)}</b></td></tr>
            <tr><td>Recall</td><td><b>${f(e.recall)}</b></td></tr>
            <tr><td>F1 (KTC 95%)</td><td><b>${f(e.f1)}</b> [${f(e.f1_ci95[0])}–${f(e.f1_ci95[1])}]</td></tr>
            <tr><td>Specificity</td><td>${f(e.specificity)}</td></tr>
            <tr><td>Báo động giả / giờ</td><td>${f(e.false_alarms_per_hour, 1)} (${f(e.neg_hours, 3)} giờ âm tính)</td></tr>
            <tr><td>Trễ cảnh báo (trung vị / P95)</td><td>${f(e.delay_median_s, 2)} / ${f(e.delay_p95_s, 2)} s</td></tr>
          </tbody></table></div>
        <div><h4>Ma trận nhầm lẫn (cấp clip/sự kiện)</h4>
          <table class="cm"><tr><th></th><th>Có cảnh báo</th><th>Không cảnh báo</th></tr>
            <tr><th>Ngã</th><td class="hit">TP ${e.tp}</td><td class="miss">FN ${e.fn}</td></tr>
            <tr><th>Không ngã</th><td class="miss">FP ${e.fp_neg}</td><td class="hit">TN ${e.tn}</td></tr></table>
          <p class="muted small">Tổng cảnh báo sai (kể cả ngoài khoảng dung sai trong clip ngã): ${e.fp}</p></div>
        <div class="pr"><h4>Đường Precision–Recall</h4>${Object.keys(r.pr).length ? prSvg(r.pr) : '<p class="muted">Không đủ hai lớp.</p>'}</div>
      </div>
      <h4>Ca thất bại (${r.n_failures}${r.n_failures > r.failures.length ? `, hiển thị ${r.failures.length}` : ""})</h4>
      <div class="scroll"><table class="events"><thead><tr><th>clip</th><th>loại</th><th>bối cảnh</th><th>dài (s)</th>
        <th>p max</th><th>window</th><th>cảnh báo</th><th>cơ chế</th></tr></thead><tbody>${fails || '<tr><td colspan="8" class="muted">Không có.</td></tr>'}</tbody></table></div>`;
  } catch (err) { $("#eResult").innerHTML = `<p class="err">${esc(err.message)}</p>`; }
  $("#eRun").disabled = false;
}
$("#eRun").onclick = runEval;

// ---------- boot
async function init() {
  $("#who").textContent = `${ME.username} (${ME.role})`;
  const admin = ME.role === "admin";
  document.querySelectorAll(".admin-only").forEach((el) => { if (!admin) el.classList.add("hidden"); });
  document.querySelectorAll(".viewer-only").forEach((el) => el.classList.toggle("hidden", admin));
  if (!admin) $("#openConnect").classList.add("hidden");
  try { const s = await api("/api/settings"); SOUND = s.sound !== false; } catch (_) {}
  try { const c = await api("/api/cameras"); renderStatus(c.cameras[0]); } catch (_) {}
  connectWS(); loadRecent();
}
(async () => { try { ME = await api("/api/me"); init(); } catch (_) { showLogin(); } })();
