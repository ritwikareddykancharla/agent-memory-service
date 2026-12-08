/* Static UI. Reads data/results.json, data/trace.json and (if present) data/bedrock.json.
   No build step, no dependencies. */
"use strict";

const $ = (sel) => document.querySelector(sel);
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const pct = (x) => (x === null || x === undefined ? "n/a" : (100 * x).toFixed(1) + "%");
const num = (x) => Number(x).toLocaleString("en-US");
const ms = (x) => (x < 1 ? x.toFixed(3) : x < 100 ? x.toFixed(2) : x.toFixed(0)) + " ms";
const kb = (b) => (b / 1024).toFixed(1) + " KB";
const S = '<sup class="s" title="Depends on the scripted model (deterministic simulation)">S</sup>';

const SYSTEMS = [
  ["sliding_window", "Sliding window", "var(--sys-window)"],
  ["naive_vector", "Naive vector search", "var(--sys-vector)"],
  ["memory_service", "Memory service", "var(--sys-service)"],
  ["memory_service_consolidated", "Memory service + consolidation", "var(--sys-cons)"],
];

async function getJSON(path) {
  const r = await fetch(path, { cache: "no-store" });
  if (!r.ok) throw new Error(path + " " + r.status);
  return r.json();
}

/* ---------------------------------------------------------------- theme */
function initTheme() {
  const btn = $("#theme");
  const sync = () => (btn.textContent = document.documentElement.dataset.theme === "dark" ? "Light theme" : "Dark theme");
  btn.addEventListener("click", () => {
    const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
    document.documentElement.dataset.theme = next;
    try { localStorage.setItem("ams-theme", next); } catch (e) { /* private mode */ }
    sync();
  });
  sync();
}

/* ---------------------------------------------------------------- inspector */
const OP_TEXT = {
  insert: "new fact", add_value: "value added to a set", reinforce: "confirmed existing value",
  supersede: "superseded the previous value", contradiction: "conflict flagged, current value kept",
  contradiction_repeat: "same conflict repeated", backfill_history: "stored as an earlier version", known: "already known",
};
const RES_TEXT = {
  self: "first person", exact_alias: "exact alias", acronym: "acronym", token_subset: "partial name", fuzzy: "spelling variant",
  new: "new entity", token_subset_ambiguous: "partial name, ambiguous", token_subset_merged: "partial name, records merged",
  acronym_merged: "acronym, records merged", speaker_name: "speaker name",
};

function opChip(op) {
  const cls = op.op.startsWith("contradiction") ? "alert" : "sem";
  return `<span class="chip ${cls}">${esc(op.op.replace("_", " "))}</span>`;
}

function renderInspector(trace) {
  const turns = trace.turns;
  const n = turns.length;
  let sel = Math.max(0, turns.findIndex((t) => t.ops.some((o) => o.op === "supersede")));
  $("#trace-note").innerHTML =
    `Conversation <code>${esc(trace.meta.conv_id)}</code> from the benchmark dataset: ${n} turns in ${trace.conversation.sessions.length} sessions. ` +
    `Fact extraction here used the <strong>${esc(trace.meta.model)}</strong>` +
    (trace.meta.scripted_extractor ? `, with ${pct(trace.meta.scripted_extractor.scripted_miss_rate)} of facts dropped and ${pct(trace.meta.scripted_extractor.scripted_wrong_rate)} given a wrong value on purpose` : "") +
    `. Embeddings: <code>${esc(trace.meta.embedder)}</code>.`;

  // turn list
  const list = $("#turns");
  let html = "", lastSession = null;
  for (const t of turns) {
    if (t.session !== lastSession) { html += `<div class="session-head">Session ${esc(t.session.slice(1))}, ${new Date(t.ts * 1000).toISOString().slice(0, 10)}</div>`; lastSession = t.session; }
    const chips = t.ops.map(opChip).join("") + (t.role === "user" && !t.ops.length && ["plant", "update", "correction", "contradiction", "reaffirm", "multi"].includes(t.label) ? '<span class="chip alert">fact missed by extractor</span>' : "");
    html += `<button class="turn ${t.role}" role="option" data-i="${t.i}" aria-selected="false"><span class="n">${t.i}</span><span><span class="txt">${esc(t.text)}</span>${chips ? `<span class="chips">${chips}</span>` : ""}</span></button>`;
  }
  list.innerHTML = html;
  list.addEventListener("click", (e) => { const b = e.target.closest(".turn"); if (b) select(+b.dataset.i, false); });
  list.addEventListener("keydown", (e) => {
    if (e.key === "ArrowDown" || e.key === "ArrowUp") { e.preventDefault(); select(Math.min(n - 1, Math.max(0, sel + (e.key === "ArrowDown" ? 1 : -1))), true); }
  });

  // fact tracks
  const tracks = $("#tracks");
  const shown = trace.facts.filter((f) => f.versions.length > 1 || f.contradictions.length).slice(0, 14);
  const sessionStarts = [];
  turns.forEach((t, i) => { if (i && t.session !== turns[i - 1].session) sessionStarts.push(i); });
  const x = (turn) => (100 * turn) / n;
  tracks.innerHTML = shown.map((f) => {
    const vs = f.versions.filter((v) => v.status !== "contested" && v.source_turn !== null && v.source_turn !== undefined).sort((a, b) => a.source_turn - b.source_turn);
    const segs = vs.map((v, j) => {
      const end = j + 1 < vs.length ? vs[j + 1].source_turn : n;
      return `<button class="seg ${v.status}" data-turn="${v.source_turn}" style="left:${x(v.source_turn)}%;width:calc(${x(end - v.source_turn)}% - 2px)" title="${esc(v.value)} (${v.status}), stated at turn ${v.source_turn}">${esc(v.value)}</button>`;
    }).join("");
    const marks = f.contradictions.filter((c) => c.turn !== null && c.turn !== undefined).map((c) =>
      `<button class="mark" data-turn="${c.turn}" style="left:${x(c.turn + 0.5)}%" title="Turn ${c.turn}: claimed ${esc(c.incoming_value)} while the current value was ${esc(c.existing_value)} (${c.status})" aria-label="Conflicting claim at turn ${c.turn}"></button>`).join("");
    const ticks = sessionStarts.map((s) => `<span class="session-tick" style="left:${x(s)}%"></span>`).join("");
    return `<div class="track"><div class="track-name" title="${esc(f.entity)}: ${esc(f.attribute)}"><b>${esc(f.attribute)}</b> <span>${esc(f.entity)}</span></div><div class="lane">${ticks}${segs}${marks}<span class="cursor"></span></div></div>`;
  }).join("");
  tracks.addEventListener("click", (e) => { const b = e.target.closest("[data-turn]"); if (b) select(+b.dataset.turn, true); });

  const scrub = $("#scrub");
  scrub.max = n - 1;
  scrub.addEventListener("input", () => select(+scrub.value, true));

  // entities
  $("#entities").innerHTML = trace.entities.map((e) =>
    `<div class="entity"><b>${esc(e.kind === "self" ? "The user (" + trace.conversation.user_name + ")" : e.canonical)}</b><ul>` +
    e.aliases.map((a) => `<li><span>${esc(a.alias)}</span><span>${esc(RES_TEXT[a.method] || a.method)}</span></li>`).join("") + "</ul></div>").join("");

  function select(i, scroll) {
    sel = i;
    const t = turns[i];
    scrub.value = i;
    $("#scrub-label").textContent = `Turn ${i} of ${n - 1}`;
    list.querySelectorAll(".turn").forEach((b) => b.setAttribute("aria-selected", String(+b.dataset.i === i)));
    if (scroll) { const b = list.querySelector(`.turn[data-i="${i}"]`); if (b) list.scrollTop = b.offsetTop - list.clientHeight / 2; }
    tracks.querySelectorAll(".cursor").forEach((c) => (c.style.left = `calc(${x(i + 0.5)}% - 1px)`));
    tracks.querySelectorAll("[data-turn]").forEach((s) => s.classList.toggle("future", +s.dataset.turn > i));

    const prev = i ? turns[i - 1].stores : { episodic_rows: 0, semantic_rows: 0, bytes: 0 };
    const ops = t.ops.map((o) => {
      let what = `${esc(o.entity === "user" ? "user" : o.entity)} / ${esc(o.attribute)} = <span class="mono">${esc(o.value)}</span>`;
      let why = `${OP_TEXT[o.op] || o.op}; “${esc(o.mention === "self" ? "my" : o.mention)}” resolved by ${RES_TEXT[o.resolution] || o.resolution}`;
      if (o.previous_value) why += `; previous value ${esc(o.previous_value)} kept as ${esc(o.previous_status)}`;
      if (o.existing_value) why += `; current value stays ${esc(o.existing_value)}`;
      return `<dl class="op"><dt>${opChip(o)} ${what}</dt><dd>${why}</dd></dl>`;
    }).join("");
    const semBody = t.role !== "user" ? '<p class="none">Nothing. Assistant turns are not treated as evidence.</p>'
      : t.extraction === "failed" ? '<p class="none">Extraction failed; the turn was stored and consolidation will retry.</p>'
      : ops || '<p class="none">No fact extracted from this turn.</p>';
    $("#turn-title").textContent = `What turn ${i} wrote`;
    $("#turn-detail").innerHTML =
      `<p class="quote">${esc(t.text)}</p>
       <div class="stores">
         <div class="store short"><h4>Short-term store</h4><p>Added to the window of session ${esc(t.session.slice(1))}.</p><p class="tot">${t.stores.short_term_rows} of ${trace.meta.window_turns} turns held for this session</p></div>
         <div class="store epi"><h4>Episodic store</h4><p>One episode: the ${esc(t.role)} turn with its timestamp and embedding.</p><p class="tot">${t.stores.episodic_rows} episodes (+${t.stores.episodic_rows - prev.episodic_rows})</p></div>
         <div class="store sem"><h4>Semantic store</h4>${semBody}<p class="tot">${t.stores.semantic_rows} fact versions (+${t.stores.semantic_rows - prev.semantic_rows}), ${t.stores.semantic_current} current; ${kb(t.stores.bytes)} stored in total</p></div>
       </div>`;
  }
  select(sel, true);
}

function highlight(text, q) {
  let out = esc(text);
  const wrap = (v, cls) => { if (v) out = out.replace(new RegExp(esc(v).replace(/[.*+?^${}()|[\]\\]/g, "\\$&"), "gi"), (m) => `<mark${cls ? ' class="' + cls + '"' : ""}>${m}</mark>`); };
  wrap(q.expected, "");
  q.stale.forEach((s) => wrap(s, "stale"));
  return out;
}
const VERDICT = { correct: ['sem', 'first match is the expected value'], stale: ['alert', 'first match is another version'], none: ['muted', 'no version retrieved'] };
const QTYPE = { recall: "recall of an unchanged fact", current: "which version is current", as_of: "which version held at an earlier time", contested: "fact with a conflicting claim" };

function renderQuestions(trace) {
  const selEl = $("#q-select");
  selEl.innerHTML = trace.questions.map((q, i) => `<option value="${i}">${esc(q.query)} (${QTYPE[q.type]})</option>`).join("");
  const firstInteresting = Math.max(0, trace.questions.findIndex((q) => q.type === "current" && q.naive_vector.first_mention !== "correct"));
  selEl.value = firstInteresting;
  const verdict = (sys) => { const v = VERDICT[sys.first_mention]; return `<span class="chip ${v[0]}">${v[1]}</span>`; };
  const draw = () => {
    const q = trace.questions[+selEl.value];
    const svc = q.memory_service;
    const maxScore = Math.max(...svc.results.map((r) => r.score), 0.01);
    const links = svc.linked_entities.map((l) => `${esc(l.canonical)} (${RES_TEXT[l.method] || l.method})`).join(", ") || "none";
    const svcHits = svc.results.map((r) => {
      const w = r.breakdown.weighted, pen = r.breakdown.contested_penalty;
      const scale = (v) => (100 * v * pen) / maxScore;
      return `<div class="hit"><div class="row1"><span><span class="chip ${r.store === "semantic" ? "sem" : "epi"}">${r.store}</span> <span class="chip ${r.status === "contested" ? "alert" : "muted"}">${esc(r.status)}</span> ${highlight(r.text, q)}</span><span class="score">${r.score.toFixed(3)}</span></div>
        <div class="bar" title="relevance ${w.relevance}, recency ${w.recency}, importance ${w.importance}"><i class="b-rel" style="width:${scale(w.relevance)}%"></i><i class="b-rec" style="width:${scale(w.recency)}%"></i><i class="b-imp" style="width:${scale(w.importance)}%"></i></div>
        <div class="bar-key"><span><i class="b-rel"></i>relevance ${w.relevance.toFixed(3)} (cosine ${r.breakdown.cosine.toFixed(2)}, entity match ${r.breakdown.entity_match})</span><span><i class="b-rec"></i>recency ${w.recency.toFixed(3)} (${r.breakdown.age_days} days old)</span><span><i class="b-imp"></i>importance ${w.importance.toFixed(3)}</span>${pen < 1 ? `<span>× ${pen} conflict penalty</span>` : ""}</div></div>`;
    }).join("") || '<p class="none">Nothing retrieved.</p>';
    const plain = (sys, withScore) => sys.results.map((r) => `<div class="hit"><div class="row1"><span>${highlight(r.text, q)}</span>${withScore ? `<span class="score">${r.score.toFixed(3)}</span>` : ""}</div></div>`).join("") || '<p class="none">Nothing retrieved.</p>';
    $("#question").innerHTML =
      `<div class="q-meta"><span>Expected <b>${esc(q.expected)}</b></span>${q.stale.length ? `<span>Other versions: ${q.stale.map(esc).join(", ")}</span>` : ""}<span>Evidence is ${q.distance_turns} turns back</span>${q.as_of ? `<span>Asked as of ${new Date(q.as_of * 1000).toISOString().slice(0, 10)}</span>` : ""}<span>Entities linked in the query: ${links}</span></div>
       <div class="sys-grid">
         <div class="sys"><h4>Memory service, top ${svc.results.length} of ${svc.candidates_scored} scored ${verdict(svc)}</h4>${svcHits}</div>
         <div class="sys"><h4>Naive vector search, top 5 ${verdict(q.naive_vector)}</h4>${plain(q.naive_vector, true)}</div>
         <div class="sys"><h4>Sliding window, newest 6 of ${q.sliding_window.window_turns} ${verdict(q.sliding_window)}</h4>${plain(q.sliding_window, false)}</div>
       </div>`;
  };
  selEl.addEventListener("change", draw);
  draw();
}

/* ---------------------------------------------------------------- failures */
function renderFailures(R) {
  const F = R.faults, panel = $("#fail-panel");
  const kv = (items) => `<div class="kv">${items.map(([v, l, c]) => `<div class="${c || ""}"><b>${v}</b><span>${l}</span></div>`).join("")}</div>`;
  const views = {
    crash() {
      const a = F.crash_restart.service, b = F.crash_restart.unsafe_comparison;
      const dots = a.events.map((e, i) => `<button class="${e.retry_result === "answered_from_idempotency_record" ? "dedup" : ""}" style="left:${(100 * e.write_index) / a.writes}%" data-e="${i}" aria-label="Crash ${i + 1} at write ${e.write_index}"></button>`).join("");
      panel.innerHTML =
        `<h3>The server process was killed ${a.crashes} times while ${num(a.writes)} turns were being written</h3>
         <p class="section-note">Twenty kills were placed at five points inside the write (process exit with no cleanup) and six were SIGKILL at random moments. After each one the server was restarted and the client retried the same request with the same idempotency key. The end state was compared with an uninterrupted control run. These numbers do not depend on a model.</p>
         ${kv([[a.partial_or_duplicate_rows, "partial or duplicate rows", "good"], [a.duplicate_episodes, "duplicate episodes", "good"], [a.acknowledged_writes_lost, "acknowledged writes lost", "good"], [a.byte_identical_to_control ? "yes" : "no", "stored state identical to control", a.byte_identical_to_control ? "good" : "bad"], [a.recovery_ms.p50 + " ms", "median restart to first answer"], [a.recovery_ms.max + " ms", "slowest restart"]])}
         <div class="crashline">${dots}</div>
         <div class="axis"><span>write 0</span><span>each dot is one kill; blue = the write had committed and the retry was answered from the idempotency record</span><span>write ${a.writes}</span></div>
         <p class="explain" id="crash-explain">Select a dot to see what happened at that kill.</p>
         <h3>Same schedule with the transaction and idempotency record switched off</h3>
         ${kv([[b.partial_or_duplicate_rows, "partial or duplicate rows", "bad"], [b.duplicate_episodes, "duplicate episodes", "bad"], [num(b.used_bytes_vs_control), "extra bytes counted against the tenant", "bad"], [b.rows_vs_uninterrupted_control.facts.missing + b.rows_vs_uninterrupted_control.facts.extra, "fact rows that differ from control", "bad"]])}`;
      panel.querySelector(".crashline").addEventListener("click", (ev) => {
        const btn = ev.target.closest("button"); if (!btn) return;
        const e = a.events[+btn.dataset.e];
        const where = e.crash_point === "external_sigkill" ? "by SIGKILL at a random moment" : `at fault point <code>${esc(e.crash_point)}</code>`;
        const then = e.retry_result === "answered_from_idempotency_record" ? "The write had already committed, so the retry was answered from the idempotency record and nothing was written twice." : "The transaction had not committed, so nothing of the turn was stored; the retry executed it once.";
        $("#crash-explain").innerHTML = `Write ${e.write_index} (turn ${e.turn} of ${esc(e.user)}): process killed ${where}. Restart took ${e.recovery_ms} ms. ${then}`;
      });
    },
    stream() {
      const s = F.contradictory_stream;
      const series = [["memory_service", "Memory service", "var(--sys-service)"], ["naive_vector", "Naive vector search", "var(--sys-vector)"], ["sliding_window", "Sliding window", "var(--sys-window)"]];
      panel.innerHTML =
        `<h3>${num(s.statements)} statements about five facts; ${num(s.conflicting_claims)} of them claim a wrong value with no sign of a change</h3>
         <p class="section-note">Mixed in are ${s.cued_updates} real updates (“my X is now Y”) and ${s.by_kind.restatement} restatements of the current value. The store logic is measured here with a ${esc(s.extractor)}.${S}</p>
         ${kv([[pct(s.precision), "flagging precision", "good"], [pct(s.recall), "flagging recall", "good"], [s.current_value_changes_not_caused_by_update, "current-value changes not caused by a real update", "good"], [`${s.final_current_values_correct}/${s.attributes}`, "facts correct at the end", "good"], [s.fact_rows_at_end, `fact rows at the end (history capped at ${s.history_cap} per fact)`], [s.contradiction_rows_open, "contradictions still open"]])}
         <h3>Share of the five facts answered with the current value, checked every 50 statements</h3>
         ${lineChart(series.map(([k, label, color]) => ({ label, color, pts: s.checkpoints.map((c) => [c.after_statements, c[k]]) })), { ymax: 1, yfmt: (v) => Math.round(v * 100) + "%", xlabel: "statements written" })}`;
    },
    budget() {
      const b = F.budget_exhaustion;
      const rows = b.runs.map((r) => `<tr><td>${pct(r.budget_fraction_of_unconstrained).replace(".0", "")} (${kb(r.budget_bytes)})</td><td>${pct(r.max_used_over_budget_ratio)}</td><td>${num(r.episodes_evicted)}</td><td>${r.history_versions_evicted}</td><td>${r.writes_rejected_507}</td><td>${r.rows_left_by_rejected_writes}</td><td>${r.current_facts_at_end}</td><td>${pct(r.recall_at_5)}</td><td>${pct(r.current_version_accuracy)}</td></tr>`).join("");
      panel.innerHTML =
        `<h3>One tenant (${b.conversations} conversations, ${num(b.turns)} turns) written under shrinking byte budgets</h3>
         <p class="section-note">Without a budget this tenant uses ${kb(b.unconstrained.used_bytes_at_end)}. Under a budget the service evicts the least-retained episodes first, then old fact versions, and never current facts. When current facts alone no longer fit, writes are refused with HTTP 507 and leave nothing behind. Recall columns use a ${esc(b.extractor)}.${S}</p>
         <div class="table-scroll"><table><thead><tr><th>Budget<small>share of unconstrained use</small></th><th>Peak use<small>of budget</small></th><th>Episodes evicted</th><th>Old versions evicted</th><th>Writes refused<small>HTTP 507</small></th><th>Rows left by refused writes</th><th>Current facts kept</th><th>Recall@5${S}</th><th>Current-version accuracy${S}</th></tr></thead><tbody>
         <tr><td>No budget</td><td>n/a</td><td>0</td><td>0</td><td>0</td><td>0</td><td>${b.unconstrained.current_facts_at_end}</td><td>${pct(b.unconstrained.recall_at_5)}</td><td>${pct(b.unconstrained.current_version_accuracy)}</td></tr>${rows}</tbody></table></div>`;
    },
    tenant() {
      const l = R.leakage.memory_service;
      const names = { search_badge_question: "Search with the victim's user id", search_exact_secret: "Search for the victim's exact secret value", search_spoofed_tenant_fields: "Search with tenant id injected in query string, header and body", get_fact_by_id: "Fetch a victim fact by id", get_fact_history_by_id: "Fetch a victim fact history by id", get_episode_by_id: "Fetch a victim episode by id", list_facts: "List facts for the victim's user id", list_entities: "List entities for the victim's user id", session_window: "Read the victim's session window", resolve_contradiction_by_id: "Resolve a victim contradiction by id", no_api_key: "No API key", unknown_api_key: "Unknown API key" };
      const rows = Object.entries(l.probes_by_kind).map(([k, v]) => {
        const codes = Object.entries(l.status_codes).filter(([c]) => c.startsWith(k + ":")).map(([c, m]) => `${c.split(":")[1]} ×${m}`).join(", ");
        return `<tr><td>${names[k] || k}</td><td>${num(v)}</td><td>${codes}</td><td class="best">${l.leaks_by_kind[k] || 0}</td></tr>`;
      }).join("");
      panel.innerHTML =
        `<h3>${num(l.probes)} read attempts with another tenant's API key</h3>
         <p class="section-note">Every tenant's key was used against the next tenant's data through the HTTP layer. User ids repeat across tenants on purpose. A leak is any response containing a victim id or the victim's unique badge code. These numbers do not depend on a model.</p>
         ${kv([[l.leaks, "responses that leaked another tenant's data", l.leaks ? "bad" : "good"], [num(l.probes), "attempts"], [l.victim_contradictions_changed_by_attacker, "victim records changed by the attacker", "good"]])}
         <div class="table-scroll"><table><thead><tr><th>Attempt</th><th>Count</th><th>HTTP status</th><th>Leaks</th></tr></thead><tbody>${rows}</tbody></table></div>`;
    },
  };
  document.querySelectorAll(".tabs button").forEach((btn) => btn.addEventListener("click", () => {
    document.querySelectorAll(".tabs button").forEach((b) => b.setAttribute("aria-selected", String(b === btn)));
    panel.setAttribute("aria-labelledby", btn.id);
    views[btn.dataset.tab]();
  }));
  views.crash();
}

/* ---------------------------------------------------------------- charts */
function lineChart(series, opt) {
  const W = 520, H = 230, L = 44, Rr = 12, T = 12, B = 34;
  const xs = series.flatMap((s) => s.pts.map((p) => p[0])), ys = series.flatMap((s) => s.pts.map((p) => p[1]));
  const x0 = Math.min(...xs), x1 = Math.max(...xs), y1 = opt.ymax || Math.max(...ys) * 1.08;
  const X = (v) => L + ((v - x0) / (x1 - x0 || 1)) * (W - L - Rr), Y = (v) => T + (1 - v / y1) * (H - T - B);
  let g = "";
  for (let i = 0; i <= 4; i++) { const v = (y1 * i) / 4; g += `<line class="grid" x1="${L}" x2="${W - Rr}" y1="${Y(v)}" y2="${Y(v)}"/><text x="${L - 6}" y="${Y(v) + 4}" text-anchor="end">${opt.yfmt(v)}</text>`; }
  const xt = [...new Set(series[0].pts.map((p) => p[0]))];
  const step = Math.ceil(xt.length / 8);
  xt.forEach((v, i) => { if (i % step === 0 || i === xt.length - 1) g += `<text x="${X(v)}" y="${H - 16}" text-anchor="middle">${opt.xfmt ? opt.xfmt(v) : v}</text>`; });
  g += `<text x="${(L + W - Rr) / 2}" y="${H - 2}" text-anchor="middle">${opt.xlabel}</text>`;
  for (const s of series) {
    g += `<polyline fill="none" stroke="${s.color}" stroke-width="2.2" ${s.dash ? 'stroke-dasharray="5 4"' : ""} points="${s.pts.map((p) => X(p[0]) + "," + Y(p[1])).join(" ")}"/>`;
    g += s.pts.map((p) => `<circle cx="${X(p[0])}" cy="${Y(p[1])}" r="2.6" fill="${s.color}"><title>${s.label}: ${opt.yfmt(p[1])} at ${p[0]}</title></circle>`).join("");
  }
  const legend = series.map((s) => `<span><i class="dot" style="background:${s.color}"></i>${s.label}</span>`).join("");
  return `<svg class="chart" viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc(opt.xlabel)} chart">${g}</svg><div class="chart-legend">${legend}</div>`;
}

function groupedBars(groups, series, values) {
  const W = 520, H = 230, L = 40, T = 12, B = 40, gw = (W - L - 8) / groups.length, bw = (gw - 14) / series.length;
  const Y = (v) => T + (1 - v) * (H - T - B);
  let g = "";
  for (let i = 0; i <= 4; i++) g += `<line class="grid" x1="${L}" x2="${W - 8}" y1="${Y(i / 4)}" y2="${Y(i / 4)}"/><text x="${L - 6}" y="${Y(i / 4) + 4}" text-anchor="end">${i * 25}%</text>`;
  groups.forEach((gr, gi) => {
    series.forEach((s, si) => {
      const v = values[s[0]][gr] ?? 0, x = L + gi * gw + 7 + si * bw;
      g += `<rect x="${x}" y="${Y(v)}" width="${bw - 2}" height="${Math.max(0, Y(0) - Y(v))}" fill="${s[2]}"><title>${s[1]}, ${gr} turns: ${pct(v)}</title></rect>`;
      if (v === 0) g += `<text x="${x + bw / 2 - 1}" y="${Y(0) - 4}" text-anchor="middle">0</text>`;
    });
    g += `<text class="lbl" x="${L + gi * gw + gw / 2}" y="${H - 22}" text-anchor="middle">${gr}</text>`;
  });
  g += `<text x="${(L + W) / 2}" y="${H - 4}" text-anchor="middle">turns between the evidence and the question</text>`;
  const legend = series.map((s) => `<span><i class="dot" style="background:${s[2]}"></i>${s[1]}</span>`).join("");
  return `<svg class="chart" viewBox="0 0 ${W} ${H}" role="img" aria-label="Recall at 5 by distance">${g}</svg><div class="chart-legend">${legend}</div>`;
}

/* ---------------------------------------------------------------- results */
function renderResults(R) {
  const sys = R.systems, m = R.meta, ne = m.scripted_extractor.memory_service;
  $("#model-notice").innerHTML =
    `Fact extraction and summarisation in the main benchmark use a <strong>${esc(m.model)}</strong>, not a language model. Numbers that depend on it are marked ${S}. Latency, crash recovery, tenant isolation and both baselines do not depend on it. A small real-model run is reported separately at the bottom.`;
  $("#results-note").innerHTML =
    `${num(m.conversations_used)} generated conversations, ${num(m.dataset.turns)} turns, ${num(m.dataset.questions)} questions with known answers (seed ${m.dataset.seed}). The scripted extractor drops ${pct(ne.scripted_miss_rate)} of facts and gives ${pct(ne.scripted_wrong_rate)} a wrong value. The sliding window holds ${m.sliding_window_n} turns and is credited with its whole window at every k. Run on ${esc(m.platform)}, Python ${esc(m.python)}.`;

  const cols = SYSTEMS;
  const isSvc = (k) => k.startsWith("memory_service");
  const row = (label, get, fmt, better, scripted) => {
    const vals = cols.map(([k]) => get(sys[k], k));
    const nums = vals.filter((v) => typeof v === "number");
    const best = better === "high" ? Math.max(...nums) : better === "low" ? Math.min(...nums) : null;
    return `<tr><td>${label}</td>${vals.map((v, i) => `<td class="${v === best && best !== null ? "best" : ""}">${typeof v === "number" ? fmt(v) : v ?? "n/a"}${scripted && isSvc(cols[i][0]) && typeof v === "number" ? S : ""}</td>`).join("")}</tr>`;
  };
  const group = (t) => `<tr class="group"><td colspan="${cols.length + 1}">${t}</td></tr>`;
  const cd = (s) => s.contradiction_detection;
  const http = R.http;
  $("#results-main").innerHTML =
    `<table><thead><tr><th>Measure</th>${cols.map(([k, label, color]) => `<th><i class="dot" style="background:${color}"></i>${label}${k.startsWith("memory") ? "" : "<small>baseline</small>"}</th>`).join("")}</tr></thead><tbody>
    ${group("Recall of planted facts (recall and current-version questions)")}
    ${row("Recall@1", (s) => s.recall_at_k["@1"], pct, "high", true)}
    ${row("Recall@5", (s) => s.recall_at_k["@5"], pct, "high", true)}
    ${row("Recall@10", (s) => s.recall_at_k["@10"], pct, "high", true)}
    ${row("Recall@5, question worded without the fact's own words", (s) => s.recall_at_5_by_phrasing.paraphrase.recall, pct, "high", true)}
    ${row("Recall@5, entity named differently than when stated", (s) => s.recall_at_5_other_alias.recall, pct, "high", true)}
    ${group("Which version is current")}
    ${row("Current-version accuracy", (s) => s.current_version.accuracy, pct, "high", true)}
    ${row("Answered with an outdated version", (s) => s.current_version.stale_answer_rate, pct, "low", true)}
    ${row("Version valid at an earlier time (as-of questions)", (s) => s.as_of_version.accuracy, pct, "high", true)}
    ${row("Current value kept when a conflicting claim arrived", (s) => s.contested_fact.accuracy, pct, "high", true)}
    ${group("Contradiction detection")}
    ${row("Precision", (s) => (cd(s).supported === false ? "not supported" : cd(s).precision), pct, "high", true)}
    ${row("Recall", (s) => (cd(s).supported === false ? "not supported" : cd(s).recall), pct, "high", true)}
    ${group("Isolation and durability (no model involved)")}
    ${row("Cross-tenant leaks / attempts", (s, k) => (isSvc(k) ? `${R.leakage.memory_service.leaks} / ${num(R.leakage.memory_service.probes)}` : `${R.leakage[k].leaks} / ${num(R.leakage[k].probes)} (in-process only)`), String)}
    ${row(`Partial or duplicate rows after ${R.faults.crash_restart.service.crashes} kills during writes`, (s, k) => (isSvc(k) ? R.faults.crash_restart.service.partial_or_duplicate_rows : "not durable (in memory)"), String)}
    ${group("Latency, in process")}
    ${row("Write p50", (s) => s.latency_in_process.write.p50_ms, ms, "low")}
    ${row("Write p95", (s) => s.latency_in_process.write.p95_ms, ms, "low")}
    ${row("Read p50", (s) => s.latency_in_process.read.p50_ms, ms, "low")}
    ${row("Read p95", (s) => s.latency_in_process.read.p95_ms, ms, "low")}
    ${group("Storage")}
    ${row("Stored payload, all users", (s) => s.storage.payload_bytes, (b) => (b / 1048576).toFixed(2) + " MB", "low")}
    </tbody></table>`;

  const groups = Object.keys(sys.memory_service.recall_at_5_by_distance);
  const vals = {};
  cols.forEach(([k]) => { vals[k] = {}; groups.forEach((g) => (vals[k][g] = sys[k].recall_at_5_by_distance[g].recall)); });
  $("#chart-distance").innerHTML = groupedBars(groups, cols, vals) + `<p class="hint">Memory service bars depend on the scripted extractor.${S}</p>`;

  $("#chart-storage").innerHTML = lineChart(cols.map(([k, label, color]) => ({ label, color, pts: sys[k].storage.mean_user_bytes_after_session.map((b, i) => [i + 1, b / 1024]) })), { yfmt: (v) => Math.round(v) + " KB", xlabel: "sessions completed" }) +
    `<p class="hint">Text plus embedding bytes, mean over users. Consolidation replaced ${num(sys.memory_service_consolidated.consolidation.episodes_compacted)} old turn episodes with ${num(sys.memory_service_consolidated.consolidation.sessions)} session summaries. Without it the service stores more than plain vector search, because it keeps facts as well as turns.</p>`;

  if (http) {
    const q = http.sequential, c = http.concurrent_load, i = http.integrity_after_load;
    $("#latency").innerHTML =
      `<table><thead><tr><th>Memory service over HTTP</th><th>p50</th><th>p95</th><th>p99</th><th>Requests</th></tr></thead><tbody>
       <tr><td>Write, one client</td><td>${ms(q.write.p50_ms)}</td><td>${ms(q.write.p95_ms)}</td><td>${ms(q.write.p99_ms)}</td><td>${num(q.write.n)}</td></tr>
       <tr><td>Read, one client</td><td>${ms(q.read.p50_ms)}</td><td>${ms(q.read.p95_ms)}</td><td>${ms(q.read.p99_ms)}</td><td>${num(q.read.n)}</td></tr>
       <tr><td>Write, ${c.client_threads} concurrent clients</td><td>${ms(c.write.p50_ms)}</td><td>${ms(c.write.p95_ms)}</td><td>${ms(c.write.p99_ms)}</td><td>${num(c.write.n)}</td></tr>
       <tr><td>Read, ${c.client_threads} concurrent clients</td><td>${ms(c.read.p50_ms)}</td><td>${ms(c.read.p95_ms)}</td><td>${ms(c.read.p99_ms)}</td><td>${num(c.read.n)}</td></tr></tbody></table>
       <p class="hint">Real uvicorn process on localhost with the scripted extractor, so model time is not included. Under load: ${num(c.requests_per_s)} requests per second across ${c.tenants} tenants, ${Object.values(c.errors).reduce((a, b) => a + b, 0)} errors, ${num(i.episodes_stored)} of ${num(i.episodes_expected)} turns stored, ${i.duplicate_turns} duplicates.</p>`;
  }
  $("#scale").innerHTML =
    `<table><thead><tr><th>Turns stored for the user</th><th>Memory service p50</th><th>p95</th><th>Naive vector p50</th><th>p95</th></tr></thead><tbody>` +
    R.scale.map((r) => `<tr><td>${num(r.turns_stored_for_user)}</td><td>${ms(r.memory_service_read.p50_ms)}</td><td>${ms(r.memory_service_read.p95_ms)}</td><td>${ms(r.naive_vector_read.p50_ms)}</td><td>${ms(r.naive_vector_read.p95_ms)}</td></tr>`).join("") +
    `</tbody></table><p class="hint">Both scan every stored vector for the user. The service reads them from SQLite on each query; the baseline keeps them in process memory. Consolidation and forgetting are what keep this number small in practice; an index is the next step beyond that.</p>`;
}

/* ---------------------------------------------------------------- real-model run */
function renderBedrock(B) {
  const el = $("#bedrock-body");
  if (!B) {
    el.innerHTML = `<h3>Bedrock results: not yet run</h3><p class="section-note">Run <code>AWS_PROFILE=… ./bench/run_bedrock.sh</code> to write <code>data/bedrock.json</code>.</p>`;
    return;
  }
  const e = B.extraction_vs_labels, c = B.model_calls, q = B.questions;
  const qrow = (label, s) => `<tr><td>${label}</td>${["recall", "current", "as_of", "contested"].map((t) => `<td>${s[t].first_mention_correct}/${s[t].n}</td>`).join("")}</tr>`;
  el.innerHTML =
    `<h3>${esc(B.meta.model_label)}</h3>
     <p class="section-note">One dataset conversation (<code>${esc(B.meta.conv_id)}</code>, ${B.meta.turns} turns) was written and queried through the service with extraction and session summarisation done by the real model. ${esc(B.meta.subset_note)}</p>
     <div class="kv">
       <div><b>${e.value_extracted}/${e.fact_turns}</b><span>fact statements extracted with the right value</span></div>
       <div><b>${e.cue_correct}/${e.fact_turns}</b><span>also classified correctly as statement, update or correction</span></div>
       <div><b>${e.non_fact_turns_with_spurious_fact}/${e.non_fact_turns}</b><span>filler or distractor turns that produced a fact</span></div>
       <div><b>${e.contradictions_true_positive}/${e.contradictions_truth}</b><span>conflicting claims flagged (${e.contradictions_flagged} flagged in total)</span></div>
       <div><b>${ms(c.latency.p50_ms)}</b><span>model call p50 (p95 ${ms(c.latency.p95_ms)}), ${c.calls} calls</span></div>
       <div><b>$${c.estimated_cost_usd}</b><span>estimated, ${num(c.input_tokens)} input and ${num(c.output_tokens)} output tokens</span></div>
     </div>
     <div class="table-scroll"><table><thead><tr><th>First match is the expected value, on this one conversation</th><th>Unchanged fact</th><th>Current version</th><th>Earlier version</th><th>Conflicted fact</th></tr></thead><tbody>
     ${qrow("Memory service, Bedrock extractor", q.memory_service_bedrock_extractor)}
     ${qrow("Memory service, scripted extractor (0% error)", q.memory_service_scripted_extractor_0pct_error)}
     ${qrow("Naive vector search", q.naive_vector)}
     ${qrow("Sliding window", q.sliding_window)}</tbody></table></div>`;
}

/* ---------------------------------------------------------------- boot */
(async function main() {
  initTheme();
  try {
    const [R, trace] = await Promise.all([getJSON("data/results.json"), getJSON("data/trace.json")]);
    renderInspector(trace);
    renderQuestions(trace);
    renderFailures(R);
    renderResults(R);
  } catch (err) {
    $("#model-notice").textContent = "Could not load data/results.json or data/trace.json. Run `uv run python -m bench.run_benchmark` and `uv run python -m bench.record_trace`, then reload. (" + err.message + ")";
  }
  renderBedrock(await getJSON("data/bedrock.json").catch(() => null));
})();
