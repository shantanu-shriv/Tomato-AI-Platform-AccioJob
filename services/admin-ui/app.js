/* Tomato AI Platform Admin Console */

const API_BASE = "";
const AGENT_BASE = "/agent";

let activeTab = "overview";
let spendChartInstance = null;
let catalogCache = null;

function esc(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function toast(msg, type = "info") {
  const container = document.getElementById("toast-container");
  const colors =
    type === "error"
      ? "bg-red-950/90 border-red-600 text-red-200"
      : type === "success"
      ? "bg-emerald-950/90 border-emerald-600 text-emerald-200"
      : "bg-slate-900/95 border-slate-700 text-slate-200";
  const el = document.createElement("div");
  el.className = `text-xs px-4 py-2.5 rounded-lg border shadow-xl ${colors}`;
  el.textContent = msg;
  container.appendChild(el);
  setTimeout(() => el.remove(), 4000);
}

async function apiJson(path, opts = {}) {
  const res = await fetch(`${API_BASE}${path}`, {
    headers: { "Content-Type": "application/json", ...(opts.headers || {}) },
    ...opts,
  });
  if (res.status === 204) return null;
  const text = await res.text();
  let data = null;
  try {
    data = text ? JSON.parse(text) : null;
  } catch {
    data = { detail: text };
  }
  if (!res.ok) {
    throw new Error(data?.detail || data?.error?.message || `HTTP ${res.status}`);
  }
  return data;
}

function switchTab(tab) {
  activeTab = tab;
  document.querySelectorAll("main > section").forEach((s) => s.classList.add("hidden"));
  document.getElementById(`tab-${tab}`)?.classList.remove("hidden");
  document.querySelectorAll(".nav-btn").forEach((b) => {
    b.classList.toggle("active", b.dataset.tab === tab);
  });
  refreshActiveTab();
}

function refreshActiveTab() {
  loadHealth();
  if (activeTab === "overview") loadOverview();
  else if (activeTab === "teams") loadTeams();
  else if (activeTab === "prompts") loadPrompts();
  else if (activeTab === "evals") loadEvals();
  else if (activeTab === "shadow") loadShadowReport();
  else if (activeTab === "ab") loadABExperiments();
  else if (activeTab === "traces") loadTraces();
  else if (activeTab === "agent") loadAgentPlayground();
}

async function loadHealth() {
  const pill = document.getElementById("health-pill");
  try {
    const data = await apiJson("/health");
    const count = (data.providers || []).length;
    pill.innerHTML = `<span class="w-2 h-2 rounded-full bg-emerald-400"></span> Online · ${count} Providers`;
    pill.className =
      "inline-flex items-center gap-1.5 text-xs px-2.5 py-1 rounded-full bg-emerald-500/15 text-emerald-300 border border-emerald-500/30";
  } catch {
    pill.innerHTML = `<span class="w-2 h-2 rounded-full bg-red-400"></span> Gateway Offline`;
    pill.className =
      "inline-flex items-center gap-1.5 text-xs px-2.5 py-1 rounded-full bg-red-500/15 text-red-300 border border-red-500/30";
  }
}

/* ==========================================
   TAB 1: OVERVIEW & OBSERVABILITY (M7)
   ========================================== */
async function loadOverview() {
  try {
    const s = await apiJson("/api/observability/summary?hours=24");
    const kpis = [
      { label: "Total Requests", value: s.total_requests.toLocaleString(), sub: `${s.total_tokens.toLocaleString()} tokens` },
      { label: "p50 / p95 Latency", value: `${s.p50_latency_ms} / ${s.p95_latency_ms} ms`, sub: `GW overhead p95: ${s.p95_gateway_overhead_ms} ms` },
      { label: "Error Rate", value: `${(s.error_rate * 100).toFixed(1)}%`, sub: `${s.error_count} failed / blocked` },
      { label: "Total Spend", value: `₹${s.total_cost_inr.toFixed(4)}`, sub: `${s.spend_by_team.length} active teams` },
      { label: "Semantic Cache Hit", value: `${(s.cache_hit_rate * 100).toFixed(1)}%`, sub: `${s.cache_hits} cached hits` },
      { label: "Fallback & Guardrails", value: `${(s.fallback_rate * 100).toFixed(1)}%`, sub: `${s.pii_redacted_count} PII · ${s.guardrail_blocked_count} blocked` },
    ];
    document.getElementById("kpi-grid").innerHTML = kpis
      .map(
        (k) => `
      <div class="glass-card rounded-xl p-4">
        <p class="text-[11px] uppercase tracking-wider text-slate-400">${esc(k.label)}</p>
        <p class="text-lg font-bold text-white mt-1">${esc(k.value)}</p>
        <p class="text-[11px] text-slate-400 mt-1">${esc(k.sub)}</p>
      </div>`
      )
      .join("");

    // Provider Health
    const ph = s.provider_health || [];
    document.getElementById("provider-health-list").innerHTML = ph.length
      ? ph
          .map((p) => {
            const badge =
              p.circuit_state === "open"
                ? "bg-red-500/20 text-red-300 border-red-500/40"
                : p.circuit_state === "half_open"
                ? "bg-amber-500/20 text-amber-300 border-amber-500/40"
                : "bg-emerald-500/20 text-emerald-300 border-emerald-500/40";
            return `
            <div class="flex items-center justify-between p-3 rounded-lg bg-slate-900/80 border border-slate-800">
              <div>
                <p class="text-xs font-semibold text-white uppercase">${esc(p.provider)}</p>
                <p class="text-[11px] text-slate-400">EWMA: ${p.ewma_latency_ms != null ? p.ewma_latency_ms + " ms" : "—"} · Failures: ${p.consecutive_failures}</p>
              </div>
              <span class="text-[11px] font-medium px-2 py-0.5 rounded-full border ${badge}">${esc(p.circuit_state)}</span>
            </div>`;
          })
          .join("")
      : `<p class="text-xs text-slate-400">No providers configured.</p>`;

    // Spend by team table
    const tbody = document.getElementById("team-spend-tbody");
    tbody.innerHTML = (s.spend_by_team || []).length
      ? s.spend_by_team
          .map(
            (t) => `
          <tr class="hover:bg-slate-800/40">
            <td class="py-2.5 pr-4 font-medium text-white">${esc(t.team_name)}</td>
            <td class="py-2.5 px-3">${t.requests}</td>
            <td class="py-2.5 px-3">${(t.error_rate * 100).toFixed(1)}%</td>
            <td class="py-2.5 px-3 text-emerald-300">${(t.cache_hit_rate * 100).toFixed(1)}%</td>
            <td class="py-2.5 px-3 font-mono">${t.p50_latency_ms} / ${t.p95_latency_ms}</td>
            <td class="py-2.5 px-3">${t.total_tokens.toLocaleString()}</td>
            <td class="py-2.5 pl-3 text-right font-mono text-rose-300">₹${t.cost_inr.toFixed(5)}</td>
          </tr>`
          )
          .join("")
      : `<tr><td colspan="7" class="py-6 text-center text-slate-500">No traces yet. Run the Refund Agent or send requests to /v1/chat/completions.</td></tr>`;

    // Chart.js Spend by Team
    const ctx = document.getElementById("spendChart");
    if (spendChartInstance) spendChartInstance.destroy();
    spendChartInstance = new Chart(ctx, {
      type: "bar",
      data: {
        labels: (s.spend_by_team || []).map((t) => t.team_name),
        datasets: [
          {
            label: "Spend (₹ INR)",
            data: (s.spend_by_team || []).map((t) => t.cost_inr),
            backgroundColor: "rgba(239, 68, 68, 0.7)",
            borderColor: "#ef4444",
            borderWidth: 1,
            borderRadius: 6,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: { legend: { display: false } },
        scales: {
          x: { ticks: { color: "#94a3b8", font: { size: 11 } }, grid: { display: false } },
          y: { ticks: { color: "#94a3b8", font: { size: 11 } }, grid: { color: "rgba(51,65,85,0.4)" } },
        },
      },
    });
  } catch (err) {
    toast(`Failed loading overview: ${err.message}`, "error");
  }
}

/* ==========================================
   TAB 2: TEAMS, KEYS, BUDGETS & POLICIES (G1)
   ========================================== */
async function loadTeams() {
  try {
    const teams = await apiJson("/api/teams");
    const container = document.getElementById("teams-list");
    container.innerHTML = teams.length
      ? teams
          .map((t) => {
            const pct = t.budget_inr > 0 ? Math.min(100, (t.spent_inr / t.budget_inr) * 100) : 100;
            const keysHtml = (t.api_keys || [])
              .map(
                (k) => `
              <div class="flex items-center justify-between text-[11px] bg-slate-900/90 px-2.5 py-1.5 rounded border border-slate-800">
                <div>
                  <span class="font-mono text-slate-200">${esc(k.key_prefix)}...</span>
                  <span class="text-slate-400 ml-2">${esc(k.name)} · ${k.rpm_limit} RPM</span>
                </div>
                <div class="flex items-center gap-2">
                  <span class="${k.is_active ? "text-emerald-400" : "text-red-400"}">${k.is_active ? "Active" : "Revoked"}</span>
                  ${
                    k.is_active
                      ? `<button onclick="revokeKey('${k.id}')" class="text-red-400 hover:underline">Revoke</button>`
                      : ""
                  }
                </div>
              </div>`
              )
              .join("");

            return `
            <div class="glass-card rounded-xl p-5 space-y-3">
              <div class="flex items-start justify-between gap-2">
                <div>
                  <h3 class="text-sm font-semibold text-white">${esc(t.name)}</h3>
                  <p class="text-[11px] text-slate-400">Policy: <span class="text-rose-300 font-medium">${esc(t.routing_policy)}</span> · Cache ≥ ${t.cache_similarity_threshold} (TTL ${t.cache_ttl_seconds}s)</p>
                </div>
                <div class="flex gap-1.5">
                  <select onchange="updateTeamPolicy('${t.id}', this.value)" class="text-[11px] px-2 py-1 rounded bg-slate-900 border border-slate-700 text-slate-200">
                    <option value="cheapest" ${t.routing_policy === "cheapest" ? "selected" : ""}>cheapest</option>
                    <option value="fastest" ${t.routing_policy === "fastest" ? "selected" : ""}>fastest</option>
                    <option value="best_quality" ${t.routing_policy === "best_quality" ? "selected" : ""}>best_quality</option>
                  </select>
                  <button onclick="renameTeam('${t.id}', '${esc(t.name)}')" class="text-[11px] px-2 py-1 rounded bg-slate-800 hover:bg-slate-700 text-slate-200">Rename</button>
                  <button onclick="issueNewKey('${t.id}')" class="text-[11px] px-2 py-1 rounded bg-slate-800 hover:bg-slate-700 text-slate-200">+ Key</button>
                  <button onclick="resetBudget('${t.id}')" class="text-[11px] px-2 py-1 rounded bg-slate-800 hover:bg-slate-700 text-amber-300">Reset ₹</button>
                </div>
              </div>
              <div>
                <div class="flex justify-between text-[11px] text-slate-400 mb-1">
                  <span>Budget: ₹${t.spent_inr.toFixed(4)} / ₹${t.budget_inr.toFixed(2)}</span>
                  <span>Tokens: ${t.tokens_used.toLocaleString()} / ${t.token_budget.toLocaleString()}</span>
                </div>
                <div class="w-full h-2 rounded-full bg-slate-800 overflow-hidden">
                  <div class="h-full bg-gradient-to-r from-red-500 to-rose-400" style="width:${pct.toFixed(1)}%"></div>
                </div>
              </div>
              <div class="text-[11px] text-slate-400">
                Blocked topics: ${(t.blocked_topics || []).length ? t.blocked_topics.map((b) => `<span class="px-1.5 py-0.5 rounded bg-red-500/15 text-red-300 mr-1">${esc(b)}</span>`).join("") : "None"}
              </div>
              <div class="text-[11px] text-slate-400">
                Shadow Traffic: ${t.shadow_enabled ? `<span class="text-sky-300">${Math.round(t.shadow_sample_rate * 100)}% → ${esc(t.shadow_provider)}/${esc(t.shadow_model)}</span>` : "Disabled"}
              </div>
              <div class="space-y-1.5 pt-1">${keysHtml}</div>
            </div>`;
          })
          .join("")
      : `<p class="text-xs text-slate-400">No teams created yet.</p>`;
  } catch (err) {
    toast(`Failed loading teams: ${err.message}`, "error");
  }
}

async function handleCreateTeam(e) {
  e.preventDefault();
  const fd = new FormData(e.target);
  const blocked = String(fd.get("blocked_topics") || "")
    .split(",")
    .map((s) => s.trim())
    .filter(Boolean);
  try {
    const res = await apiJson("/api/teams", {
      method: "POST",
      body: JSON.stringify({
        name: fd.get("name"),
        routing_policy: fd.get("routing_policy"),
        budget_inr: Number(fd.get("budget_inr") || 500),
        default_key_rpm: Number(fd.get("default_key_rpm") || 60),
        blocked_topics: blocked,
        cache_similarity_threshold: Number(fd.get("cache_similarity_threshold") || 0.92),
      }),
    });
    if (res.initial_api_key) {
      document.getElementById("new-key-value").textContent = res.initial_api_key;
      document.getElementById("new-key-banner").classList.remove("hidden");
    }
    e.target.reset();
    toast(`Created team '${res.name}'`, "success");
    loadTeams();
  } catch (err) {
    toast(err.message, "error");
  }
}

async function renameTeam(teamId, currentName) {
  const next = window.prompt("Enter new team name:", currentName);
  if (!next || next.trim() === currentName) return;
  try {
    await apiJson(`/api/teams/${teamId}`, {
      method: "PATCH",
      body: JSON.stringify({ name: next.trim() }),
    });
    toast(`Renamed team to '${next.trim()}'`, "success");
    loadTeams();
  } catch (err) {
    toast(err.message, "error");
  }
}

async function updateTeamPolicy(teamId, policy) {
  try {
    await apiJson(`/api/teams/${teamId}`, { method: "PATCH", body: JSON.stringify({ routing_policy: policy }) });
    toast(`Updated routing policy to '${policy}'`, "success");
    loadTeams();
  } catch (err) {
    toast(err.message, "error");
  }
}

async function issueNewKey(teamId) {
  try {
    const res = await apiJson(`/api/teams/${teamId}/keys`, {
      method: "POST",
      body: JSON.stringify({ name: "ui-key", rpm_limit: 60 }),
    });
    document.getElementById("new-key-value").textContent = res.api_key;
    document.getElementById("new-key-banner").classList.remove("hidden");
    toast("Issued new API key", "success");
    loadTeams();
  } catch (err) {
    toast(err.message, "error");
  }
}

async function revokeKey(keyId) {
  try {
    await apiJson(`/api/keys/${keyId}`, { method: "PATCH", body: JSON.stringify({ is_active: false }) });
    toast("API key revoked & evicted from Redis", "success");
    loadTeams();
  } catch (err) {
    toast(err.message, "error");
  }
}

async function resetBudget(teamId) {
  try {
    await apiJson(`/api/teams/${teamId}/reset-budget`, { method: "POST" });
    toast("Team budget counters reset", "success");
    loadTeams();
  } catch (err) {
    toast(err.message, "error");
  }
}

/* ==========================================
   TAB 3: PROMPT REGISTRY (M6)
   ========================================== */
async function loadPrompts() {
  try {
    const prompts = await apiJson("/api/prompts");
    const container = document.getElementById("prompts-list");
    container.innerHTML = prompts.length
      ? prompts
          .map((p) => {
            const versionsHtml = (p.versions || [])
              .map(
                (v) => `
              <div class="p-3 rounded-lg bg-slate-900/90 border ${v.is_live ? "border-emerald-500/50" : "border-slate-800"} space-y-2">
                <div class="flex items-center justify-between gap-2">
                  <div class="flex items-center gap-2">
                    <span class="text-xs font-mono font-bold text-white">v${v.version}</span>
                    ${v.is_live ? `<span class="text-[10px] px-2 py-0.5 rounded-full bg-emerald-500/20 text-emerald-300 border border-emerald-500/40">LIVE</span>` : ""}
                    <span class="text-[11px] text-slate-400">${esc(v.changelog || "")}</span>
                  </div>
                  ${
                    !v.is_live
                      ? `<button onclick="promotePrompt('${esc(p.name)}', ${v.version})" class="text-[11px] px-2.5 py-1 rounded bg-emerald-600 hover:bg-emerald-500 text-white font-medium">Promote to Live (Zero Deploy)</button>`
                      : ""
                  }
                </div>
                <pre class="text-[11px] text-slate-200 whitespace-pre-wrap font-mono bg-slate-950/70 p-2.5 rounded">${esc(v.template)}</pre>
                <p class="text-[11px] text-slate-400">Variables: ${(v.variables || []).length ? v.variables.map((x) => `<code class="text-rose-300">{{${esc(x)}}}</code>`).join(", ") : "None"}</p>
              </div>`
              )
              .join("");

            return `
            <div class="glass-card rounded-xl p-5 space-y-3">
              <div class="flex items-center justify-between">
                <div>
                  <h3 class="text-sm font-semibold text-white font-mono">${esc(p.name)}</h3>
                  <p class="text-xs text-slate-400">${esc(p.description || "No description")} · Live: v${p.live_version ?? "—"}</p>
                </div>
                <button onclick="addPromptVersionPrompt('${esc(p.name)}')" class="text-xs px-3 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-200">+ New Version</button>
              </div>
              <div class="space-y-2.5">${versionsHtml}</div>
            </div>`;
          })
          .join("")
      : `<p class="text-xs text-slate-400">No prompts registered yet.</p>`;
  } catch (err) {
    toast(`Failed loading prompts: ${err.message}`, "error");
  }
}

async function handleCreatePrompt(e) {
  e.preventDefault();
  const fd = new FormData(e.target);
  try {
    await apiJson("/api/prompts", {
      method: "POST",
      body: JSON.stringify({
        name: fd.get("name"),
        description: fd.get("description"),
        template: fd.get("template"),
        auto_promote: true,
      }),
    });
    e.target.reset();
    toast("Prompt created & v1 promoted live", "success");
    loadPrompts();
  } catch (err) {
    toast(err.message, "error");
  }
}

async function addPromptVersionPrompt(name) {
  const tpl = window.prompt(`Enter new template for '${name}':`);
  if (!tpl) return;
  const changelog = window.prompt("Short changelog note:", "Prompt refinement") || "";
  try {
    await apiJson(`/api/prompts/${encodeURIComponent(name)}/versions`, {
      method: "POST",
      body: JSON.stringify({ template: tpl, changelog, promote: false }),
    });
    toast(`Created new version for '${name}'`, "success");
    loadPrompts();
  } catch (err) {
    toast(err.message, "error");
  }
}

async function promotePrompt(name, version) {
  try {
    await apiJson(`/api/prompts/${encodeURIComponent(name)}/promote`, {
      method: "POST",
      body: JSON.stringify({ version }),
    });
    toast(`Promoted '${name}' to v${version} live (zero deploy!)`, "success");
    loadPrompts();
  } catch (err) {
    toast(err.message, "error");
  }
}

/* ==========================================
   TAB 4: EVALS LAB (M6)
   ========================================== */
async function loadEvals() {
  try {
    const [datasets, prompts, runs, catalog] = await Promise.all([
      apiJson("/api/evals/datasets"),
      apiJson("/api/prompts"),
      apiJson("/api/evals/runs"),
      catalogCache ? Promise.resolve(catalogCache) : apiJson("/api/providers/catalog"),
    ]);
    catalogCache = catalog;

    const dsSelect = document.getElementById("eval-dataset-select");
    dsSelect.innerHTML = datasets.length
      ? datasets.map((d) => `<option value="${esc(d.id)}">${esc(d.name)} (${d.item_count} items)</option>`).join("")
      : `<option value="">No datasets</option>`;

    const pSelect = document.getElementById("eval-prompt-select");
    pSelect.innerHTML = prompts.length
      ? prompts.map((p) => `<option value="${esc(p.name)}">${esc(p.name)} (${p.version_count} vers)</option>`).join("")
      : `<option value="">No prompts</option>`;

    const enabledModels = (catalog.models || []).filter((m) => m.enabled);
    const modelOpts = enabledModels
      .map((m) => `<option value="${esc(m.provider)}::${esc(m.model_id)}">${esc(m.provider)} / ${esc(m.model_id)}</option>`)
      .join("");
    document.getElementById("eval-model-1").innerHTML = modelOpts;
    document.getElementById("eval-model-2").innerHTML = modelOpts;
    if (enabledModels.length > 1) {
      document.getElementById("eval-model-2").selectedIndex = 1;
    }

    document.getElementById("eval-datasets-list").innerHTML = datasets.length
      ? datasets
          .map(
            (d) => `
          <div class="p-3 rounded-lg bg-slate-900/90 border border-slate-800 flex justify-between items-center">
            <div>
              <p class="font-medium text-white">${esc(d.name)}</p>
              <p class="text-slate-400">${esc(d.description || "")}</p>
            </div>
            <span class="px-2 py-0.5 rounded bg-slate-800 text-slate-300">${d.item_count} rows</span>
          </div>`
          )
          .join("")
      : `<p class="text-slate-500">No eval datasets yet.</p>`;

    document.getElementById("eval-runs-list").innerHTML = runs.length
      ? runs
          .map((r) => {
            const variants = r.summary?.variants || [];
            const winner = r.summary?.winner;
            const tableHtml = variants.length
              ? `<table class="w-full text-left text-xs mt-3">
                  <thead class="text-slate-400 border-b border-slate-800">
                    <tr>
                      <th class="py-1.5">Prompt Ver</th>
                      <th class="py-1.5">Provider / Model</th>
                      <th class="py-1.5">Accuracy</th>
                      <th class="py-1.5">Pass Rate</th>
                      <th class="py-1.5">p50 / p95 (ms)</th>
                      <th class="py-1.5 text-right">Total Cost (₹)</th>
                    </tr>
                  </thead>
                  <tbody class="divide-y divide-slate-800/60">
                    ${variants
                      .map((v) => {
                        const isWin =
                          winner &&
                          winner.prompt_version === v.prompt_version &&
                          winner.model === v.model &&
                          winner.provider === v.provider;
                        return `<tr class="${isWin ? "bg-emerald-500/10" : ""}">
                          <td class="py-2 font-mono font-semibold text-white">v${v.prompt_version} ${isWin ? '<span class="ml-1 text-[10px] px-1.5 py-0.5 rounded bg-emerald-500/20 text-emerald-300">WINNER</span>' : ""}</td>
                          <td class="py-2">${esc(v.provider)} / <span class="font-mono">${esc(v.model)}</span></td>
                          <td class="py-2 font-semibold text-emerald-300">${(v.avg_accuracy * 100).toFixed(1)}%</td>
                          <td class="py-2">${(v.pass_rate * 100).toFixed(1)}% (${v.passed_count}/${v.samples})</td>
                          <td class="py-2 font-mono">${v.p50_latency_ms} / ${v.p95_latency_ms}</td>
                          <td class="py-2 text-right font-mono text-rose-300">₹${v.total_cost_inr.toFixed(5)}</td>
                        </tr>`;
                      })
                      .join("")}
                  </tbody>
                </table>`
              : "";

            return `
            <div class="p-4 rounded-xl bg-slate-900/80 border border-slate-800">
              <div class="flex items-center justify-between">
                <div>
                  <h3 class="text-xs font-semibold text-white">${esc(r.name)}</h3>
                  <p class="text-[11px] text-slate-400">Prompt: <span class="font-mono">${esc(r.prompt_name)}</span> · Status: <span class="uppercase font-semibold text-sky-300">${esc(r.status)}</span></p>
                </div>
                ${
                  winner
                    ? `<button onclick="promotePrompt('${esc(r.prompt_name)}', ${winner.prompt_version})" class="text-[11px] px-2.5 py-1 rounded bg-emerald-600 hover:bg-emerald-500 text-white">Promote Winner (v${winner.prompt_version})</button>`
                    : ""
                }
              </div>
              ${tableHtml}
            </div>`;
          })
          .join("")
      : `<p class="text-xs text-slate-500">No eval runs yet.</p>`;
  } catch (err) {
    toast(`Failed loading evals: ${err.message}`, "error");
  }
}

async function handleLaunchEval(e) {
  e.preventDefault();
  const fd = new FormData(e.target);
  const versions = String(fd.get("versions") || "1,2")
    .split(",")
    .map((x) => Number(x.trim()))
    .filter((n) => Number.isInteger(n) && n >= 1);
  const parseModel = (raw) => {
    const [provider, model] = String(raw || "").split("::");
    return { provider, model };
  };
  const models = [parseModel(fd.get("model_1")), parseModel(fd.get("model_2"))].filter(
    (m) => m.provider && m.model
  );
  try {
    await apiJson("/api/evals/runs", {
      method: "POST",
      body: JSON.stringify({
        name: fd.get("name"),
        dataset_id: fd.get("dataset_id"),
        prompt_name: fd.get("prompt_name"),
        versions,
        models,
      }),
    });
    toast("Eval run queued on Redis Stream!", "success");
    loadEvals();
  } catch (err) {
    toast(err.message, "error");
  }
}

/* ==========================================
   TAB 5: SHADOW TRAFFIC (G3)
   ========================================== */
async function loadShadowReport() {
  try {
    const rep = await apiJson("/api/shadow/report?hours=168");
    const grid = document.getElementById("shadow-pairs-grid");
    grid.innerHTML = (rep.pairs || []).length
      ? rep.pairs
          .map(
            (p) => `
          <div class="p-4 rounded-xl bg-slate-900/90 border border-slate-800 space-y-2 text-xs">
            <div class="flex justify-between items-center">
              <span class="font-mono font-semibold text-white">${esc(p.primary_provider)}/${esc(p.primary_model)} → ${esc(p.shadow_provider)}/${esc(p.shadow_model)}</span>
              <span class="px-2 py-0.5 rounded bg-sky-500/20 text-sky-300">${p.samples} samples</span>
            </div>
            <div class="grid grid-cols-3 gap-2 pt-1">
              <div class="bg-slate-950/70 p-2 rounded">
                <p class="text-[10px] text-slate-400">Semantic Agreement</p>
                <p class="text-sm font-bold text-emerald-300">${(p.avg_semantic_similarity * 100).toFixed(1)}%</p>
              </div>
              <div class="bg-slate-950/70 p-2 rounded">
                <p class="text-[10px] text-slate-400">Latency Delta</p>
                <p class="text-sm font-bold ${p.avg_latency_delta_ms <= 0 ? "text-emerald-300" : "text-amber-300"}">${p.avg_latency_delta_ms >= 0 ? "+" : ""}${p.avg_latency_delta_ms} ms</p>
              </div>
              <div class="bg-slate-950/70 p-2 rounded">
                <p class="text-[10px] text-slate-400">Cost Savings</p>
                <p class="text-sm font-bold ${p.cost_savings_pct >= 0 ? "text-emerald-300" : "text-rose-300"}">${p.cost_savings_pct}%</p>
              </div>
            </div>
          </div>`
          )
          .join("")
      : `<p class="text-xs text-slate-500">No shadow comparisons recorded yet. Enable Shadow Traffic on a team to collect data.</p>`;

    document.getElementById("shadow-recent-tbody").innerHTML = (rep.recent || []).length
      ? rep.recent
          .map(
            (r) => `
          <tr>
            <td class="py-2 pr-3 font-mono text-sky-300 cursor-pointer hover:underline" onclick="openTraceDrawer('${esc(r.trace_id)}')">${esc(r.trace_id)}</td>
            <td class="py-2 px-3 font-mono">${esc(r.primary_provider)} → ${esc(r.shadow_provider)}</td>
            <td class="py-2 px-3 font-semibold text-emerald-300">${r.semantic_similarity != null ? (r.semantic_similarity * 100).toFixed(1) + "%" : "—"}</td>
            <td class="py-2 px-3 font-mono">${r.latency_delta_ms >= 0 ? "+" : ""}${r.latency_delta_ms} ms</td>
            <td class="py-2 px-3 font-mono">₹${r.cost_delta_inr.toFixed(5)}</td>
            <td class="py-2 pl-3 text-[11px] text-slate-400 max-w-xs truncate">${esc(r.shadow_preview || r.error || "")}</td>
          </tr>`
          )
          .join("")
      : `<tr><td colspan="6" class="py-6 text-center text-slate-500">No shadow samples yet.</td></tr>`;
  } catch (err) {
    toast(`Failed loading shadow report: ${err.message}`, "error");
  }
}

/* ==========================================
   TAB 5B: A/B ROUTING & ONLINE METRICS
   ========================================== */
async function loadABExperiments() {
  try {
    const [exps, teams, catalog] = await Promise.all([
      apiJson("/api/ab/experiments"),
      apiJson("/api/teams"),
      catalogCache ? Promise.resolve(catalogCache) : apiJson("/api/providers/catalog"),
    ]);
    catalogCache = catalog;

    const tSel = document.getElementById("ab-team-select");
    tSel.innerHTML =
      `<option value="">All Teams (Global)</option>` +
      teams.map((t) => `<option value="${esc(t.id)}">${esc(t.name)}</option>`).join("");

    const enabledModels = (catalog.models || []).filter((m) => m.enabled);
    const modelOpts = enabledModels
      .map((m) => `<option value="${esc(m.provider)}::${esc(m.model_id)}">${esc(m.provider)} / ${esc(m.model_id)}</option>`)
      .join("");
    document.getElementById("ab-model-a").innerHTML = modelOpts;
    document.getElementById("ab-model-b").innerHTML = modelOpts;
    if (enabledModels.length > 1) document.getElementById("ab-model-b").selectedIndex = 1;

    document.getElementById("ab-experiments-list").innerHTML = exps.length
      ? exps
          .map((item) => {
            const e = item.experiment;
            const rows = (item.variants || [])
              .map(
                (v) => `
              <tr>
                <td class="py-2 font-mono font-semibold text-white">${esc(v.variant)}</td>
                <td class="py-2">${v.requests} (${v.traffic_share_pct}%)</td>
                <td class="py-2">${(v.error_rate * 100).toFixed(1)}%</td>
                <td class="py-2 font-mono">${v.p50_latency_ms} / ${v.p95_latency_ms} ms</td>
                <td class="py-2 font-mono text-rose-300">₹${v.avg_cost_inr.toFixed(6)}</td>
                <td class="py-2 text-right font-mono">₹${v.total_cost_inr.toFixed(5)}</td>
              </tr>`
              )
              .join("");

            return `
            <div class="glass-card rounded-xl p-5 space-y-3 text-xs">
              <div class="flex items-center justify-between gap-2">
                <div>
                  <h3 class="text-sm font-semibold text-white">${esc(e.name)} <span class="ml-2 text-[10px] px-2 py-0.5 rounded-full ${e.is_active ? "bg-emerald-500/20 text-emerald-300" : "bg-slate-700 text-slate-300"}">${e.is_active ? "ACTIVE" : "PAUSED"}</span></h3>
                  <p class="text-[11px] text-slate-400">A (${e.variant_a.traffic_pct}%): <span class="font-mono">${esc(e.variant_a.provider)}/${esc(e.variant_a.model)}</span> · B (${e.variant_b.traffic_pct}%): <span class="font-mono">${esc(e.variant_b.provider)}/${esc(e.variant_b.model)}</span></p>
                </div>
                <div class="flex gap-2">
                  <button onclick="toggleABActive('${e.id}', ${!e.is_active})" class="px-2.5 py-1 rounded bg-slate-800 hover:bg-slate-700 text-slate-200">${e.is_active ? "Pause" : "Resume"}</button>
                  <button onclick="deleteABExperiment('${e.id}')" class="px-2.5 py-1 rounded bg-red-950/80 hover:bg-red-900 text-red-200">Delete</button>
                </div>
              </div>
              <p class="text-xs text-sky-300 bg-sky-500/10 border border-sky-500/20 rounded-lg px-3 py-2">${esc(item.recommendation)}</p>
              <table class="w-full text-left text-xs">
                <thead class="text-slate-400 border-b border-slate-800">
                  <tr>
                    <th class="py-1.5">Variant</th>
                    <th class="py-1.5">Requests</th>
                    <th class="py-1.5">Error Rate</th>
                    <th class="py-1.5">p50 / p95</th>
                    <th class="py-1.5">Avg Cost (₹)</th>
                    <th class="py-1.5 text-right">Total Spend (₹)</th>
                  </tr>
                </thead>
                <tbody class="divide-y divide-slate-800/60">${rows || '<tr><td colspan="6" class="py-4 text-center text-slate-500">No traffic recorded for this experiment yet.</td></tr>'}</tbody>
              </table>
            </div>`;
          })
          .join("")
      : `<p class="text-xs text-slate-500">No A/B experiments configured yet.</p>`;
  } catch (err) {
    toast(`Failed loading A/B experiments: ${err.message}`, "error");
  }
}

async function handleCreateAB(e) {
  e.preventDefault();
  const fd = new FormData(e.target);
  const [pa, ma] = String(fd.get("model_a") || "").split("::");
  const [pb, mb] = String(fd.get("model_b") || "").split("::");
  try {
    await apiJson("/api/ab/experiments", {
      method: "POST",
      body: JSON.stringify({
        name: fd.get("name"),
        team_id: fd.get("team_id") || null,
        traffic_split_b: Number(fd.get("traffic_split_b") || 0.5),
        variant_a_provider: pa,
        variant_a_model: ma,
        variant_b_provider: pb,
        variant_b_model: mb,
      }),
    });
    e.target.reset();
    toast("A/B routing experiment launched!", "success");
    loadABExperiments();
  } catch (err) {
    toast(err.message, "error");
  }
}

async function toggleABActive(id, isActive) {
  try {
    await apiJson(`/api/ab/experiments/${id}`, {
      method: "PATCH",
      body: JSON.stringify({ is_active: isActive }),
    });
    toast(isActive ? "Experiment resumed" : "Experiment paused", "success");
    loadABExperiments();
  } catch (err) {
    toast(err.message, "error");
  }
}

async function deleteABExperiment(id) {
  try {
    await apiJson(`/api/ab/experiments/${id}`, { method: "DELETE" });
    toast("Experiment deleted", "success");
    loadABExperiments();
  } catch (err) {
    toast(err.message, "error");
  }
}

/* ==========================================
   TAB 6: TRACES EXPLORER (M7)
   ========================================== */
async function loadTraces(forcedTraceId = null) {
  if (forcedTraceId) {
    document.getElementById("trace-filter-id").value = forcedTraceId;
  }
  const params = new URLSearchParams({ limit: "60" });
  const tid = document.getElementById("trace-filter-id").value.trim();
  const prov = document.getElementById("trace-filter-provider").value;
  if (tid) params.set("trace_id", tid);
  if (prov) params.set("provider", prov);
  if (document.getElementById("trace-filter-cache").checked) params.set("cache_hit", "true");
  if (document.getElementById("trace-filter-fallback").checked) params.set("fallback_used", "true");
  if (document.getElementById("trace-filter-errors").checked) params.set("is_error", "true");

  try {
    const data = await apiJson(`/api/traces?${params.toString()}`);
    const tbody = document.getElementById("traces-tbody");
    tbody.innerHTML = (data.items || []).length
      ? data.items
          .map((t) => {
            const badges = [];
            if (t.cache_hit) badges.push(`<span class="px-1.5 py-0.5 rounded bg-emerald-500/20 text-emerald-300">CACHE</span>`);
            if (t.fallback_used) badges.push(`<span class="px-1.5 py-0.5 rounded bg-amber-500/20 text-amber-300">FALLBACK</span>`);
            if ((t.pii_redacted_types || []).length) badges.push(`<span class="px-1.5 py-0.5 rounded bg-purple-500/20 text-purple-300">PII</span>`);
            if (t.guardrail_blocked) badges.push(`<span class="px-1.5 py-0.5 rounded bg-red-500/20 text-red-300">BLOCKED</span>`);
            if (t.repair_retry_used) badges.push(`<span class="px-1.5 py-0.5 rounded bg-sky-500/20 text-sky-300">REPAIR</span>`);
            if (t.tool_calls_count > 0) badges.push(`<span class="px-1.5 py-0.5 rounded bg-indigo-500/20 text-indigo-300">TOOLS:${t.tool_calls_count}</span>`);
            const stColor = t.status_code >= 400 ? "text-red-400" : "text-emerald-400";
            return `
            <tr class="hover:bg-slate-800/40 cursor-pointer" onclick="openTraceDrawer('${esc(t.trace_id)}')">
              <td class="py-2 pr-3 text-slate-400 whitespace-nowrap">${new Date(t.created_at).toLocaleTimeString()}</td>
              <td class="py-2 px-3 font-mono text-sky-300">${esc(t.trace_id)}</td>
              <td class="py-2 px-3 text-slate-200">${esc(t.team_name)}</td>
              <td class="py-2 px-3 font-mono">${esc(t.provider || "—")} <span class="text-slate-400">${esc(t.resolved_model || "")}</span></td>
              <td class="py-2 px-3">${t.total_tokens}</td>
              <td class="py-2 px-3 font-mono text-rose-300">₹${t.cost_inr.toFixed(5)}</td>
              <td class="py-2 px-3 font-mono">${t.latency_ms} ms</td>
              <td class="py-2 px-3 font-semibold ${stColor}">${t.status_code}</td>
              <td class="py-2 pl-3 space-x-1 text-[10px]">${badges.join("") || "—"}</td>
            </tr>`;
          })
          .join("")
      : `<tr><td colspan="9" class="py-6 text-center text-slate-500">No traces matching filters.</td></tr>`;
  } catch (err) {
    toast(`Failed loading traces: ${err.message}`, "error");
  }
}

async function openTraceDrawer(traceId) {
  try {
    const data = await apiJson(`/api/traces/${encodeURIComponent(traceId)}`);
    document.getElementById("drawer-trace-id").textContent = `${data.trace_id} (${data.span_count} span${data.span_count === 1 ? "" : "s"})`;
    document.getElementById("drawer-spans").innerHTML = data.spans
      .map(
        (s, idx) => `
      <div class="p-4 rounded-xl bg-slate-900 border border-slate-800 space-y-2 text-xs">
        <div class="flex items-center justify-between">
          <span class="font-semibold text-white">Span #${idx + 1} · ${esc(s.provider || "gateway")} / ${esc(s.resolved_model || s.requested_model)}</span>
          <span class="font-mono ${s.status_code >= 400 ? "text-red-400" : "text-emerald-400"}">HTTP ${s.status_code} · ${s.latency_ms} ms</span>
        </div>
        <div class="grid grid-cols-3 gap-2 text-[11px] text-slate-400">
          <div>Tokens: <span class="text-slate-200">${s.prompt_tokens} in / ${s.completion_tokens} out</span></div>
          <div>Cost: <span class="text-rose-300 font-mono">₹${s.cost_inr.toFixed(6)}</span></div>
          <div>GW Overhead: <span class="text-slate-200">${s.gateway_overhead_ms} ms</span></div>
          <div>Policy: <span class="text-slate-200">${esc(s.routing_policy)}</span></div>
          <div>Prompt: <span class="text-slate-200">${s.prompt_name ? `${esc(s.prompt_name)}@v${s.prompt_version}` : "—"}</span></div>
          <div>PII Redacted: <span class="text-purple-300">${(s.pii_redacted_types || []).join(", ") || "none"}</span></div>
        </div>
        ${s.fallback_used ? `<p class="text-[11px] text-amber-300">Fallback used after failed providers: ${esc((s.failed_providers || []).join(", "))}</p>` : ""}
        ${s.request_preview ? `<div><p class="text-[10px] uppercase text-slate-500">Redacted Request Preview</p><pre class="mt-1 p-2 rounded bg-slate-950 text-slate-300 whitespace-pre-wrap text-[11px]">${esc(s.request_preview)}</pre></div>` : ""}
        ${s.response_preview ? `<div><p class="text-[10px] uppercase text-slate-500">Redacted Response Preview</p><pre class="mt-1 p-2 rounded bg-slate-950 text-slate-300 whitespace-pre-wrap text-[11px]">${esc(s.response_preview)}</pre></div>` : ""}
        ${s.error_message ? `<div><p class="text-[10px] uppercase text-red-400">Error</p><pre class="mt-1 p-2 rounded bg-red-950/40 text-red-200 whitespace-pre-wrap text-[11px]">${esc(s.error_message)}</pre></div>` : ""}
      </div>`
      )
      .join("");
    document.getElementById("trace-drawer").classList.remove("hidden");
  } catch (err) {
    toast(`Could not open trace: ${err.message}`, "error");
  }
}

function closeTraceDrawer() {
  document.getElementById("trace-drawer").classList.add("hidden");
}

/* ==========================================
   TAB 7: REFUND AGENT PLAYGROUND (M8)
   ========================================== */
async function loadAgentPlayground() {
  try {
    const [scenRes, ordRes] = await Promise.all([
      fetch(`${AGENT_BASE}/scenarios`).then((r) => r.json()),
      fetch(`${AGENT_BASE}/orders`).then((r) => r.json()),
    ]);
    document.getElementById("agent-scenarios").innerHTML = (scenRes.scenarios || [])
      .map(
        (sc) => `
      <button
        type="button"
        onclick="fillScenario(${esc(JSON.stringify(sc.message))})"
        class="text-[11px] px-2.5 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 border border-slate-700 text-slate-200 transition"
      >
        ${esc(sc.title)}
      </button>`
      )
      .join("");

    document.getElementById("mock-orders-list").innerHTML = (ordRes.orders || [])
      .map(
        (o) => `
      <div class="p-3 rounded-lg bg-slate-900/90 border border-slate-800 space-y-1">
        <div class="flex justify-between items-center">
          <span class="font-mono font-bold text-white">${esc(o.order_id)}</span>
          <span class="text-[10px] px-1.5 py-0.5 rounded bg-slate-800 text-slate-300 uppercase">${esc(o.status)} · ${esc(o.customer_tier)}</span>
        </div>
        <p class="text-slate-300">${esc(o.restaurant_name)} · ₹${o.total_inr}</p>
        <p class="text-[11px] text-slate-400">Delay: ${o.delay_mins}m · Trust: ${o.trust_score} · Past refunds: ${o.past_refund_count}</p>
        ${
          (o.refunds || []).length
            ? `<div class="pt-1">${o.refunds.map((r) => `<span class="text-[10px] px-1.5 py-0.5 rounded ${r.status === "approved" ? "bg-emerald-500/20 text-emerald-300" : "bg-amber-500/20 text-amber-300"}">${esc(r.status.toUpperCase())} ${esc(r.refund_id)} (₹${r.amount_inr})</span>`).join(" ")}</div>`
            : ""
        }
      </div>`
      )
      .join("");
  } catch (err) {
    toast(`Refund agent service unavailable: ${err.message}`, "error");
  }
}

function fillScenario(msg) {
  document.getElementById("agent-input").value = msg;
}

async function resetMockOrders() {
  try {
    await fetch(`${AGENT_BASE}/orders/reset`, { method: "POST" });
    toast("Mock orders DB reset to clean seed state", "success");
    loadAgentPlayground();
  } catch (err) {
    toast(err.message, "error");
  }
}

async function handleAgentSend(e) {
  e.preventDefault();
  const input = document.getElementById("agent-input");
  const btn = document.getElementById("agent-send-btn");
  const panel = document.getElementById("agent-result-panel");
  const chaos = document.getElementById("agent-chaos-select").value || null;
  const msg = input.value.trim();
  if (!msg) return;

  btn.disabled = true;
  btn.textContent = "Resolving...";
  try {
    const resp = await fetch(`${AGENT_BASE}/chat`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message: msg, chaos_header: chaos }),
    });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.detail || `HTTP ${resp.status}`);

    const stepsHtml = (data.tool_steps || [])
      .map(
        (s) => `
      <div class="p-2.5 rounded-lg bg-slate-900 border border-slate-800 text-[11px] font-mono">
        <span class="text-rose-300">[Hop ${s.hop}]</span> <span class="text-white font-semibold">${esc(s.tool)}</span>(${esc(JSON.stringify(s.arguments))})
        <pre class="mt-1 text-emerald-300 whitespace-pre-wrap">${esc(JSON.stringify(s.result, null, 2))}</pre>
      </div>`
      )
      .join("");

    panel.classList.remove("hidden");
    panel.innerHTML = `
      <div class="flex items-center justify-between">
        <div>
          <p class="text-xs font-semibold text-white">Agent Resolution</p>
          <p class="text-[11px] text-slate-400">Trace: <span class="font-mono text-sky-300">${esc(data.trace_id)}</span> · ${data.llm_hops.length} LLM hops · ₹${data.total_cost_inr.toFixed(6)} · ${data.total_latency_ms} ms</p>
        </div>
        <button onclick="openTraceDrawer('${esc(data.trace_id)}')" class="text-xs px-3 py-1.5 rounded-lg bg-sky-600 hover:bg-sky-500 text-white font-medium">
          Inspect Trace →
        </button>
      </div>
      <div class="p-4 rounded-xl bg-slate-900/90 border border-emerald-500/30 text-sm text-slate-100 whitespace-pre-wrap">${esc(data.reply)}</div>
      <div class="space-y-2">
        <p class="text-xs font-semibold text-slate-300">Tool Execution Steps (${(data.tool_steps || []).length})</p>
        ${stepsHtml || '<p class="text-xs text-slate-500">No tools invoked.</p>'}
      </div>
    `;
    loadAgentPlayground();
  } catch (err) {
    toast(`Agent error: ${err.message}`, "error");
  } finally {
    btn.disabled = false;
    btn.textContent = "Send to Agent";
  }
}

// Initial boot
refreshActiveTab();
