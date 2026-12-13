from __future__ import annotations

import hashlib
import hmac
import time

UI_SESSION_COOKIE = "eazyface_session"
UI_SESSION_TTL_SECONDS = 86_400  # 24 hours
_SIGNING_SALT = b"EazyFaceProcessor::ui-session-v1::"


def _signing_key(password: str) -> bytes:
    return hashlib.sha256(_SIGNING_SALT + password.encode("utf-8")).digest()


def create_session_token(password: str, *, ttl_seconds: int = UI_SESSION_TTL_SECONDS) -> str:
    """Create a stateless HMAC-SHA256 signed session token (safe across multi-worker Uvicorn)."""
    expires_at = int(time.time()) + int(ttl_seconds)
    payload = f"v1:{expires_at}"
    sig = hmac.new(_signing_key(password), payload.encode("ascii"), hashlib.sha256).hexdigest()
    return f"{payload}:{sig}"


def verify_session_token(token: str | None, password: str) -> bool:
    """Verify stateless HMAC-SHA256 signed session token and expiration."""
    if not token or not password:
        return False
    parts = token.split(":")
    if len(parts) != 3 or parts[0] != "v1":
        return False
    try:
        expires_at = int(parts[1])
    except ValueError:
        return False
    if expires_at < int(time.time()):
        return False
    payload = f"{parts[0]}:{parts[1]}"
    expected = hmac.new(_signing_key(password), payload.encode("ascii"), hashlib.sha256).hexdigest()
    return hmac.compare_digest(parts[2], expected)


def render_ui_html() -> str:
    """Return the self-contained HTML/CSS/JS Web Console for EazyFaceProcessor."""
    return _UI_HTML


_UI_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>EazyFaceProcessor Console</title>
  <style>
    :root {
      --bg: #0b1020;
      --bg-elev: #121a2f;
      --bg-card: #16203a;
      --bg-input: #0e1629;
      --border: #253252;
      --text: #e6edf7;
      --muted: #8ea0c0;
      --accent: #4f7cff;
      --accent-hover: #658dff;
      --ok: #22c55e;
      --warn: #f59e0b;
      --err: #ef4444;
      --radius: 12px;
      --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
      --sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
    }
    * { box-sizing: border-box; }
    html, body {
      margin: 0; padding: 0; background: var(--bg); color: var(--text);
      font-family: var(--sans); font-size: 14px; line-height: 1.5; min-height: 100vh;
    }
    a { color: #8ab4ff; text-decoration: none; }
    a:hover { text-decoration: underline; }
    button {
      font-family: inherit; cursor: pointer; border: 1px solid var(--border);
      background: var(--bg-card); color: var(--text); border-radius: 8px;
      padding: 8px 14px; font-size: 13px; font-weight: 500; transition: .15s ease;
    }
    button:hover { border-color: var(--accent); background: #1c294a; }
    button.primary { background: var(--accent); border-color: var(--accent); color: #fff; }
    button.primary:hover { background: var(--accent-hover); }
    button.danger { border-color: rgba(239,68,68,.4); color: #fca5a5; }
    button.danger:hover { background: rgba(239,68,68,.15); border-color: var(--err); }
    button:disabled { opacity: .55; cursor: not-allowed; }
    input[type="text"], input[type="password"], input[type="number"], select {
      background: var(--bg-input); border: 1px solid var(--border); color: var(--text);
      border-radius: 8px; padding: 9px 12px; font-size: 13px; font-family: inherit; outline: none;
    }
    input:focus, select:focus { border-color: var(--accent); }
    .hidden { display: none !important; }

    /* Login */
    #loginView {
      min-height: 100vh; display: flex; align-items: center; justify-content: center; padding: 24px;
      background: radial-gradient(circle at 20% 20%, rgba(79,124,255,.16), transparent 45%),
                  radial-gradient(circle at 80% 80%, rgba(34,197,94,.08), transparent 45%), var(--bg);
    }
    .login-card {
      width: 100%; max-width: 400px; background: var(--bg-elev); border: 1px solid var(--border);
      border-radius: 16px; padding: 32px; box-shadow: 0 24px 60px rgba(0,0,0,.45);
    }
    .brand { display: flex; align-items: center; gap: 10px; font-weight: 700; font-size: 18px; }
    .brand-badge {
      width: 34px; height: 34px; border-radius: 10px; background: linear-gradient(135deg, #4f7cff, #22c55e);
      display: grid; place-items: center; color: #fff; font-weight: 800; font-size: 15px;
    }
    .login-sub { color: var(--muted); font-size: 13px; margin: 8px 0 22px; }
    .field { display: flex; flex-direction: column; gap: 6px; margin-bottom: 14px; }
    .field label { font-size: 12px; color: var(--muted); font-weight: 500; }
    .alert {
      padding: 10px 12px; border-radius: 8px; font-size: 12.5px; margin-bottom: 14px;
      border: 1px solid transparent;
    }
    .alert.err { background: rgba(239,68,68,.12); border-color: rgba(239,68,68,.35); color: #fca5a5; }
    .alert.warn { background: rgba(245,158,11,.12); border-color: rgba(245,158,11,.35); color: #fcd34d; }
    .alert.ok { background: rgba(34,197,94,.12); border-color: rgba(34,197,94,.35); color: #86efac; }

    /* App Shell */
    header.topbar {
      position: sticky; top: 0; z-index: 20; background: rgba(11,16,32,.88); backdrop-filter: blur(10px);
      border-bottom: 1px solid var(--border); padding: 12px 24px;
      display: flex; align-items: center; justify-content: space-between; gap: 16px; flex-wrap: wrap;
    }
    .topbar-right { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
    .pill {
      display: inline-flex; align-items: center; gap: 6px; padding: 4px 10px; border-radius: 999px;
      font-size: 12px; font-weight: 600; border: 1px solid var(--border); background: var(--bg-card);
    }
    .pill.ok { border-color: rgba(34,197,94,.4); color: #86efac; background: rgba(34,197,94,.1); }
    .pill.err { border-color: rgba(239,68,68,.4); color: #fca5a5; background: rgba(239,68,68,.1); }
    .pill.info { border-color: rgba(79,124,255,.4); color: #93c5fd; background: rgba(79,124,255,.1); }
    .dot { width: 8px; height: 8px; border-radius: 50%; background: currentColor; }

    nav.tabs {
      display: flex; gap: 6px; padding: 12px 24px 0; border-bottom: 1px solid var(--border);
      background: var(--bg-elev); overflow-x: auto;
    }
    .tab-btn {
      border: none; border-bottom: 2px solid transparent; border-radius: 8px 8px 0 0;
      background: transparent; color: var(--muted); padding: 10px 16px; font-size: 13.5px;
    }
    .tab-btn:hover { color: var(--text); background: rgba(255,255,255,.04); }
    .tab-btn.active { color: #fff; border-bottom-color: var(--accent); background: rgba(79,124,255,.1); }

    main.content { max-width: 1360px; margin: 0 auto; padding: 22px 24px 48px; }
    .grid { display: grid; gap: 16px; }
    .grid-kpi { grid-template-columns: repeat(auto-fit, minmax(175px, 1fr)); }
    .grid-2 { grid-template-columns: repeat(auto-fit, minmax(380px, 1fr)); }
    .card {
      background: var(--bg-elev); border: 1px solid var(--border); border-radius: var(--radius);
      padding: 18px;
    }
    .card-header {
      display: flex; align-items: center; justify-content: space-between; gap: 12px;
      margin-bottom: 14px; flex-wrap: wrap;
    }
    .card-title { font-size: 14px; font-weight: 600; color: var(--text); margin: 0; }
    .kpi-label { font-size: 12px; color: var(--muted); }
    .kpi-value { font-size: 26px; font-weight: 700; margin-top: 6px; font-variant-numeric: tabular-nums; }
    .kpi-sub { font-size: 11.5px; color: var(--muted); margin-top: 4px; }

    table { width: 100%; border-collapse: collapse; font-size: 12.5px; }
    th, td { text-align: left; padding: 9px 10px; border-bottom: 1px solid rgba(37,50,82,.7); }
    th { color: var(--muted); font-weight: 600; font-size: 11.5px; text-transform: uppercase; letter-spacing: .04em; }
    tr:last-child td { border-bottom: none; }
    .mono { font-family: var(--mono); }
    .kv-list { display: grid; grid-template-columns: 1fr auto; gap: 8px 16px; font-size: 13px; }
    .kv-k { color: var(--muted); }
    .kv-v { font-family: var(--mono); text-align: right; word-break: break-all; }

    .status-badge {
      display: inline-block; padding: 2px 8px; border-radius: 6px; font-family: var(--mono);
      font-size: 11.5px; font-weight: 600;
    }
    .s2xx { background: rgba(34,197,94,.16); color: #86efac; }
    .s4xx { background: rgba(245,158,11,.16); color: #fcd34d; }
    .s5xx { background: rgba(239,68,68,.16); color: #fca5a5; }

    /* Playground */
    .dropzone {
      border: 2px dashed var(--border); border-radius: var(--radius); padding: 22px;
      text-align: center; background: var(--bg-input); cursor: pointer; transition: .15s;
    }
    .dropzone:hover, .dropzone.drag { border-color: var(--accent); background: rgba(79,124,255,.08); }
    .controls-row { display: flex; flex-wrap: wrap; gap: 14px; align-items: center; margin: 14px 0; }
    .check-label { display: inline-flex; align-items: center; gap: 6px; font-size: 13px; color: var(--text); cursor: pointer; }
    .preview-img { max-width: 100%; max-height: 460px; border-radius: 10px; border: 1px solid var(--border); display: block; }
    .faces-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(220px, 1fr)); gap: 12px; margin-top: 14px; }
    .face-card {
      background: var(--bg-card); border: 1px solid var(--border); border-radius: 10px; padding: 12px;
      display: flex; flex-direction: column; gap: 8px;
    }
    .face-head { display: flex; gap: 10px; align-items: center; }
    .face-crop { width: 64px; height: 64px; border-radius: 8px; object-fit: cover; border: 1px solid var(--border); }
    pre.json-box {
      background: var(--bg-input); border: 1px solid var(--border); border-radius: 10px;
      padding: 14px; overflow: auto; max-height: 360px; font-family: var(--mono); font-size: 12px; margin: 0;
    }
    .bar-wrap { width: 90px; height: 6px; background: var(--bg-input); border-radius: 4px; overflow: hidden; display: inline-block; vertical-align: middle; margin-left: 6px; }
    .bar-fill { height: 100%; background: var(--accent); }
    .muted { color: var(--muted); }
  </style>
</head>
<body>
  <!-- LOGIN VIEW -->
  <section id="loginView">
    <div class="login-card">
      <div class="brand">
        <div class="brand-badge">EF</div>
        <div>EazyFaceProcessor</div>
      </div>
      <div class="login-sub">Sign in to view live statistics, full configuration, and test face vision endpoints.</div>
      <div id="loginError" class="alert err hidden"></div>
      <form id="loginForm">
        <div class="field">
          <label for="passwordInput">Admin Password</label>
          <input id="passwordInput" type="password" placeholder="Enter password" autocomplete="current-password" required />
        </div>
        <button id="loginBtn" type="submit" class="primary" style="width:100%; padding:10px;">Sign In</button>
      </form>
      <div style="margin-top:16px; font-size:12px; color:var(--muted); display:flex; justify-content:space-between;">
        <a href="/docs" target="_blank">Swagger /docs</a>
        <a href="/health/ready" target="_blank">/health/ready</a>
        <a href="/metrics" target="_blank">/metrics</a>
      </div>
    </div>
  </section>

  <!-- MAIN CONSOLE VIEW -->
  <section id="appView" class="hidden">
    <header class="topbar">
      <div class="brand">
        <div class="brand-badge">EF</div>
        <div>
          <div>EazyFaceProcessor</div>
          <div id="subVersion" class="muted" style="font-size:11.5px; font-weight:400;">Console v2.0.0</div>
        </div>
      </div>
      <div class="topbar-right">
        <span id="statusPill" class="pill ok"><span class="dot"></span><span id="statusText">Ready</span></span>
        <span id="devicePill" class="pill info">CPU</span>
        <span id="modelPill" class="pill">buffalo_l</span>
        <label class="check-label" style="font-size:12px; color:var(--muted);">
          <input id="autoRefreshChk" type="checkbox" checked /> Auto-refresh (5s)
        </label>
        <button id="refreshBtn" type="button">Refresh</button>
        <button id="logoutBtn" type="button" class="danger">Logout</button>
      </div>
    </header>

    <nav class="tabs">
      <button class="tab-btn active" data-tab="overview">Overview &amp; Statistics</button>
      <button class="tab-btn" data-tab="config">Full Configuration</button>
      <button class="tab-btn" data-tab="extract">Extract Faces</button>
      <button class="tab-btn" data-tab="compare">Compare (1:1)</button>
      <button class="tab-btn" data-tab="redact">Redact / Blur</button>
    </nav>

    <main class="content">
      <div id="defaultPwdBanner" class="alert warn hidden">
        Default UI password is active. For production deployments, set <code>PROCESSOR_UI_PASSWORD</code> in your environment.
      </div>

      <!-- TAB: OVERVIEW & STATISTICS -->
      <div id="tab-overview" class="tab-panel">
        <div class="grid grid-kpi" style="margin-bottom:16px;">
          <div class="card"><div class="kpi-label">Total Requests</div><div id="kpiRequests" class="kpi-value">0</div><div id="kpiUptime" class="kpi-sub">Uptime: —</div></div>
          <div class="card"><div class="kpi-label">Faces Detected</div><div id="kpiFaces" class="kpi-value">0</div><div id="kpiModelFp" class="kpi-sub">Fingerprint: —</div></div>
          <div class="card"><div class="kpi-label">Avg Latency</div><div id="kpiAvgMs" class="kpi-value">0 ms</div><div id="kpiMaxMs" class="kpi-sub">Max: 0 ms</div></div>
          <div class="card"><div class="kpi-label">In-Flight / Capacity</div><div id="kpiInflight" class="kpi-value">0 / 4</div><div id="kpiConcurrency" class="kpi-sub">Timeout: 30s</div></div>
          <div class="card"><div class="kpi-label">Error Rate</div><div id="kpiErrorRate" class="kpi-value">0%</div><div id="kpiErrors" class="kpi-sub">Errors: 0 · Rate-limited: 0</div></div>
        </div>

        <div class="grid grid-2" style="margin-bottom:16px;">
          <div class="card">
            <div class="card-header">
              <h3 class="card-title">Endpoint Statistics</h3>
              <span class="muted" style="font-size:12px;">Current worker process</span>
            </div>
            <div style="overflow-x:auto;">
              <table>
                <thead>
                  <tr><th>Endpoint</th><th>Reqs</th><th>2xx</th><th>4xx</th><th>5xx</th><th>Faces</th><th>Avg ms</th><th>Max ms</th></tr>
                </thead>
                <tbody id="endpointsTbody"><tr><td colspan="8" class="muted">No requests yet.</td></tr></tbody>
              </table>
            </div>
          </div>

          <div class="card">
            <div class="card-header">
              <h3 class="card-title">Runtime &amp; Loaded Model</h3>
              <div style="display:flex; gap:10px; font-size:12px;">
                <a href="/docs" target="_blank">Swagger</a>
                <a href="/redoc" target="_blank">ReDoc</a>
                <a href="/metrics" target="_blank">Prometheus</a>
              </div>
            </div>
            <div id="runtimeKv" class="kv-list"></div>
          </div>
        </div>

        <div class="card">
          <div class="card-header">
            <h3 class="card-title">Recent Requests (Last 50)</h3>
            <span id="lastUpdated" class="muted" style="font-size:12px;">—</span>
          </div>
          <div style="overflow-x:auto;">
            <table>
              <thead>
                <tr><th>Time (UTC)</th><th>Method</th><th>Endpoint</th><th>Status</th><th>Duration</th><th>Client</th><th>Request ID</th></tr>
              </thead>
              <tbody id="recentTbody"><tr><td colspan="7" class="muted">No requests recorded yet.</td></tr></tbody>
            </table>
          </div>
        </div>
      </div>

      <!-- TAB: FULL CONFIGURATION -->
      <div id="tab-config" class="tab-panel hidden">
        <div class="grid grid-2" style="margin-bottom:16px;">
          <div class="card">
            <div class="card-header"><h3 class="card-title">Server &amp; Runtime</h3></div>
            <div id="cfgServerKv" class="kv-list"></div>
          </div>
          <div class="card">
            <div class="card-header"><h3 class="card-title">Model &amp; Vision Pipeline</h3></div>
            <div id="cfgModelKv" class="kv-list"></div>
          </div>
          <div class="card">
            <div class="card-header"><h3 class="card-title">Limits &amp; Backpressure</h3></div>
            <div id="cfgLimitsKv" class="kv-list"></div>
          </div>
          <div class="card">
            <div class="card-header"><h3 class="card-title">Security &amp; Authentication</h3></div>
            <div id="cfgSecurityKv" class="kv-list"></div>
          </div>
        </div>
        <div class="card">
          <div class="card-header">
            <h3 class="card-title">Raw Overview Snapshot (Config + Statistics JSON)</h3>
            <button id="copyJsonBtn" type="button">Copy JSON</button>
          </div>
          <pre id="rawJsonPre" class="json-box">{}</pre>
        </div>
      </div>

      <!-- TAB: EXTRACT FACES -->
      <div id="tab-extract" class="tab-panel hidden">
        <div class="card" style="margin-bottom:16px;">
          <div class="card-header"><h3 class="card-title">Extract Faces &amp; Embeddings</h3></div>
          <div id="extractDrop" class="dropzone">
            <input id="extractFile" type="file" accept="image/*" class="hidden" />
            <div id="extractDropText">Click or drop an image here (JPEG, PNG, WEBP, HEIC)</div>
          </div>
          <div class="controls-row">
            <label class="check-label"><input id="optQuality" type="checkbox" checked /> Quality (FQA)</label>
            <label class="check-label"><input id="optLandmarks" type="checkbox" checked /> Landmarks</label>
            <label class="check-label"><input id="optAttributes" type="checkbox" /> Attributes</label>
            <label class="check-label"><input id="optLiveness" type="checkbox" /> Liveness</label>
            <label class="check-label">Min Conf: <input id="optMinConf" type="number" step="0.05" min="0" max="1" value="0.0" style="width:72px;" /></label>
            <button id="runExtractBtn" class="primary" type="button">Run Extract</button>
          </div>
          <div id="extractErr" class="alert err hidden"></div>
        </div>
        <div id="extractResult" class="grid grid-2 hidden">
          <div class="card">
            <div class="card-header"><h3 class="card-title">Annotated Image</h3><span id="extractMeta" class="muted" style="font-size:12px;"></span></div>
            <img id="extractAnnotatedImg" class="preview-img" alt="Annotated" />
          </div>
          <div class="card">
            <div class="card-header"><h3 class="card-title">Detected Faces (<span id="extractCount">0</span>)</h3></div>
            <div id="extractFacesGrid" class="faces-grid"></div>
          </div>
        </div>
      </div>

      <!-- TAB: COMPARE -->
      <div id="tab-compare" class="tab-panel hidden">
        <div class="card" style="margin-bottom:16px;">
          <div class="card-header"><h3 class="card-title">Compare Faces (1:1 / Pairwise)</h3></div>
          <div class="grid grid-2">
            <div class="field"><label>Source Image</label><input id="cmpSrcFile" type="file" accept="image/*" /></div>
            <div class="field"><label>Target Image</label><input id="cmpTgtFile" type="file" accept="image/*" /></div>
          </div>
          <div class="controls-row">
            <label class="check-label">Threshold: <input id="cmpThreshold" type="number" step="0.05" min="-1" max="1" value="0.4" style="width:80px;" /></label>
            <button id="runCompareBtn" class="primary" type="button">Compare Images</button>
          </div>
          <div id="compareErr" class="alert err hidden"></div>
          <div id="compareOut" class="hidden" style="margin-top:12px;"></div>
        </div>
      </div>

      <!-- TAB: REDACT -->
      <div id="tab-redact" class="tab-panel hidden">
        <div class="card">
          <div class="card-header"><h3 class="card-title">Privacy Face Redaction</h3></div>
          <div class="controls-row">
            <input id="redactFile" type="file" accept="image/*" />
            <select id="redactMethod">
              <option value="blur">Gaussian Blur</option>
              <option value="pixelate">Pixelate</option>
              <option value="solid">Solid Mask</option>
            </select>
            <label class="check-label">Strength: <input id="redactStrength" type="number" min="1" max="100" value="35" style="width:72px;" /></label>
            <label class="check-label">Padding: <input id="redactPadding" type="number" step="0.05" min="0" max="1" value="0.1" style="width:72px;" /></label>
            <button id="runRedactBtn" class="primary" type="button">Redact Faces</button>
          </div>
          <div id="redactErr" class="alert err hidden"></div>
          <div id="redactOut" class="hidden" style="margin-top:14px;">
            <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:10px;">
              <span id="redactMeta" class="muted"></span>
              <a id="redactDownload" download="redacted.jpg"><button type="button">Download Image</button></a>
            </div>
            <img id="redactImg" class="preview-img" alt="Redacted" />
          </div>
        </div>
      </div>
    </main>
  </section>

  <script>
    let overviewData = null;
    let refreshTimer = null;

    const $ = (id) => document.getElementById(id);
    const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

    function fmtUptime(sec) {
      sec = Math.floor(sec || 0);
      const d = Math.floor(sec / 86400);
      const h = Math.floor((sec % 86400) / 3600);
      const m = Math.floor((sec % 3600) / 60);
      const s = sec % 60;
      return (d ? d + "d " : "") + h + "h " + m + "m " + s + "s";
    }

    function renderKv(el, rows) {
      el.innerHTML = rows.map(([k, v]) => `<div class="kv-k">${esc(k)}</div><div class="kv-v">${esc(v)}</div>`).join("");
    }

    function statusClass(code) {
      if (code >= 500) return "s5xx";
      if (code >= 400) return "s4xx";
      return "s2xx";
    }

    async function checkSession() {
      try {
        const res = await fetch("/ui/api/session", { credentials: "same-origin" });
        const data = await res.json();
        if (data.authenticated) {
          showApp();
        } else {
          showLogin();
        }
      } catch {
        showLogin();
      }
    }

    function showLogin() {
      stopAutoRefresh();
      $("appView").classList.add("hidden");
      $("loginView").classList.remove("hidden");
      $("passwordInput").focus();
    }

    function showApp() {
      $("loginView").classList.add("hidden");
      $("appView").classList.remove("hidden");
      loadOverview();
      startAutoRefresh();
    }

    function startAutoRefresh() {
      stopAutoRefresh();
      if ($("autoRefreshChk").checked) {
        refreshTimer = setInterval(loadOverview, 5000);
      }
    }

    function stopAutoRefresh() {
      if (refreshTimer) { clearInterval(refreshTimer); refreshTimer = null; }
    }

    $("loginForm").addEventListener("submit", async (e) => {
      e.preventDefault();
      $("loginError").classList.add("hidden");
      $("loginBtn").disabled = true;
      try {
        const res = await fetch("/ui/api/login", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          credentials: "same-origin",
          body: JSON.stringify({ password: $("passwordInput").value }),
        });
        if (!res.ok) {
          const err = await res.json().catch(() => ({}));
          $("loginError").textContent = err.detail || "Invalid password.";
          $("loginError").classList.remove("hidden");
          return;
        }
        $("passwordInput").value = "";
        showApp();
      } catch (err) {
        $("loginError").textContent = "Connection error: " + err.message;
        $("loginError").classList.remove("hidden");
      } finally {
        $("loginBtn").disabled = false;
      }
    });

    $("logoutBtn").addEventListener("click", async () => {
      await fetch("/ui/api/logout", { method: "POST", credentials: "same-origin" });
      showLogin();
    });

    $("refreshBtn").addEventListener("click", loadOverview);
    $("autoRefreshChk").addEventListener("change", () => {
      if ($("autoRefreshChk").checked) startAutoRefresh(); else stopAutoRefresh();
    });

    document.querySelectorAll(".tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
        document.querySelectorAll(".tab-panel").forEach((p) => p.classList.add("hidden"));
        btn.classList.add("active");
        $("tab-" + btn.dataset.tab).classList.remove("hidden");
      });
    });

    async function loadOverview() {
      try {
        const res = await fetch("/ui/api/overview", { credentials: "same-origin" });
        if (res.status === 401) { showLogin(); return; }
        const data = await res.json();
        overviewData = data;
        renderOverview(data);
      } catch (err) {
        console.error("Failed to load overview", err);
      }
    }

    function renderOverview(data) {
      const st = data.statistics || {};
      const cfg = data.config || {};
      const sys = data.system || {};
      const model = data.modelInfo || {};

      $("subVersion").textContent = `${sys.service || "EazyFaceProcessor"} v${sys.version || "2.0.0"} · PID ${sys.pid || "—"}`;
      const ready = data.status === "ready";
      $("statusPill").className = "pill " + (ready ? "ok" : "err");
      $("statusText").textContent = ready ? "Ready" : "Unavailable";
      $("devicePill").textContent = cfg.model?.device || "CPU";
      $("modelPill").textContent = model.pack || cfg.model?.modelPack || "—";

      if (cfg.security?.uiUsingDefaultPassword) {
        $("defaultPwdBanner").classList.remove("hidden");
      } else {
        $("defaultPwdBanner").classList.add("hidden");
      }

      $("kpiRequests").textContent = (st.totalRequests ?? 0).toLocaleString();
      $("kpiUptime").textContent = "Uptime: " + fmtUptime(st.uptimeSeconds);
      $("kpiFaces").textContent = (st.totalFacesDetected ?? 0).toLocaleString();
      $("kpiModelFp").textContent = "Fingerprint: " + (model.fingerprint || "—");
      $("kpiAvgMs").textContent = (st.avgDurationMs ?? 0) + " ms";
      $("kpiMaxMs").textContent = "Max: " + (st.maxDurationMs ?? 0) + " ms";
      $("kpiInflight").textContent = `${st.inflightRequests ?? 0} / ${cfg.limits?.maxConcurrency ?? "—"}`;
      $("kpiConcurrency").textContent = `Timeout: ${cfg.limits?.requestTimeoutSeconds ?? "—"}s · Batch max: ${cfg.limits?.maxBatchSize ?? "—"}`;
      $("kpiErrorRate").textContent = (st.errorRatePercent ?? 0) + "%";
      $("kpiErrors").textContent = `Errors: ${st.totalErrors ?? 0} · Rate-limited: ${st.rateLimitedTotal ?? 0}`;
      $("lastUpdated").textContent = "Updated " + new Date().toLocaleTimeString();

      renderKv($("runtimeKv"), [
        ["Service Status", data.status],
        ["Recognition Model", model.recognitionModel || "—"],
        ["Embedding Dimensions", model.embeddingDim ?? "—"],
        ["Detector Input Size", model.detSize ? `${model.detSize}×${model.detSize}` : "—"],
        ["Enabled Modules", (model.enabledModules || []).join(", ") || "—"],
        ["Model Fingerprint", model.fingerprint || "—"],
        ["Passive Liveness", data.livenessEnabled ? "Enabled" : "Not configured"],
        ["Python / Platform", `${sys.pythonVersion || "—"} (${sys.platform || "—"})`],
        ["Worker PID", sys.pid ?? "—"],
        ["Started At (UTC)", st.startedAt || "—"],
      ]);

      const eps = st.endpoints || [];
      if (!eps.length) {
        $("endpointsTbody").innerHTML = '<tr><td colspan="8" class="muted">No API requests recorded yet.</td></tr>';
      } else {
        const maxAvg = Math.max(1, ...eps.map((e) => e.avgDurationMs || 0));
        $("endpointsTbody").innerHTML = eps.map((e) => `
          <tr>
            <td class="mono">${esc(e.endpoint)}</td>
            <td>${e.requests}</td>
            <td style="color:#86efac">${e.status2xx}</td>
            <td style="color:#fcd34d">${e.status4xx}</td>
            <td style="color:#fca5a5">${e.status5xx}</td>
            <td>${e.facesDetected}</td>
            <td class="mono">${e.avgDurationMs} ms<span class="bar-wrap"><span class="bar-fill" style="width:${Math.min(100, Math.round((e.avgDurationMs / maxAvg) * 100))}%"></span></span></td>
            <td class="mono">${e.maxDurationMs} ms</td>
          </tr>`).join("");
      }

      const recent = st.recentRequests || [];
      if (!recent.length) {
        $("recentTbody").innerHTML = '<tr><td colspan="7" class="muted">No requests recorded yet.</td></tr>';
      } else {
        $("recentTbody").innerHTML = recent.map((r) => `
          <tr>
            <td class="mono muted">${esc((r.timestamp || "").replace("T", " ").slice(0, 19))}</td>
            <td class="mono">${esc(r.method)}</td>
            <td class="mono">${esc(r.endpoint)}</td>
            <td><span class="status-badge ${statusClass(r.statusCode)}">${r.statusCode}</span></td>
            <td class="mono">${r.durationMs} ms</td>
            <td class="mono">${esc(r.clientKeyId)}</td>
            <td class="mono muted">${esc(r.requestId)}</td>
          </tr>`).join("");
      }

      // Config cards
      renderKv($("cfgServerKv"), [
        ["PROCESSOR_HOST", cfg.server?.host],
        ["PROCESSOR_PORT", cfg.server?.port],
        ["PROCESSOR_LOG_JSON", String(cfg.server?.logJson)],
        ["PROCESSOR_UI_ENABLED", String(cfg.server?.uiEnabled)],
      ]);
      renderKv($("cfgModelKv"), [
        ["PROCESSOR_CTX_ID", `${cfg.model?.ctxId} (${cfg.model?.device})`],
        ["PROCESSOR_MODEL_PACK", cfg.model?.modelPack],
        ["PROCESSOR_DET_SIZE", `${cfg.model?.detSize} px`],
        ["PROCESSOR_ENABLED_MODULES", (cfg.model?.enabledModules || []).join(", ")],
        ["PROCESSOR_ORT_THREADS", cfg.model?.ortThreads === 0 ? "0 (auto)" : cfg.model?.ortThreads],
        ["PROCESSOR_LIVENESS_MODEL_PATH", cfg.model?.livenessModelPath || "(not set)"],
        ["PROCESSOR_LIVENESS_THRESHOLD", cfg.model?.livenessThreshold],
      ]);
      renderKv($("cfgLimitsKv"), [
        ["PROCESSOR_MAX_UPLOAD_BYTES", `${cfg.limits?.maxUploadMb} MB (${(cfg.limits?.maxUploadBytes ?? 0).toLocaleString()} B)`],
        ["PROCESSOR_MAX_PIXELS", `${cfg.limits?.maxMegapixels} MP (${(cfg.limits?.maxPixels ?? 0).toLocaleString()})`],
        ["PROCESSOR_MAX_FACES", cfg.limits?.maxFaces],
        ["PROCESSOR_MAX_BATCH_SIZE", cfg.limits?.maxBatchSize],
        ["PROCESSOR_MAX_CONCURRENCY", cfg.limits?.maxConcurrency],
        ["PROCESSOR_REQUEST_TIMEOUT_SECONDS", `${cfg.limits?.requestTimeoutSeconds} s`],
        ["PROCESSOR_RATE_LIMIT_RPM", cfg.limits?.rateLimitRpm === 0 ? "0 (disabled)" : `${cfg.limits?.rateLimitRpm} req/min`],
      ]);
      const keySummary = Object.entries(cfg.security?.apiKeys || {}).map(([k, v]) => `${k}: ${v}`).join(", ") || "(none — open API)";
      renderKv($("cfgSecurityKv"), [
        ["API Key Auth Enabled", cfg.security?.apiKeyAuthEnabled ? "Yes" : "No"],
        ["Configured API Keys", `${cfg.security?.apiKeyCount ?? 0} (${keySummary})`],
        ["UI Password Status", cfg.security?.uiUsingDefaultPassword ? "Default (P@ssw0rd@1)" : "Custom (PROCESSOR_UI_PASSWORD)"],
      ]);
      $("rawJsonPre").textContent = JSON.stringify(data, null, 2);
    }

    $("copyJsonBtn").addEventListener("click", async () => {
      if (!overviewData) return;
      await navigator.clipboard.writeText(JSON.stringify(overviewData, null, 2));
      $("copyJsonBtn").textContent = "Copied!";
      setTimeout(() => ($("copyJsonBtn").textContent = "Copy JSON"), 1500);
    });

    // --- Extract Playground ---
    let selectedExtractFile = null;
    const drop = $("extractDrop");
    drop.addEventListener("click", () => $("extractFile").click());
    drop.addEventListener("dragover", (e) => { e.preventDefault(); drop.classList.add("drag"); });
    drop.addEventListener("dragleave", () => drop.classList.remove("drag"));
    drop.addEventListener("drop", (e) => {
      e.preventDefault(); drop.classList.remove("drag");
      if (e.dataTransfer.files[0]) setExtractFile(e.dataTransfer.files[0]);
    });
    $("extractFile").addEventListener("change", (e) => { if (e.target.files[0]) setExtractFile(e.target.files[0]); });
    function setExtractFile(f) {
      selectedExtractFile = f;
      $("extractDropText").textContent = `Selected: ${f.name} (${(f.size / 1024).toFixed(1)} KB)`;
    }

    $("runExtractBtn").addEventListener("click", async () => {
      $("extractErr").classList.add("hidden");
      if (!selectedExtractFile) {
        $("extractErr").textContent = "Please choose an image first.";
        $("extractErr").classList.remove("hidden");
        return;
      }
      const fd = new FormData();
      fd.append("image", selectedExtractFile);
      fd.append("includeAnnotatedImage", "true");
      fd.append("includeFacePhotos", "true");
      fd.append("includeEmbeddings", "true");
      fd.append("includeQuality", $("optQuality").checked ? "true" : "false");
      fd.append("includeLandmarks", $("optLandmarks").checked ? "true" : "false");
      fd.append("includeAttributes", $("optAttributes").checked ? "true" : "false");
      fd.append("includeLiveness", $("optLiveness").checked ? "true" : "false");
      fd.append("minConfidence", $("optMinConf").value || "0");
      $("runExtractBtn").disabled = true;
      try {
        const res = await fetch("/api/v1/image/faces/extract", { method: "POST", body: fd, credentials: "same-origin" });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail?.message || data.detail || "Extraction failed");
        $("extractResult").classList.remove("hidden");
        $("extractMeta").textContent = `${data.sourceImage.width}×${data.sourceImage.height} · ${data.processingTimeMs} ms`;
        if (data.annotatedImage) {
          $("extractAnnotatedImg").src = `data:${data.annotatedImage.mediaType};base64,${data.annotatedImage.base64}`;
        }
        $("extractCount").textContent = data.persons.length;
        $("extractFacesGrid").innerHTML = data.persons.map((p, idx) => {
          const img = p.photo ? `<img class="face-crop" src="data:${p.photo.mediaType};base64,${p.photo.base64}" />` : "";
          const q = p.quality ? `<div>Quality: <b>${Math.round(p.quality.overallScore * 100)}%</b> (${p.quality.isAcceptable ? "OK" : p.quality.reasons.join(", ")})</div>` : "";
          const attr = p.attributes && (p.attributes.age != null || p.attributes.gender) ? `<div>Attr: ${esc(p.attributes.gender || "—")}, age ${esc(p.attributes.age ?? "—")}</div>` : "";
          const live = p.liveness ? `<div>Liveness: <b>${p.liveness.isLive ? "Live" : "Spoof"}</b> (${(p.liveness.score * 100).toFixed(1)}%)</div>` : "";
          return `<div class="face-card">
            <div class="face-head">${img}<div><div style="font-weight:600">${esc(p.id)}</div><div class="muted" style="font-size:12px;">Conf: ${(p.confidence * 100).toFixed(1)}%</div><div class="muted mono" style="font-size:11px;">${p.boundingBox.width}×${p.boundingBox.height}px</div></div></div>
            <div style="font-size:12px;">${q}${attr}${live}</div>
          </div>`;
        }).join("") || '<div class="muted">No faces detected.</div>';
        loadOverview();
      } catch (err) {
        $("extractErr").textContent = err.message;
        $("extractErr").classList.remove("hidden");
      } finally {
        $("runExtractBtn").disabled = false;
      }
    });

    // --- Compare Playground ---
    $("runCompareBtn").addEventListener("click", async () => {
      $("compareErr").classList.add("hidden");
      const src = $("cmpSrcFile").files[0];
      const tgt = $("cmpTgtFile").files[0];
      if (!src || !tgt) {
        $("compareErr").textContent = "Please select both Source and Target images.";
        $("compareErr").classList.remove("hidden");
        return;
      }
      const fd = new FormData();
      fd.append("sourceImage", src);
      fd.append("targetImage", tgt);
      fd.append("threshold", $("cmpThreshold").value || "0.4");
      $("runCompareBtn").disabled = true;
      try {
        const res = await fetch("/api/v1/image/faces/compare", { method: "POST", body: fd, credentials: "same-origin" });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail?.message || data.detail || "Comparison failed");
        const out = $("compareOut");
        out.classList.remove("hidden");
        const sim = data.similarity != null ? (data.similarity * 100).toFixed(2) + "%" : "N/A";
        out.innerHTML = `
          <div class="alert ${data.matched ? "ok" : "warn"}">
            <b>${data.matched ? "MATCH" : "NO MATCH"}</b> — Best similarity: <b>${sim}</b> (threshold: ${data.threshold}) · ${data.processingTimeMs} ms
          </div>
          <pre class="json-box">${esc(JSON.stringify(data, null, 2))}</pre>`;
        loadOverview();
      } catch (err) {
        $("compareErr").textContent = err.message;
        $("compareErr").classList.remove("hidden");
      } finally {
        $("runCompareBtn").disabled = false;
      }
    });

    // --- Redact Playground ---
    $("runRedactBtn").addEventListener("click", async () => {
      $("redactErr").classList.add("hidden");
      const f = $("redactFile").files[0];
      if (!f) {
        $("redactErr").textContent = "Please select an image to redact.";
        $("redactErr").classList.remove("hidden");
        return;
      }
      const fd = new FormData();
      fd.append("image", f);
      fd.append("method", $("redactMethod").value);
      fd.append("strength", $("redactStrength").value || "35");
      fd.append("padding", $("redactPadding").value || "0.1");
      $("runRedactBtn").disabled = true;
      try {
        const res = await fetch("/api/v1/image/faces/redact", { method: "POST", body: fd, credentials: "same-origin" });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail?.message || data.detail || "Redaction failed");
        const srcUrl = `data:${data.redactedImage.mediaType};base64,${data.redactedImage.base64}`;
        $("redactImg").src = srcUrl;
        $("redactDownload").href = srcUrl;
        $("redactMeta").textContent = `Redacted ${data.redactedFaceCount} face(s) using ${data.method} in ${data.processingTimeMs} ms`;
        $("redactOut").classList.remove("hidden");
        loadOverview();
      } catch (err) {
        $("redactErr").textContent = err.message;
        $("redactErr").classList.remove("hidden");
      } finally {
        $("runRedactBtn").disabled = false;
      }
    });

    checkSession();
  </script>
</body>
</html>
"""
