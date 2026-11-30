import { useEffect, useState, useRef, useCallback } from "react";
import {
  LineChart, Line, BarChart, Bar, Cell,
  XAxis, YAxis, CartesianGrid, Tooltip,
  ResponsiveContainer, ReferenceLine,
} from "recharts";

/* Import the new Dynamic ML/DL Statistics component */
import DynamicMLDLStats from "./components/DynamicMLDLStats";

/* ═════════════════════════════════════════════════════════════
   OFFLINE EVALUATION METRICS (from training_meta.json)
══════════════════════════════════════════════════════════════ */
const OFFLINE_RF_METRICS = {
  accuracy: 0.9627,
  precision: 0.8893,
  recall: 0.6666,
  f1: 0.6988,
  weightedF1: 0.9475,
  binaryTpr: 0.93,
  binaryFpr: 0.0071,
};

const OFFLINE_DNN_METRICS = {
  accuracy: 0.9226,
  precision: 0.6078,
  recall: 0.7822,
  f1: 0.6213,
  weightedF1: 0.9292,
};

/* ═══════════════════════════════
   HELPERS
═══════════════════════════════ */
function fmt(ts) {
  if (!ts) return "—";
  try {
    return new Date(ts).toLocaleString("en-IN", {
      day: "2-digit", month: "short",
      hour: "2-digit", minute: "2-digit", second: "2-digit",
      hour12: false,
    });
  } catch { return String(ts); }
}

function topAttack(logs) {
  const freq = {};
  logs.forEach(l => {
    const t = l.attack_type;
    if (t && t !== "Normal" && t !== "Unknown" && t !== -1)
      freq[t] = (freq[t] || 0) + 1;
  });
  const e = Object.entries(freq).sort((a, b) => b[1] - a[1]);
  return e[0]?.[0] ?? "—";
}

const isAnomaly = l => l.anomaly === true || l.anomaly === -1;

/* ═══════════════════════════════
   SEVERITY CONFIG
═══════════════════════════════ */
const SEV = {
  CRITICAL: { color: "var(--color-critical)", bg: "rgba(255,56,56,0.08)"  },
  HIGH:     { color: "var(--color-high)",     bg: "rgba(255,107,53,0.08)" },
  MEDIUM:   { color: "var(--color-medium)",   bg: "rgba(255,170,0,0.08)"  },
  LOW:      { color: "var(--color-low)",      bg: "rgba(0,255,136,0.07)"  },
};
const sev = k => SEV[k] || SEV.LOW;

function Badge({ severity }) {
  const s = sev(severity);
  return (
    <span style={{
      display: "inline-block", padding: "2px 7px", borderRadius: "3px",
      fontSize: "0.6rem", fontWeight: 700, letterSpacing: "0.8px",
      textTransform: "uppercase",
      color: s.color, background: s.bg,
      border: `1px solid ${s.color}`,
      opacity: 0.9,
    }}>
      {severity}
    </span>
  );
}

/* ═══════════════════════════════
   CUSTOM CHART TOOLTIP
═══════════════════════════════ */
function ChartTip({ active, payload, label }) {
  if (!active || !payload?.length) return null;
  const isAnomKey = payload[0].dataKey === "anomaly";
  const val = payload[0].value;
  return (
    <div style={{
      background: "var(--bg-elevated)", border: "1px solid var(--border)",
      borderRadius: "4px", padding: "9px 13px",
      fontSize: "0.75rem", color: "var(--text-secondary)",
      boxShadow: "var(--shadow-lg)",
    }}>
      {isAnomKey ? (
        <>
          <div style={{ color: "var(--text-muted)", marginBottom: 3 }}>
            {payload[0].payload.timeLabel || label}
          </div>
          <div style={{ color: val === 1 ? "var(--color-critical)" : "var(--color-low)", fontWeight: 700 }}>
            {val === 1 ? "Anomaly" : "Normal"}
          </div>
        </>
      ) : (
        <>
          <div style={{ color: "var(--text-muted)", marginBottom: 3 }}>{label}</div>
          <div style={{ color: "var(--accent)", fontWeight: 700 }}>Count: {val}</div>
        </>
      )}
    </div>
  );
}

/* ═══════════════════════════════
   METRIC CARD
═══════════════════════════════ */
function MetricCard({ label, value, color }) {
  return (
    <div className="metric-card" style={{ borderLeftColor: color }}>
      <div className="metric-label">{label}</div>
      <div className="metric-value" style={{ color }}>{value}</div>
    </div>
  );
}

/* ═══════════════════════════════
   THEME TOGGLE
═══════════════════════════════ */
function ThemeToggle({ dark, onToggle }) {
  return (
    <div className="theme-toggle" onClick={onToggle} title="Toggle theme">
      <span className="toggle-icon">{dark ? "🌙" : "☀️"}</span>
      <div className={`toggle-track ${dark ? "on" : ""}`}>
        <div className="toggle-thumb" />
      </div>
    </div>
  );
}

/* ═══════════════════════════════
   DISTRIBUTION CHART
   height grows with bar count so
   there is no dead space below
═══════════════════════════════ */
const BAR_H   = 32;   // px per bar
const CHART_MIN = 160; // minimum height px

function DistributionChart({ data }) {
  if (!data.length) return (
    <div className="empty-state">
      <span className="empty-icon">📊</span>
      <span className="empty-text">No attack data yet</span>
    </div>
  );

  const sorted = [...data].sort((a, b) => a.count - b.count);
  const chartH = Math.max(CHART_MIN, sorted.length * BAR_H + 40);

  const maxCount = Math.max(...sorted.map(d => d.count));

  return (
    <div style={{ width: "100%", height: chartH }}>
      <ResponsiveContainer width="100%" height="100%">
        <BarChart
          data={sorted}
          layout="vertical"
          margin={{ top: 4, right: 48, bottom: 4, left: 90 }}
        >
          <CartesianGrid strokeDasharray="3 3" stroke="var(--border)" horizontal={false} />
          <XAxis type="number" tick={{ fill: "var(--text-muted)", fontSize: 11 }} axisLine={false} tickLine={false} allowDecimals={false} />
          <YAxis type="category" dataKey="type" width={86} tick={{ fill: "var(--text-secondary)", fontSize: 11 }} axisLine={false} tickLine={false} />
          <Tooltip content={<ChartTip />} cursor={{ fill: "var(--bg-hover)" }} />
          <Bar dataKey="count" radius={[0, 3, 3, 0]} maxBarSize={22}>
            {sorted.map((entry, i) => {
              const ratio = entry.count / maxCount;
              const fill = ratio > 0.75
                ? "var(--color-critical)"
                : ratio > 0.4
                  ? "var(--color-medium)"
                  : "var(--accent)";
              return <Cell key={entry.type} fill={fill} />;
            })}
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}

/* ═══════════════════════════════
   HELPER: Fetch with timeout
═══════════════════════════════ */
const API_TIMEOUT = 30000; // 30 seconds (increased for slower backend responses)

async function fetchWithTimeout(url, options = {}) {
  const controller = new AbortController();
  const id = setTimeout(() => controller.abort(), API_TIMEOUT);
  
  try {
    const response = await fetch(url, {
      ...options,
      signal: controller.signal,
    });
    return response;
  } finally {
    clearTimeout(id);
  }
}

/* ═══════════════════════════════
   MAIN DASHBOARD
═══════════════════════════════ */
export default function Dashboard() {
  const [logs,         setLogs]         = useState([]);
  const [alerts,       setAlerts]       = useState([]);
  const [chains,       setChains]       = useState([]);
  const [lastRefresh,  setLastRefresh]  = useState(null);
  const [loading,      setLoading]      = useState(true);
  const [errorMsg,     setErrorMsg]     = useState(null);
  const [clearing,     setClearing]     = useState(false);
  const [clearResult,  setClearResult]  = useState(null); // { success, message }
  const [darkMode,     setDarkMode]     = useState(true);
  
  // Ref to track unmount
  const isMounted = useRef(true);

  useEffect(() => {
    isMounted.current = true;
    return () => {
      isMounted.current = false;
    };
  }, []);

  useEffect(() => {
    if (!isMounted.current) return;
    document.documentElement.setAttribute(
      "data-theme", darkMode ? "dark" : "light"
    );
  }, [darkMode]);

  const API = import.meta.env.VITE_API_URL || "http://localhost:5000";

  const fetchData = useCallback(async () => {
    if (!isMounted.current) return;
    
    try {
      const [lr, ar, cr] = await Promise.all([
        fetchWithTimeout(`${API}/logs`),
        fetchWithTimeout(`${API}/alerts`),
        fetchWithTimeout(`${API}/attack-chains`),
      ]);
      
      if (!lr.ok || !ar.ok) throw new Error("API request failed");
      
      const [ld, ad, cd] = await Promise.all([
        lr.json(), ar.json(), cr.ok ? cr.json() : { chains: [] },
      ]);
      
      if (isMounted.current) {
        setLogs(ld);
        setAlerts(ad);
        setChains(cd.chains || []);
        setLastRefresh(new Date());
        setErrorMsg(null);
        setLoading(false);
      }
    } catch (err) {
      if (isMounted.current) {
        setErrorMsg(err.name === "AbortError" 
          ? "Connection timed out — retrying…" 
          : "Cannot reach backend — retrying…");
        setLoading(false);
      }
    }
  }, [API]);

  const clearAll = useCallback(async () => {
    if (!window.confirm("Clear all logs and alerts?")) return;
    
    setClearing(true);
    setClearResult(null);
    
    try {
      const response = await fetchWithTimeout(`${API}/clear`, { method: "DELETE" });
      
      if (!response.ok) {
        const errorData = await response.json().catch(() => ({}));
        throw new Error(errorData.error || `HTTP ${response.status}`);
      }
      
      const data = await response.json();
      
      // Clear local state only after successful response
      setLogs([]);
      setAlerts([]);
      setChains([]);
      setClearResult({ success: true, message: data.message || "All logs and alerts cleared successfully" });
      
    } catch (err) {
      if (err.name === "AbortError") {
        setClearResult({ success: false, message: "Clear operation timed out" });
      } else {
        setClearResult({ success: false, message: `Clear failed: ${err.message}` });
      }
    } finally {
      if (isMounted.current) {
        setClearing(false);
      }
    }
  }, [API]);

  // Initial fetch and polling
  useEffect(() => {
    fetchData();
    const id = setInterval(fetchData, 3000);
    return () => {
      clearInterval(id);
      isMounted.current = false;
    };
  }, [fetchData]);

  /* ── Fetch ML/DL stats (auto-refresh every 5 seconds) ── */
  const [stats, setStats] = useState(null);
  const [statsError, setStatsError] = useState(null);

  useEffect(() => {
    const fetchStats = async () => {
      try {
        const response = await fetchWithTimeout(`${API}/stats`);
        if (!response.ok) throw new Error();
        const data = await response.json();
        setStats(data);
        setStatsError(null);
      } catch (err) {
        if (err.name !== "AbortError") {
          setStatsError("Cannot fetch model statistics");
        }
      }
    };

    fetchStats();
    const statsInterval = setInterval(fetchStats, 5000);
    return () => {
      clearInterval(statsInterval);
      isMounted.current = false;
    };
  }, [API]);

  /* ── Derived values ── */
  const displayLogs  = logs.slice(0, 100);
  const total        = logs.length;
  const anomCount    = logs.filter(isAnomaly).length;
  const anomRate     = total > 0 ? ((anomCount / total) * 100).toFixed(1) : "0.0";
  const highCount    = alerts.filter(a => a.severity === "HIGH" || a.severity === "CRITICAL").length;
  const critCount    = alerts.filter(a => a.severity === "CRITICAL").length;
  const top          = topAttack(logs);

  let sysStatus = "normal";
  if (critCount >= 1 || highCount >= 3)                   sysStatus = "critical";
  else if (parseFloat(anomRate) > 20 || highCount >= 1)   sysStatus = "warning";

  /* ── Trend chart data (last 50) ── */
  const trendData = logs.slice(-50).map((l, i) => ({
    index: i + 1,
    anomaly: isAnomaly(l) ? 1 : 0,
    timeLabel: new Date(l.timestamp).toLocaleTimeString("en-IN", {
      hour: "2-digit", minute: "2-digit", second: "2-digit", hour12: false,
    }),
  }));

  /* ── Attack distribution (top 12) ── */
  const freq = {};
  logs.forEach(l => {
    const t = l.attack_type;
    if (t && t !== "Normal" && t !== "Unknown" && t !== -1)
      freq[t] = (freq[t] || 0) + 1;
  });
  const distData = Object.entries(freq)
    .map(([type, count]) => ({ type, count }))
    .sort((a, b) => b.count - a.count)
    .slice(0, 12);

  const recentAlerts = alerts.slice(0, 6);

  /* ════════════════════════════════
     RENDER
  ════════════════════════════════ */
  return (
    <div className="dashboard">

      {/* ── HEADER ── */}
      <header className="dash-header">
        <div className="header-left">
          <span className="logo-icon">⬡</span>
          <div>
            <div className="logo-text">AI SIEM</div>
            <div className="header-sub">AI-Powered Security Information &amp; Event Management System</div>
          </div>
        </div>

        <div className="header-right">
          <ThemeToggle dark={darkMode} onToggle={() => setDarkMode(d => !d)} />
          <button
            onClick={clearAll}
            disabled={clearing}
            style={{ color: "var(--color-critical)", borderColor: "var(--color-critical)" }}
          >
            {clearing ? "Clearing…" : "✕ Clear"}
          </button>
          <div className="status-indicator">
            <span className="live-dot" />
            <span className="live-label">Live</span>
          </div>
          <span className="time-stamp">
            {loading ? "Connecting…"
              : lastRefresh
                ? `${lastRefresh.toLocaleTimeString("en-IN", { hour12: false })}`
                : "Waiting…"}
          </span>
        </div>
      </header>

      {/* ── STATUS BANNER ── */}
      <div className={`status-banner ${sysStatus}`}>
        {sysStatus === "critical"
          ? "● CRITICAL — Active threat detected"
          : sysStatus === "warning"
            ? "● WARNING — Elevated anomaly rate"
            : "● All systems nominal"}
      </div>

      {/* ── ERROR ── */}
      {errorMsg && (
        <div style={{
          margin: "14px 40px 0",
          padding: "10px 14px",
          background: "color-mix(in srgb, var(--color-critical) 8%, transparent)",
          border: "1px solid var(--color-critical)",
          borderRadius: "4px",
          color: "var(--color-critical)",
          fontSize: "0.75rem",
        }}>
          ⚠ {errorMsg}
        </div>
      )}

      {/* ── CLEAR RESULT ── */}
      {clearResult && (
        <div style={{
          margin: "14px 40px 0",
          padding: "10px 14px",
          background: clearResult.success 
            ? "color-mix(in srgb, var(--color-low) 15%, transparent)" 
            : "color-mix(in srgb, var(--color-critical) 8%, transparent)",
          border: `1px solid ${clearResult.success ? "var(--color-low)" : "var(--color-critical)"}`,
          borderRadius: "4px",
          color: clearResult.success ? "var(--color-low)" : "var(--color-critical)",
          fontSize: "0.75rem",
        }}>
          {clearResult.success ? "✓" : "⚠"} {clearResult.message}
        </div>
      )}

      {/* ── CONTENT ── */}
      <div className="dashboard-content">

        {/* 1 ── OVERVIEW ── */}
        <div className="section">
          <div className="section-title">Overview</div>
          <div className="metrics-grid">
            <MetricCard label="Total Logs"   value={total}            color="var(--accent)"          />
            <MetricCard label="Anomaly Rate" value={`${anomRate}%`}   color="var(--color-medium)"    />
            <MetricCard label="High Alerts"  value={highCount}        color="var(--color-critical)"  />
            <MetricCard label="Top Attack"   value={top}              color="var(--color-low)"       />
          </div>
        </div>

        {/* 2 ── DYNAMIC ML/DL STATISTICS ── */}
        <DynamicMLDLStats logs={logs} />

        {/* 3 ── ALERTS + ATTACK DISTRIBUTION (side by side) ── */}
        <div className="two-col">
          <div className="section" style={{ margin: 0 }}>
            <div className="section-header-row">
              <div className="section-title">Recent Alerts</div>
              <span className="badge-count">{recentAlerts.length} shown</span>
            </div>

            {recentAlerts.length === 0 ? (
              <div className="empty-state">
                <span className="empty-icon">✓</span>
                <span className="empty-text">No anomalies detected</span>
              </div>
            ) : (
              <div className="alerts-list">
                {recentAlerts.map((a, i) => {
                  const s = sev(a.severity);
                  const msg = a.reason || a.message
                    || (a.attack_type
                      ? `${a.attack_type} — conf ${Number(a.confidence).toFixed(2)}`
                      : "Anomaly detected");
                  return (
                    <div key={a._id || i} className="alert-row fade-in" style={{ borderLeftColor: s.color, background: s.bg }}>
                      <div style={{ display: "flex", flexDirection: "column", gap: 5, flex: 1, minWidth: 0 }}>
                        <div style={{ display: "flex", alignItems: "center", gap: 7, flexWrap: "wrap" }}>
                          <Badge severity={a.severity} />
                          {a.attack_type && (
                            <span style={{ fontSize: "0.75rem", color: "var(--text-secondary)", fontWeight: 600 }}>
                              {a.attack_type}
                            </span>
                          )}
                        </div>
                        <span className="alert-message">{msg}</span>
                      </div>
                      <span className="alert-time">{fmt(a.timestamp)}</span>
                    </div>
                  );
                })}
              </div>
            )}
          </div>

          <div className="section" style={{ margin: 0 }}>
            <div className="section-title">Attack Distribution</div>
            <DistributionChart data={distData} />
          </div>
        </div>{/* /two-col */}

        {/* 4 ── ANOMALY TREND ── */}
        <div className="section">
          <div className="section-header-row">
            <div className="section-title">Anomaly Trend</div>
            <span className="badge-count">Last 50 events</span>
          </div>
          <div className="section-desc">Red dot = anomaly · Green dot = normal</div>

          {trendData.length === 0 ? (
            <div className="empty-state">
              <span className="empty-icon">📈</span>
              <span className="empty-text">Waiting for data…</span>
            </div>
          ) : (
            <div style={{ width: "100%", height: 240 }}>
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={trendData} margin={{ top: 6, right: 10, left: -10, bottom: 0 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="var(--border)" vertical={false} />
                  <XAxis dataKey="timeLabel" tick={{ fill: "var(--text-muted)", fontSize: 10 }} axisLine={false} tickLine={false} minTickGap={40} />
                  <YAxis ticks={[0, 1]} tickFormatter={v => v === 1 ? "Anomaly" : "Normal"} tick={{ fill: "var(--text-muted)", fontSize: 10 }} width={62} axisLine={false} tickLine={false} domain={[-0.1, 1.1]} />
                  <Tooltip content={<ChartTip />} />
                  <ReferenceLine y={1} stroke="var(--color-critical)" strokeDasharray="4 2" strokeOpacity={0.2} />
                  <Line
                    type="monotone" dataKey="anomaly"
                    stroke="var(--border-light)" strokeWidth={1}
                    dot={({ cx, cy, payload }) => (
                      <circle key={`d-${payload.index}`} cx={cx} cy={cy} r={3.5}
                        fill={payload.anomaly === 1 ? "var(--color-critical)" : "var(--color-low)"} stroke="none" />
                    )}
                    activeDot={{ r: 5, stroke: "var(--text-primary)", strokeWidth: 1.5 }}
                    isAnimationActive animationDuration={600}
                  />
                </LineChart>
              </ResponsiveContainer>
            </div>
          )}
        </div>

        {/* 5 ── ATTACK CHAINS ── */}
        <div className="section">
          <div className="section-header-row">
            <div className="section-title">Attack Chains</div>
            <span className="badge-count">
              {chains.length} pattern{chains.length !== 1 ? "s" : ""} · last 10 min
            </span>
          </div>

          {chains.length === 0 ? (
            <div className="empty-state">
              <span className="empty-icon">🔗</span>
              <span className="empty-text">No coordinated patterns detected</span>
            </div>
          ) : (
            <div className="alerts-list">
              {chains.map((c, i) => {
                const s = sev(c.severity);
                return (
                  <div key={i} className="alert-row" style={{ borderLeftColor: s.color, background: s.bg }}>
                    <div style={{ flex: 1, minWidth: 0 }}>
                      <div style={{ display: "flex", alignItems: "center", gap: 8, marginBottom: 7, flexWrap: "wrap" }}>
                        <Badge severity={c.severity} />
                        <span style={{ color: "var(--text-primary)", fontWeight: 700, fontSize: "0.82rem" }}>{c.pattern}</span>
                        <span style={{ color: "var(--text-muted)", fontSize: "0.68rem" }}>{c.log_count} events</span>
                      </div>
                      <div style={{ display: "flex", alignItems: "center", gap: 5, flexWrap: "wrap" }}>
                        {c.steps.map((step, si) => (
                          <span key={si} style={{ display: "inline-flex", alignItems: "center", gap: 5 }}>
                            <span style={{
                              padding: "2px 7px", borderRadius: "3px",
                              fontSize: "0.62rem", fontWeight: 700,
                              textTransform: "uppercase", letterSpacing: "0.5px",
                              color: "var(--accent)",
                              background: "color-mix(in srgb, var(--accent) 10%, transparent)",
                              border: "1px solid color-mix(in srgb, var(--accent) 30%, transparent)",
                            }}>{step}</span>
                            {si < c.steps.length - 1 && (
                              <span style={{ color: "var(--text-muted)", fontSize: "0.7rem" }}>→</span>
                            )}
                          </span>
                        ))}
                      </div>
                      {c.first_seen && (
                        <div style={{ marginTop: 5, color: "var(--text-muted)", fontSize: "0.65rem" }}>
                          {fmt(c.first_seen)} → {fmt(c.last_seen)}
                        </div>
                      )}
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </div>

        {/* 6 ── LOG ENTRIES ── */}
        <div className="section">
          <div className="section-header-row">
            <div className="section-title">Log Entries</div>
            {displayLogs.length > 0 && (
              <span className="badge-count">Latest {displayLogs.length}</span>
            )}
          </div>

          {displayLogs.length === 0 ? (
            <div className="empty-state">
              <span className="empty-icon">▤</span>
              <span className="empty-text">No log entries yet</span>
            </div>
          ) : (
            <div className="table-wrapper">
              <table className="logs-table">
                <thead>
                  <tr>
                    <th>#</th>
                    <th>Status</th>
                    <th>Attack Type</th>
                    <th>Severity</th>
                    <th>Confidence</th>
                    <th>DNN Prediction</th>
                    <th>DNN Confidence</th>
                    <th>Timestamp</th>
                  </tr>
                </thead>
                <tbody>
                  {displayLogs.map((log, idx) => {
                    const anom = isAnomaly(log);
                    const sv   = log.severity || (anom ? "HIGH" : "LOW");
                    const conf = log.confidence != null ? Number(log.confidence) : null;
                    const confColor = conf == null ? "var(--text-muted)"
                      : conf > 0.9 ? "var(--color-critical)"
                      : conf > 0.6 ? "var(--color-medium)"
                      : "var(--color-low)";
                    return (
                      <tr key={log._id || idx} className={idx === 0 ? "log-row-anim" : ""}>
                        <td style={{ color: "var(--text-muted)" }}>#{idx + 1}</td>
                        <td>
                          <span style={{
                            display: "inline-block", padding: "2px 7px", borderRadius: "3px",
                            fontSize: "0.6rem", fontWeight: 700, textTransform: "uppercase", letterSpacing: "0.5px",
                            color:      anom ? "var(--color-critical)" : "var(--color-low)",
                            background: anom ? "color-mix(in srgb, var(--color-critical) 10%, transparent)"
                                             : "color-mix(in srgb, var(--color-low) 8%, transparent)",
                            border: `1px solid ${anom ? "var(--color-critical)" : "var(--color-low)"}`,
                            opacity: 0.9,
                          }}>
                            {anom ? "Anomaly" : "Normal"}
                          </span>
                        </td>
                        <td style={{ color: "var(--text-secondary)" }}>{log.attack_type || "—"}</td>
                        <td><Badge severity={sv} /></td>
                        <td style={{ color: confColor, fontVariantNumeric: "tabular-nums" }}>
                          {conf != null ? conf.toFixed(2) : "—"}</td>
                        <td style={{ color: "var(--color-medium)", fontVariantNumeric: "tabular-nums" }}>
                          {log.dnn_prediction || "—"}</td>
                        <td style={{ color: "var(--color-medium)", fontVariantNumeric: "tabular-nums" }}>
                          {log.dnn_confidence != null ? (log.dnn_confidence * 100).toFixed(1) + "%" : "—"}</td>
                        <td style={{ color: "var(--text-muted)" }}>{fmt(log.timestamp)}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          )}
        </div>

        {/* 7 ── MODEL EVALUATION SUMMARY (at very bottom, after logs) ── */}
        <div className="section">
          <div className="section-title">Model Evaluation Summary</div>
          <div className="section-desc">
            Summary of model performance and practical implications
          </div>

          <div style={{
            padding: "14px 16px",
            background: "var(--bg-card)",
            border: "1px solid var(--border)",
            borderRadius: "4px",
            fontSize: "0.72rem",
            color: "var(--text-secondary)",
            lineHeight: 1.6,
          }}>
            <h4 style={{ color: "var(--text-primary)", marginTop: 0, marginBottom: 8 }}>Overall Performance</h4>
            <p>
              <strong>ML (Random Forest)</strong> achieves higher accuracy ({(OFFLINE_RF_METRICS.accuracy * 100).toFixed(2)}%)
              compared to <strong>DL (DNN)</strong> ({(OFFLINE_DNN_METRICS.accuracy * 100).toFixed(2)}%).
            </p>

            <h4 style={{ color: "var(--text-primary)", marginTop: 12, marginBottom: 8 }}>Attack Class Performance</h4>
            <p>
              ML excels at detecting known attack types with better precision, while DNN shows higher recall
              for some classes. This suggests ML is more reliable for known threats, while DNN may identify
              novel patterns missed by RF.
            </p>

            <h4 style={{ color: "var(--text-primary)", marginTop: 12, marginBottom: 8 }}>Do the Models Complement Each Other?</h4>
            <p>
              Yes. When both models are active, they provide multiple perspectives on incoming events.
              The RF model remains authoritative for alert generation, while DNN predictions serve as
              an informational layer for cross-verification.
            </p>

            <h4 style={{ color: "var(--text-primary)", marginTop: 12, marginBottom: 8 }}>Recommendation</h4>
            <p>
              The Random Forest model provides superior overall performance and should remain the primary
              classifier. The DNN model serves as a valuable supplementary signal, especially when both
              models agree on anomaly predictions.
            </p>

            <h4 style={{ color: "var(--text-primary)", marginTop: 12, marginBottom: 8 }}>Does Adding DL Provide Value?</h4>
            <p>
              <strong>Yes, but as a secondary signal.</strong> While DNN doesn't outperform RF on overall metrics,
              it provides additional perspective that can help identify patterns RF might miss.
              Use DNN predictions as an informational layer, not a replacement for RF.
            </p>
          </div>
        </div>

      </div>{/* /dashboard-content */}

      {/* ── FOOTER ── */}
      <footer style={{
        textAlign: "center",
        padding: "18px 40px",
        borderTop: "1px solid var(--border)",
        color: "var(--text-muted)",
        fontSize: "0.65rem",
        letterSpacing: "1px",
        textTransform: "uppercase",
      }}>
        AI SIEM &nbsp;·&nbsp; AI-Powered Security Information &amp; Event Management System
      </footer>

    </div>
  );
}