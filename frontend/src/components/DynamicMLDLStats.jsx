import { useEffect, useState } from "react";

/* ═════════════════════════════════════════════════════════════
   DYNAMIC ML/DL STATISTICS COMPONENT
   Live operational metrics for Random Forest and Deep Neural Network
   with static comparison metrics
══════════════════════════════════════════════════════════════ */

// Static offline evaluation metrics from training_meta.json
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

// Helper to format numbers
function fmt(num, decimals = 4) {
  if (num == null || isNaN(num)) return "N/A";
  return num.toFixed(decimals);
}



// RF Card Component
function RFCard({ stats }) {
  const rf = stats?.rf || {};

  return (
    <div className="model-card" style={{ borderLeftColor: "var(--color-critical)" }}>
      <div className="section-header-row" style={{ padding: "0 0 12px", marginBottom: "0" }}>
        <div className="section-title" style={{ marginBottom: "0", padding: "0" }}>
          <span style={{ color: "var(--color-critical)" }}>●</span> Random Forest (ML)
        </div>
        <span className="badge-count">{stats?.last_updated || "Live"}</span>
      </div>

      <div style={{ fontSize: "0.65rem", color: "var(--text-secondary)", marginBottom: "12px" }}>
        Random Forest + Isolation Forest • Primary Classifier
      </div>

      <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: "10px", marginBottom: "14px" }}>
        <MetricItem label="Prediction Count" value={fmt(rf.count, 0)} color="var(--text-primary)" />
        <MetricItem label="Normal Predictions" value={fmt(rf.normal, 0)} color="var(--color-low)" />
        <MetricItem label="Attack Predictions" value={fmt(rf.attack, 0)} color="var(--color-critical)" />
        <MetricItem label="Avg Confidence" value={fmt(rf.avg_confidence * 100, 1) + "%"} color="var(--accent)" />
        <MetricItem label="Avg Inference" value={fmt(rf.avg_inference_ms, 1) + "ms"} color="var(--text-secondary)" />
        <MetricItem label="Agreement w/ DNN" value={fmt(rf.agreement_with_dnn, 1) + "%"} color={rf.agreement_with_dnn >= 80 ? "var(--color-low)" : "var(--color-medium)"} />
      </div>

      <div style={{ fontSize: "0.6rem", color: "var(--text-muted)", fontStyle: "italic" }}>
        Offline: Acc {fmt(OFFLINE_RF_METRICS.accuracy * 100, 2)}% • Macro F1 {fmt(OFFLINE_RF_METRICS.f1 * 100, 2)}%
      </div>
    </div>
  );
}

// DNN Card Component
function DNNCard({ stats }) {
  const dnn = stats?.dnn || {};

  return (
    <div className="model-card" style={{ borderLeftColor: "var(--color-medium)" }}>
      <div className="section-header-row" style={{ padding: "0 0 12px", marginBottom: "0" }}>
        <div className="section-title" style={{ marginBottom: "0", padding: "0" }}>
          <span style={{ color: "var(--color-medium)" }}>●</span> Deep Neural Network (DL)
        </div>
        <span className="badge-count">{stats?.last_updated || "Live"}</span>
      </div>

      <div style={{ fontSize: "0.65rem", color: "var(--text-secondary)", marginBottom: "12px" }}>
        DNN (41→128→64→32→22) • Supplementary Signal
      </div>

      <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: "10px", marginBottom: "14px" }}>
        <MetricItem label="Prediction Count" value={fmt(dnn.count, 0)} color="var(--text-primary)" />
        <MetricItem label="Normal Predictions" value={fmt(dnn.normal, 0)} color="var(--color-low)" />
        <MetricItem label="Attack Predictions" value={fmt(dnn.attack, 0)} color="var(--color-critical)" />
        <MetricItem label="Avg Confidence" value={fmt(dnn.avg_confidence * 100, 1) + "%"} color="var(--accent)" />
        <MetricItem label="Avg Inference" value={fmt(dnn.avg_inference_ms, 1) + "ms"} color="var(--text-secondary)" />
        <MetricItem label="Agreement w/ RF" value={fmt(dnn.agreement_with_rf, 1) + "%"} color={dnn.agreement_with_rf >= 80 ? "var(--color-low)" : "var(--color-medium)"} />
      </div>

      <div style={{ fontSize: "0.6rem", color: "var(--text-muted)", fontStyle: "italic" }}>
        Offline: Acc {fmt(OFFLINE_DNN_METRICS.accuracy * 100, 2)}% • Macro F1 {fmt(OFFLINE_DNN_METRICS.f1 * 100, 2)}%
      </div>
    </div>
  );
}

// Metric Item Component
function MetricItem({ label, value, color }) {
  return (
    <div style={{
      background: "color-mix(in srgb, var(--accent) 5%, transparent)",
      padding: "8px 10px",
      borderRadius: "3px",
      border: "1px solid color-mix(in srgb, var(--accent) 15%, transparent)",
    }}>
      <div style={{ fontSize: "0.55rem", color: "var(--text-muted)", textTransform: "uppercase", letterSpacing: "1px", marginBottom: "4px" }}>
        {label}
      </div>
      <div style={{ fontSize: "1.2rem", fontWeight: 700, color }}>
        {value}
      </div>
    </div>
  );
}



// Main Dynamic ML/DL Statistics Section Component
export default function DynamicMLDLStats({ logs }) {
  const [stats, setStats] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  const API = import.meta.env.VITE_API_URL || "http://localhost:5000";

  const fetchStats = async () => {
    try {
      const response = await fetch(`${API}/stats`);
      if (!response.ok) throw new Error();
      const data = await response.json();
      setStats(data);
      setError(null);
    } catch {
      setError("Cannot fetch model statistics — retrying…");
    } finally {
      setLoading(false);
    }
  };

  // Initial fetch
  useEffect(() => {
    fetchStats();
  }, []);

  // Auto-refresh every 5 seconds
  useEffect(() => {
    const interval = setInterval(fetchStats, 5000);
    return () => clearInterval(interval);
  }, []);

  // Update timestamp display
  useEffect(() => {
    if (stats) {
      const now = new Date();
      setStats(s => ({
        ...s,
        last_updated: now.toLocaleTimeString("en-IN", { hour12: false }),
      }));
    }
  }, [stats]);

  // Check if we have DNN predictions in logs
  const hasDnnData = logs.some(log =>
    log.dnn_prediction != null && log.dnn_prediction !== ""
  );

  return (
    <div className="section">
      <div className="section-header-row">
        <div className="section-title">AI Model Intelligence & Comparison</div>
        <span className="badge-count">
          {loading ? "Loading…" : hasDnnData ? "Live predictions active" : "Waiting for predictions…"}
        </span>
      </div>

      <div className="section-desc">
        Live operational metrics vs. offline evaluation benchmarks
      </div>

      {/* Error message */}
      {error && (
        <div style={{
          margin: "0 0 16px",
          padding: "10px 14px",
          background: "color-mix(in srgb, var(--color-critical) 8%, transparent)",
          border: "1px solid var(--color-critical)",
          borderRadius: "4px",
          color: "var(--color-critical)",
          fontSize: "0.75rem",
        }}>
          ⚠ {error}
        </div>
      )}

      {/* Model Overview Cards */}
      <div className="two-col" style={{ marginBottom: "22px" }}>
        {stats ? (
          <>
            <RFCard stats={stats} />
            <DNNCard stats={stats} />
          </>
        ) : (
          <>
            <RFCard stats={{ rf: {}, last_updated: "Loading…" }} />
            <DNNCard stats={{ dnn: {}, last_updated: "Loading…" }} />
          </>
        )}
      </div>
    </div>
  );
}
