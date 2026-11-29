import { useEffect, useState } from "react";
import {
  BarChart, Bar, Cell,
  XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer,
} from "recharts";

/* ═════════════════════════════════════════════════════════════
   MODEL COMPARISON SECTION
   Additive component showing ML vs DL model comparison
══════════════════════════════════════════════════════════════ */

// Actual metrics from training_meta.json and rf_vs_dnn_comparison_metrics.json
const ML_METRICS = {
  name: "Random Forest (ML)",
  modelType: "Random Forest + Isolation Forest",
  status: "Active",
  metrics: {
    accuracy: 0.9627,
    macroPrecision: 0.8893,
    macroRecall: 0.6666,
    macroF1: 0.6988,
    weightedF1: 0.9475,
    binaryTpr: 0.93,
    binaryFpr: 0.0071,
  },
  notes: "Trained with scikit-learn 1.8.0 on KDD Cup 1999 dataset",
};

const DL_METRICS = {
  name: "Deep Neural Network (DL)",
  modelType: "DNN (41→128→64→32→22)",
  status: "Active",
  metrics: {
    accuracy: 0.9226,
    macroPrecision: 0.6078,
    macroRecall: 0.7822,
    macroF1: 0.6213,
    weightedF1: 0.9292,
  },
  notes: "Trained with PyTorch on KDD Cup 1999 dataset",
};

// Helper to format numbers
function fmt(num, decimals = 4) {
  if (num == null || isNaN(num)) return "N/A";
  return num.toFixed(decimals);
}

// Helper to find winner between two values
function getWinner(val1, val2, higherIsBetter = true) {
  if (val1 == null || val2 == null) return null;
  if (higherIsBetter) return val1 >= val2 ? 1 : 2;
  return val1 <= val2 ? 1 : 2;
}

// Model Comparison Card Component
function ModelCard({ model, isML = false }) {
  const m = model.metrics;

  return (
    <div className="model-card" style={{ borderLeftColor: isML ? "var(--color-critical)" : "var(--color-medium)" }}>
      <div className="section-header-row" style={{ padding: "0 0 12px", marginBottom: "0" }}>
        <div className="section-title" style={{ marginBottom: "0", padding: "0" }}>
          {model.name}
        </div>
        <span className="badge-count">{model.status}</span>
      </div>

      <div style={{ fontSize: "0.65rem", color: "var(--text-secondary)", marginBottom: "12px" }}>
        {model.modelType}
      </div>

      <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: "10px", marginBottom: "14px" }}>
        <MetricItem label="Accuracy" value={fmt(m.accuracy)} color="var(--text-primary)" />
        <MetricItem label="Macro F1" value={fmt(m.macroF1)} color={isML ? "var(--color-critical)" : "var(--color-medium)"} />
        <MetricItem label="Weighted F1" value={fmt(m.weightedF1)} color="var(--text-secondary)" />
        <MetricItem label="Macro Precision" value={fmt(m.macroPrecision)} color="var(--text-secondary)" />
        <MetricItem label="Macro Recall" value={fmt(m.macroRecall)} color="var(--text-secondary)" />
        {isML && (
          <>
            <MetricItem label="Binary TPR" value={fmt(m.binaryTpr)} color="var(--color-low)" />
            <MetricItem label="Binary FPR" value={fmt(m.binaryFpr)} color="var(--color-critical)" />
          </>
        )}
      </div>

      <div style={{ fontSize: "0.6rem", color: "var(--text-muted)", fontStyle: "italic" }}>
        {model.notes}
      </div>
    </div>
  );
}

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

// Detailed Comparison Table Component
function ComparisonTable() {
  const ml = ML_METRICS.metrics;
  const dl = DL_METRICS.metrics;

  const rows = [
    { label: "Accuracy", ml: ml.accuracy, dl: dl.accuracy, higherIsBetter: true },
    { label: "Macro Precision", ml: ml.macroPrecision, dl: dl.macroPrecision, higherIsBetter: true },
    { label: "Macro Recall", ml: ml.macroRecall, dl: dl.macroRecall, higherIsBetter: true },
    { label: "Macro F1-score", ml: ml.macroF1, dl: dl.macroF1, higherIsBetter: true },
    { label: "Weighted F1-score", ml: ml.weightedF1, dl: dl.weightedF1, higherIsBetter: true },
    { label: "Binary TPR", ml: ml.binaryTpr, dl: null, higherIsBetter: true },
    { label: "Binary FPR", ml: ml.binaryFpr, dl: null, higherIsBetter: false },
  ];

  return (
    <div className="table-wrapper" style={{ marginTop: "12px" }}>
      <table className="logs-table">
        <thead>
          <tr>
            <th>Metric</th>
            <th>ML (RF)</th>
            <th>DL (DNN)</th>
            <th>Winner</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((row, i) => {
            const winner = getWinner(row.ml, row.dl, row.higherIsBetter);
            return (
              <tr key={i}>
                <td>{row.label}</td>
                <td>{fmt(row.ml)}</td>
                <td>{row.dl != null ? fmt(row.dl) : "N/A"}</td>
                <td>
                  {winner === 1 && (
                    <span style={{ color: "var(--color-critical)", fontWeight: 700 }}>ML</span>
                  )}
                  {winner === 2 && (
                    <span style={{ color: "var(--color-medium)", fontWeight: 700 }}>DL</span>
                  )}
                  {winner === null && <span style={{ color: "var(--text-muted)" }}>—</span>}
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

// Model Comparison Bar Chart Component
function ComparisonBarChart() {
  // For horizontal bar chart: 4 main metrics
  const chartData = [
    { metric: "Accuracy", ml: ML_METRICS.metrics.accuracy, dl: DL_METRICS.metrics.accuracy },
    { metric: "Macro F1", ml: ML_METRICS.metrics.macroF1, dl: DL_METRICS.metrics.macroF1 },
    { metric: "Macro Precision", ml: ML_METRICS.metrics.macroPrecision, dl: DL_METRICS.metrics.macroPrecision },
    { metric: "Weighted F1", ml: ML_METRICS.metrics.weightedF1, dl: DL_METRICS.metrics.weightedF1 },
  ];

  const maxVal = Math.max(...chartData.flatMap(d => [d.ml, d.dl].filter(v => v != null)));

  return (
    <div style={{ width: "100%", height: 220 }}>
      <ResponsiveContainer width="100%" height="100%">
        <BarChart
          data={chartData}
          layout="vertical"
          margin={{ top: 4, right: 60, bottom: 4, left: 90 }}
          barSize={18}
        >
          <CartesianGrid strokeDasharray="3 3" stroke="var(--border)" horizontal={false} />
          <XAxis
            type="number"
            domain={[0, 1]}
            tick={{ fill: "var(--text-muted)", fontSize: 11 }}
            axisLine={false} tickLine={false}
          />
          <YAxis
            type="category"
            dataKey="metric"
            width={86}
            tick={{ fill: "var(--text-secondary)", fontSize: 11 }}
            axisLine={false} tickLine={false}
          />
          <Tooltip content={<ComparisonChartTip />} cursor={{ fill: "var(--bg-hover)" }} />
          <Bar dataKey="ml" name="ML (RF)" radius={[0, 3, 3, 0]} fill="var(--color-critical)" />
          <Bar dataKey="dl" name="DL (DNN)" radius={[0, 3, 3, 0]} fill="var(--color-medium)" />
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}

function ComparisonChartTip({ active, payload, label }) {
  if (!active || !payload?.length) return null;

  const mlData = payload.find(p => p.dataKey === "ml");
  const dlData = payload.find(p => p.dataKey === "dl");

  return (
    <div style={{
      background: "var(--bg-elevated)", border: "1px solid var(--border)",
      borderRadius: "4px", padding: "9px 13px",
      fontSize: "0.75rem", color: "var(--text-secondary)",
      boxShadow: "var(--shadow-lg)",
    }}>
      <div style={{ color: "var(--text-muted)", marginBottom: 5, fontWeight: 700 }}>{label}</div>
      {mlData && (
        <div style={{ marginBottom: 3 }}>
          <span style={{ color: "var(--color-critical)", fontWeight: 700 }}>ML: </span>
          {fmt(mlData.value)}
        </div>
      )}
      {dlData && (
        <div style={{ marginBottom: 3 }}>
          <span style={{ color: "var(--color-medium)", fontWeight: 700 }}>DL: </span>
          {fmt(dlData.value)}
        </div>
      )}
    </div>
  );
}

// Live Prediction Comparison Component
function LivePredictionComparison({ logs }) {
  // Get the most recent logs with both RF and DNN predictions
  const recentLogs = logs.slice(0, 20).filter(log =>
    log.dnn_prediction != null && log.dnn_confidence != null
  );

  if (recentLogs.length === 0) {
    return (
      <div className="empty-state" style={{ padding: "24px 16px" }}>
        <span className="empty-icon">📡</span>
        <span className="empty-text">Waiting for predictions with DNN data…</span>
      </div>
    );
  }

  // Calculate agreement
  let agreements = 0;
  recentLogs.forEach(log => {
    const rfAttack = log.attack_type?.toLowerCase();
    const dnnAttack = log.dnn_prediction?.toLowerCase();
    if (rfAttack === dnnAttack) agreements++;
  });
  const agreementRate = (agreements / recentLogs.length * 100).toFixed(1);

  return (
    <div className="table-wrapper" style={{ marginTop: "12px" }}>
      <table className="logs-table">
        <thead>
          <tr>
            <th>Event #</th>
            <th>Attack Type</th>
            <th>ML Prediction</th>
            <th>DL Prediction</th>
            <th>ML Confidence</th>
            <th>DL Confidence</th>
            <th>Agreement</th>
          </tr>
        </thead>
        <tbody>
          {recentLogs.map((log, i) => {
            const rfAttack = log.attack_type || "—";
            const dnnAttack = log.dnn_prediction || "—";
            const rfConf = log.confidence != null ? (log.confidence * 100).toFixed(1) : "—";
            const dnnConf = log.dnn_confidence != null ? (log.dnn_confidence * 100).toFixed(1) : "—";
            const match = rfAttack === dnnAttack;

            return (
              <tr key={i} style={{ opacity: match ? 1 : 0.8 }}>
                <td style={{ color: "var(--text-muted)" }}>#{i + 1}</td>
                <td>{rfAttack}</td>
                <td style={{ color: "var(--color-critical)" }}>{rfAttack}</td>
                <td style={{ color: "var(--color-medium)" }}>{dnnAttack}</td>
                <td>{rfConf}%</td>
                <td>{dnnConf}%</td>
                <td>
                  <span style={{
                    padding: "2px 7px", borderRadius: "3px",
                    fontSize: "0.6rem", fontWeight: 700, textTransform: "uppercase",
                    background: match ? "color-mix(in srgb, var(--color-low) 10%, transparent)"
                                     : "color-mix(in srgb, var(--color-medium) 10%, transparent)",
                    border: `1px solid ${match ? "var(--color-low)" : "var(--color-medium)"}`,
                    color: match ? "var(--color-low)" : "var(--color-medium)",
                  }}>
                    {match ? "Match" : "Diff"}
                  </span>
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
      <div style={{
        marginTop: "8px", padding: "8px 10px",
        background: "color-mix(in srgb, var(--accent) 8%, transparent)",
        borderRadius: "4px",
        fontSize: "0.65rem", color: "var(--text-secondary)"
      }}>
        Agreement over last {recentLogs.length} events: <strong>{agreementRate}%</strong>
      </div>
    </div>
  );
}

// Main Model Comparison Section Component
export default function ModelComparisonSection({ logs }) {
  const [hasData, setHasData] = useState(false);

  useEffect(() => {
    // Check if we have DNN predictions in recent logs
    const hasDnnData = logs.some(log =>
      log.dnn_prediction != null && log.dnn_prediction !== ""
    );
    setHasData(hasDnnData);
  }, [logs]);

  return (
    <div className="section">
      <div className="section-header-row">
        <div className="section-title">AI Model Intelligence & Comparison</div>
        <span className="badge-count">
          {hasData ? "Live predictions active" : "Waiting for predictions…"}
        </span>
      </div>

      <div className="section-desc">
        Offline evaluation metrics vs. live prediction comparison
      </div>

      {/* Model Overview Cards */}
      <div className="two-col" style={{ marginBottom: "22px" }}>
        <ModelCard model={ML_METRICS} isML={true} />
        <ModelCard model={DL_METRICS} isML={false} />
      </div>

      {/* Detailed Comparison Table */}
      <div className="section">
        <div className="section-title">Detailed Comparison</div>
        <div className="section-desc">
          Comparison of offline evaluation metrics. ML = Random Forest, DL = Deep Neural Network
        </div>
        <ComparisonTable />
      </div>

      {/* Comparison Chart */}
      <div className="section" style={{ marginTop: "16px" }}>
        <div className="section-title">Performance Bar Chart</div>
        <div className="section-desc">
          Horizontal bars show metric values for both models
        </div>
        <ComparisonBarChart />
      </div>

      {/* Live Prediction Comparison */}
      <div className="section" style={{ marginTop: "16px" }}>
        <div className="section-header-row">
          <div className="section-title">Live Prediction Comparison</div>
          <span className="badge-count">
            Latest {Math.min(20, logs.length)} events
          </span>
        </div>
        <div className="section-desc">
          Compare ML (RF) vs DL (DNN) predictions for the same incoming events
        </div>
        <LivePredictionComparison logs={logs} />
      </div>

      {/* Final Model Analysis */}
      <div className="section" style={{ marginTop: "16px" }}>
        <div className="section-title">Model Evaluation & Key Findings</div>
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
            <strong>ML (Random Forest)</strong> achieves higher accuracy (96.27%) and better macro F1 (69.88%)
            compared to <strong>DL (DNN)</strong> (92.26% accuracy, 62.13% macro F1).
          </p>

          <h4 style={{ color: "var(--text-primary)", marginTop: 12, marginBottom: 8 }}>Attack Class Performance</h4>
          <p>
            ML excels at detecting known attack types with better precision, while DL shows higher recall
            for some classes. This suggests ML is more reliable for known threats, while DL may identify
            novel patterns missed by RF.
          </p>

          <h4 style={{ color: "var(--text-primary)", marginTop: 12, marginBottom: 8 }}>Do the Models Complement Each Other?</h4>
          <p>
            Yes. The models show approximately {hasData ? "—" : "N/A"} agreement rate on live data.
            Where they disagree, further investigation is recommended before taking action.
          </p>

          <h4 style={{ color: "var(--text-primary)", marginTop: 12, marginBottom: 8 }}>Recommendation</h4>
          <p>
            The Random Forest model provides superior overall performance and should remain the primary
            classifier. The DNN model serves as a valuable supplementary signal, especially when both
            models agree on anomaly predictions.
          </p>

          <h4 style={{ color: "var(--text-primary)", marginTop: 12, marginBottom: 8 }}>Does Adding DL Provide Value?</h4>
          <p>
            <strong>Yes, but as a secondary signal.</strong> While DL doesn't outperform RF on overall metrics,
            it provides additional perspective that can help identify patterns RF might miss.
            Use DNN predictions as an informational layer, not a replacement for RF.
          </p>
        </div>
      </div>
    </div>
  );
}
