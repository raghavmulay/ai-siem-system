import { useState, useMemo } from "react";

/* ═════════════════════════════════════════════════════════════
   UNIFIED ML/DL + LOGS TABLE
   Combines ML vs DL comparison and Live Log Records into one table
══════════════════════════════════════════════════════════════ */

const SEV = {
  CRITICAL: { color: "var(--color-critical)", bg: "rgba(255,56,56,0.08)" },
  HIGH:     { color: "var(--color-high)",     bg: "rgba(255,107,53,0.08)" },
  MEDIUM:   { color: "var(--color-medium)",   bg: "rgba(255,170,0,0.08)" },
  LOW:      { color: "var(--color-low)",      bg: "rgba(0,255,136,0.07)" },
};

const sev = (k) => SEV[k] || SEV.LOW;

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

function fmtMs(ms) {
  if (ms == null || ms < 0) return "—";
  return ms.toFixed(1) + " ms";
}

function fmtConf(conf) {
  if (conf == null) return "—";
  return (conf * 100).toFixed(1) + "%";
}

/* Grouped column headers for unified table */
function TableHeaders() {
  return (
    <thead>
      {/* Group header row */}
      <tr style={{ background: "var(--bg-elevated)" }}>
        <th colSpan={6} style={{ textAlign: "center", fontSize: "0.6rem", fontWeight: 700, textTransform: "uppercase", letterSpacing: "1px", color: "var(--text-muted)", borderBottom: "2px solid var(--border)" }}>
          Event Information
        </th>
        <th colSpan={4} style={{ textAlign: "center", fontSize: "0.6rem", fontWeight: 700, textTransform: "uppercase", letterSpacing: "1px", color: "var(--text-muted)", borderBottom: "2px solid var(--border)" }}>
          Random Forest (ML)
        </th>
        <th colSpan={3} style={{ textAlign: "center", fontSize: "0.6rem", fontWeight: 700, textTransform: "uppercase", letterSpacing: "1px", color: "var(--text-muted)", borderBottom: "2px solid var(--border)" }}>
          Deep Neural Network (DL)
        </th>
        <th colSpan={2} style={{ textAlign: "center", fontSize: "0.6rem", fontWeight: 700, textTransform: "uppercase", letterSpacing: "1px", color: "var(--text-muted)", borderBottom: "2px solid var(--border)" }}>
          Model Comparison
        </th>
      </tr>
      {/* Individual column headers */}
      <tr>
        {/* Event Information */}
        <th style={{ fontSize: "0.55rem", fontWeight: 600, color: "var(--text-muted)", textTransform: "uppercase", letterSpacing: "1px", whiteSpace: "nowrap" }}>Timestamp</th>
        <th style={{ fontSize: "0.55rem", fontWeight: 600, color: "var(--text-muted)", textTransform: "uppercase", letterSpacing: "1px", whiteSpace: "nowrap" }}>Status</th>
        <th style={{ fontSize: "0.55rem", fontWeight: 600, color: "var(--text-muted)", textTransform: "uppercase", letterSpacing: "1px", whiteSpace: "nowrap" }}>Attack Type</th>
        <th style={{ fontSize: "0.55rem", fontWeight: 600, color: "var(--text-muted)", textTransform: "uppercase", letterSpacing: "1px", whiteSpace: "nowrap" }}>Severity</th>
        <th style={{ fontSize: "0.55rem", fontWeight: 600, color: "var(--text-muted)", textTransform: "uppercase", letterSpacing: "1px", whiteSpace: "nowrap" }}>Confidence</th>
        <th style={{ fontSize: "0.55rem", fontWeight: 600, color: "var(--text-muted)", textTransform: "uppercase", letterSpacing: "1px", whiteSpace: "nowrap" }}>Anomaly</th>
        
        {/* RF */}
        <th style={{ fontSize: "0.55rem", fontWeight: 600, color: "var(--text-muted)", textTransform: "uppercase", letterSpacing: "1px", whiteSpace: "nowrap" }}>Prediction</th>
        <th style={{ fontSize: "0.55rem", fontWeight: 600, color: "var(--text-muted)", textTransform: "uppercase", letterSpacing: "1px", whiteSpace: "nowrap" }}>Confidence</th>
        <th style={{ fontSize: "0.55rem", fontWeight: 600, color: "var(--text-muted)", textTransform: "uppercase", letterSpacing: "1px", whiteSpace: "nowrap" }}>Severity</th>
        <th style={{ fontSize: "0.55rem", fontWeight: 600, color: "var(--text-muted)", textTransform: "uppercase", letterSpacing: "1px", whiteSpace: "nowrap" }}>Latency</th>
        
        {/* DNN */}
        <th style={{ fontSize: "0.55rem", fontWeight: 600, color: "var(--text-muted)", textTransform: "uppercase", letterSpacing: "1px", whiteSpace: "nowrap" }}>Prediction</th>
        <th style={{ fontSize: "0.55rem", fontWeight: 600, color: "var(--text-muted)", textTransform: "uppercase", letterSpacing: "1px", whiteSpace: "nowrap" }}>Confidence</th>
        <th style={{ fontSize: "0.55rem", fontWeight: 600, color: "var(--text-muted)", textTransform: "uppercase", letterSpacing: "1px", whiteSpace: "nowrap" }}>Latency</th>
        
        {/* Comparison */}
        <th style={{ fontSize: "0.55rem", fontWeight: 600, color: "var(--text-muted)", textTransform: "uppercase", letterSpacing: "1px", whiteSpace: "nowrap" }}>Agreement</th>
        <th style={{ fontSize: "0.55rem", fontWeight: 600, color: "var(--text-muted)", textTransform: "uppercase", letterSpacing: "1px", whiteSpace: "nowrap" }}>Status</th>
      </tr>
    </thead>
  );
}

/* Main unified table component */
export default function UnifiedTable({ logs }) {
  const [sortBy, setSortBy] = useState("timestamp");
  const [sortOrder, setSortOrder] = useState("desc");
  const [page, setPage] = useState(0);
  const itemsPerPage = 20;

  // Calculate agreement for each log
  const processedLogs = useMemo(() => {
    return logs.map((log) => {
      const rfAttack = log.attack_type?.toLowerCase();
      const dnnAttack = log.dnn_prediction?.toLowerCase();
      const agreement = rfAttack && dnnAttack ? rfAttack === dnnAttack : null;
      
      return {
        ...log,
        _agreement: agreement,
        _agreementStatus: agreement === null ? "N/A" : agreement ? "Match" : "Diff",
      };
    });
  }, [logs]);

  // Sort logs
  const sortedLogs = useMemo(() => {
    const sorted = [...processedLogs].sort((a, b) => {
      let valA, valB;
      
      switch (sortBy) {
        case "timestamp":
          valA = a.timestamp || "";
          valB = b.timestamp || "";
          break;
        case "attack_type":
          valA = a.attack_type?.toLowerCase() || "";
          valB = b.attack_type?.toLowerCase() || "";
          break;
        case "rf_prediction":
          valA = a.attack_type?.toLowerCase() || "";
          valB = b.attack_type?.toLowerCase() || "";
          break;
        case "dnn_prediction":
          valA = a.dnn_prediction?.toLowerCase() || "";
          valB = b.dnn_prediction?.toLowerCase() || "";
          break;
        case "agreement":
          valA = a._agreement === null ? 0 : a._agreement ? 1 : -1;
          valB = b._agreement === null ? 0 : b._agreement ? 1 : -1;
          break;
        default:
          valA = a[sortBy];
          valB = b[sortBy];
      }
      
      if (valA < valB) return sortOrder === "asc" ? -1 : 1;
      if (valA > valB) return sortOrder === "asc" ? 1 : -1;
      return 0;
    });
    
    return sorted;
  }, [processedLogs, sortBy, sortOrder]);

  // Pagination
  const paginatedLogs = useMemo(() => {
    const start = page * itemsPerPage;
    return sortedLogs.slice(start, start + itemsPerPage);
  }, [sortedLogs, page]);

  const totalPages = Math.ceil(sortedLogs.length / itemsPerPage);

  // Sort handler
  const handleSort = (column) => {
    if (sortBy === column) {
      setSortOrder(sortOrder === "asc" ? "desc" : "asc");
    } else {
      setSortBy(column);
      setSortOrder("desc");
    }
  };

  // Agreement badge
  const AgreementBadge = ({ agreementStatus }) => {
    const styles = {
      "Match": { bg: "color-mix(in srgb, var(--color-low) 10%, transparent)", border: "var(--color-low)", color: "var(--color-low)" },
      "Diff": { bg: "color-mix(in srgb, var(--color-medium) 10%, transparent)", border: "var(--color-medium)", color: "var(--color-medium)" },
      "N/A":  { bg: "color-mix(in srgb, var(--text-muted) 10%, transparent)", border: "var(--text-muted)", color: "var(--text-muted)" },
    };
    
    const style = styles[agreementStatus] || styles["N/A"];
    
    return (
      <span style={{
        padding: "2px 7px", borderRadius: "3px",
        fontSize: "0.6rem", fontWeight: 700, textTransform: "uppercase",
        background: style.bg,
        border: `1px solid ${style.border}`,
        color: style.color,
      }}>
        {agreementStatus}
      </span>
    );
  };

  return (
    <div className="section">
      <div className="section-header-row">
        <div className="section-title">Unified ML/DL Log Analysis</div>
        <span className="badge-count">
          {paginatedLogs.length} of {sortedLogs.length} events shown
        </span>
      </div>

      {processedLogs.length === 0 ? (
        <div className="empty-state">
          <span className="empty-icon">▤</span>
          <span className="empty-text">No log entries yet</span>
        </div>
      ) : (
        <div className="table-wrapper">
          <table className="logs-table" style={{ tableLayout: "fixed" }}>
            <TableHeaders />
            <tbody>
              {paginatedLogs.map((log, idx) => {
                const rfAttack = log.attack_type || "—";
                const dnnAttack = log.dnn_prediction || "—";
                const rfConf = log.confidence != null ? (log.confidence * 100).toFixed(1) : "—";
                const dnnConf = log.dnn_confidence != null ? (log.dnn_confidence * 100).toFixed(1) : "—";
                const rfLatency = log.timing?.rf_inference_ms;
                const dnnLatency = log.timing?.dnn_inference_ms;
                const agreementStatus = log._agreementStatus;
                
                // Determine agreement status color
                let agreementColor = "var(--text-muted)";
                if (agreementStatus === "Match") agreementColor = "var(--color-low)";
                else if (agreementStatus === "Diff") agreementColor = "var(--color-medium)";
                
                return (
                  <tr key={log._id || idx}>
                    {/* Event Information */}
                    <td style={{ color: "var(--text-muted)", whiteSpace: "nowrap" }}>{fmt(log.timestamp)}</td>
                    <td>
                      <Badge severity={log.severity || (log.anomaly ? "HIGH" : "LOW")} />
                    </td>
                    <td style={{ color: "var(--text-secondary)", fontWeight: 500 }}>{rfAttack}</td>
                    <td><Badge severity={log.severity || "LOW"} /></td>
                    <td style={{ color: "var(--text-secondary)" }}>{rfConf}</td>
                    <td style={{ color: "var(--text-muted)" }}>{log.anomaly ? "✗" : "✓"}</td>
                    
                    {/* RF */}
                    <td style={{ color: "var(--color-critical)", fontWeight: 600 }}>{rfAttack}</td>
                    <td style={{ color: "var(--text-secondary)", fontVariantNumeric: "tabular-nums" }}>{rfConf}</td>
                    <td><Badge severity={log.severity || "LOW"} /></td>
                    <td style={{ color: "var(--text-muted)", fontVariantNumeric: "tabular-nums", whiteSpace: "nowrap" }}>{fmtMs(rfLatency)}</td>
                    
                    {/* DNN */}
                    <td style={{ color: "var(--color-medium)", fontWeight: 600 }}>{dnnAttack}</td>
                    <td style={{ color: "var(--text-secondary)", fontVariantNumeric: "tabular-nums" }}>{dnnConf}</td>
                    <td style={{ color: "var(--text-muted)", fontVariantNumeric: "tabular-nums", whiteSpace: "nowrap" }}>{fmtMs(dnnLatency)}</td>
                    
                    {/* Comparison */}
                    <td style={{ color: agreementColor, fontWeight: 600 }}>{agreementStatus}</td>
                    <td>
                      {agreementStatus === "Match" && "✓"}
                      {agreementStatus === "Diff" && "✕"}
                      {agreementStatus === "N/A" && "—"}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
          
          {/* Pagination */}
          {totalPages > 1 && (
            <div style={{
              display: "flex", justifyContent: "center", alignItems: "center", gap: 10,
              padding: "12px", borderTop: "1px solid var(--border)", marginTop: "8px"
            }}>
              <button
                onClick={() => setPage(p => Math.max(0, p - 1))}
                disabled={page === 0}
                style={{ padding: "4px 10px", fontSize: "0.68rem" }}
              >
                ← Prev
              </button>
              <span style={{ fontSize: "0.7rem", color: "var(--text-muted)" }}>
                Page {page + 1} of {totalPages}
              </span>
              <button
                onClick={() => setPage(p => Math.min(totalPages - 1, p + 1))}
                disabled={page >= totalPages - 1}
                style={{ padding: "4px 10px", fontSize: "0.68rem" }}
              >
                Next →
              </button>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
