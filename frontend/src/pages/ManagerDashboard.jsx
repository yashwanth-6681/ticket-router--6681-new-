export default function ManagerDashboard({ stats, tickets, onRefresh }) {
  const total = stats?.total_tickets ?? 0;
  const queues = stats?.queues ?? [];
  const avgConfidence = stats?.average_confidence
    ? `${(stats.average_confidence * 100).toFixed(1)}%`
    : "—";

  return (
    <div>
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
        <div>
          <h2 style={{ margin: 0 }}>Manager Dashboard</h2>
          <p className="subtitle">
            Live FastText routing metrics and queue distribution across support tickets.
          </p>
        </div>
        <button className="btn btn-secondary" onClick={onRefresh}>
          Refresh
        </button>
      </div>

      <div className="stats-grid">
        <div className="card">
          <div className="stat-label">Total Tickets</div>
          <div className="stat-value">{total}</div>
        </div>
        <div className="card">
          <div className="stat-label">Pending Tickets</div>
          <div className="stat-value">{stats?.pending_tickets ?? 0}</div>
        </div>
        <div className="card">
          <div className="stat-label">Resolved Tickets</div>
          <div className="stat-value success">{stats?.resolved_tickets ?? 0}</div>
        </div>
        <div className="card">
          <div className="stat-label">Manual Review</div>
          <div className="stat-value warn">{stats?.manual_review_tickets ?? 0}</div>
        </div>
        <div className="card">
          <div className="stat-label">Avg AI Confidence</div>
          <div className="stat-value" style={{ fontSize: "1.6rem" }}>
            {avgConfidence}
          </div>
        </div>
      </div>

      <div className="card" style={{ marginBottom: 24 }}>
        <h3 className="section-title">Queue-wise Ticket Statistics</h3>
        {queues.length === 0 ? (
          <div className="empty">No tickets routed yet. Submit a ticket to see queue stats.</div>
        ) : (
          queues.map((item) => {
            const pct = total > 0 ? Math.round((item.count / total) * 100) : 0;
            return (
              <div className="bar-row" key={item.queue}>
                <div className="bar-label">{item.queue}</div>
                <div className="bar-track">
                  <div className="bar-fill" style={{ width: `${pct}%` }} />
                </div>
                <div className="bar-count">{item.count}</div>
              </div>
            );
          })
        )}
      </div>

      <div className="card">
        <h3 className="section-title">Recent Tickets</h3>
        {tickets.length === 0 ? (
          <div className="empty">No tickets submitted yet.</div>
        ) : (
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Ticket</th>
                  <th>Subject</th>
                  <th>Assigned Queue</th>
                  <th>Confidence</th>
                  <th>Status</th>
                </tr>
              </thead>
              <tbody>
                {tickets.slice(0, 5).map((t) => (
                  <tr key={t.ticket_number}>
                    <td>
                      <strong>{t.ticket_number}</strong>
                    </td>
                    <td>{t.subject}</td>
                    <td>
                      <span className={`badge ${t.needs_review ? "review" : "queue"}`}>
                        {t.assigned_queue}
                      </span>
                    </td>
                    <td>{(t.confidence * 100).toFixed(1)}%</td>
                    <td>{t.status}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
}
