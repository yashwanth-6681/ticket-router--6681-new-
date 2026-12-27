import { useState } from "react";
import { updateTicketStatus } from "../services/api.js";

export default function AllTickets({ tickets, onUpdated }) {
  const [statusFilter, setStatusFilter] = useState("");
  const [search, setSearch] = useState("");
  const [busyId, setBusyId] = useState("");

  const filtered = tickets.filter((ticket) => {
    const matchesStatus = !statusFilter || ticket.status === statusFilter;
    const term = search.trim().toLowerCase();
    const matchesSearch =
      !term ||
      ticket.ticket_number.toLowerCase().includes(term) ||
      ticket.subject.toLowerCase().includes(term) ||
      ticket.customer_name.toLowerCase().includes(term) ||
      ticket.assigned_queue.toLowerCase().includes(term);
    return matchesStatus && matchesSearch;
  });

  async function handleStatusChange(ticketNumber, newStatus) {
    setBusyId(ticketNumber);
    try {
      await updateTicketStatus(ticketNumber, newStatus);
      if (onUpdated) await onUpdated();
    } finally {
      setBusyId("");
    }
  }

  return (
    <div>
      <h2 style={{ margin: 0 }}>All Tickets</h2>
      <p className="subtitle">
        Inspect routed queues, AI confidence scores, top-3 predictions, and review flags.
      </p>

      <div className="card">
        <div className="filters">
          <input
            type="search"
            placeholder="Search ticket, subject, customer, queue..."
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            style={{ flex: "1 1 260px" }}
          />
          <select
            value={statusFilter}
            onChange={(e) => setStatusFilter(e.target.value)}
          >
            <option value="">All Statuses</option>
            <option value="Pending">Pending</option>
            <option value="In Progress">In Progress</option>
            <option value="Resolved">Resolved</option>
          </select>
        </div>

        {filtered.length === 0 ? (
          <div className="empty">No matching tickets found.</div>
        ) : (
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Ticket #</th>
                  <th>Customer</th>
                  <th>Subject</th>
                  <th>Priority</th>
                  <th>Predicted Queue</th>
                  <th>Confidence</th>
                  <th>Assigned Queue</th>
                  <th>Status</th>
                </tr>
              </thead>
              <tbody>
                {filtered.map((t) => (
                  <tr key={t.ticket_number}>
                    <td>
                      <strong>{t.ticket_number}</strong>
                    </td>
                    <td>
                      <div>{t.customer_name}</div>
                      <small style={{ color: "#64748b" }}>{t.customer_email}</small>
                    </td>
                    <td>{t.subject}</td>
                    <td>{t.priority}</td>
                    <td>{t.predicted_queue}</td>
                    <td>{(t.confidence * 100).toFixed(1)}%</td>
                    <td>
                      <span className={`badge ${t.needs_review ? "review" : "ok"}`}>
                        {t.assigned_queue}
                      </span>
                    </td>
                    <td>
                      <select
                        value={t.status}
                        disabled={busyId === t.ticket_number}
                        onChange={(e) => handleStatusChange(t.ticket_number, e.target.value)}
                      >
                        <option value="Pending">Pending</option>
                        <option value="In Progress">In Progress</option>
                        <option value="Resolved">Resolved</option>
                      </select>
                    </td>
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
