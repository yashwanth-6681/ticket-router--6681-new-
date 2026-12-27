import { useState } from "react";
import { createTicket } from "../services/api.js";

const INITIAL_FORM = {
  subject: "",
  description: "",
  customer_name: "",
  customer_email: "",
  priority: "Medium",
};

export default function CreateTicket({ onCreated }) {
  const [form, setForm] = useState(INITIAL_FORM);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState(null);

  function handleChange(event) {
    const { name, value } = event.target;
    setForm((prev) => ({ ...prev, [name]: value }));
  }

  async function handleSubmit(event) {
    event.preventDefault();
    setSubmitting(true);
    setError("");
    setResult(null);
    try {
      const created = await createTicket(form);
      setResult(created);
      setForm(INITIAL_FORM);
      if (onCreated) onCreated(created);
    } catch (err) {
      setError(err.message || "Failed to create ticket.");
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <div>
      <h2 style={{ margin: 0 }}>Create Support Ticket</h2>
      <p className="subtitle">
        Submit a ticket to run real-time FastText queue classification and confidence gating.
      </p>

      {error && <div className="alert error">{error}</div>}

      {result && (
        <div className="alert success">
          <strong>{result.ticket_number} created!</strong> Predicted queue:{" "}
          <strong>{result.predicted_queue}</strong> ({(result.confidence * 100).toFixed(1)}%
          confidence) → Assigned to <strong>{result.assigned_queue}</strong>
          {result.needs_review ? " (flagged for manual review)" : ""}. Model:{" "}
          <code>{result.model_version}</code>.
        </div>
      )}

      <div className="card">
        <form onSubmit={handleSubmit} className="form-grid">
          <div className="form-group">
            <label htmlFor="customer_name">Customer Name</label>
            <input
              id="customer_name"
              name="customer_name"
              value={form.customer_name}
              onChange={handleChange}
              placeholder="e.g. Demo Student"
              required
            />
          </div>

          <div className="form-group">
            <label htmlFor="customer_email">Customer Email</label>
            <input
              id="customer_email"
              name="customer_email"
              type="email"
              value={form.customer_email}
              onChange={handleChange}
              placeholder="e.g. student@example.com"
              required
            />
          </div>

          <div className="form-group">
            <label htmlFor="subject">Ticket Subject</label>
            <input
              id="subject"
              name="subject"
              value={form.subject}
              onChange={handleChange}
              placeholder="e.g. Unable to access account"
              required
            />
          </div>

          <div className="form-group">
            <label htmlFor="priority">Priority</label>
            <select
              id="priority"
              name="priority"
              value={form.priority}
              onChange={handleChange}
            >
              <option value="Low">Low</option>
              <option value="Medium">Medium</option>
              <option value="High">High</option>
              <option value="Urgent">Urgent</option>
            </select>
          </div>

          <div className="form-group full">
            <label htmlFor="description">Description</label>
            <textarea
              id="description"
              name="description"
              value={form.description}
              onChange={handleChange}
              placeholder="Describe the customer issue in detail..."
              required
            />
          </div>

          <div className="form-group full">
            <button type="submit" className="btn" disabled={submitting}>
              {submitting ? "Classifying & Saving..." : "Submit Ticket"}
            </button>
          </div>
        </form>
      </div>
    </div>
  );
}
