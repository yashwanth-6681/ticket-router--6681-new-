import { useCallback, useEffect, useState } from "react";
import AllTickets from "./pages/AllTickets.jsx";
import CreateTicket from "./pages/CreateTicket.jsx";
import ManagerDashboard from "./pages/ManagerDashboard.jsx";
import { API_BASE_URL, fetchHealth, fetchStats, fetchTickets } from "./services/api.js";

export default function App() {
  const [page, setPage] = useState("dashboard");
  const [health, setHealth] = useState(null);
  const [stats, setStats] = useState(null);
  const [tickets, setTickets] = useState([]);
  const [error, setError] = useState("");

  const loadAll = useCallback(async () => {
    try {
      setError("");
      const [h, s, t] = await Promise.all([
        fetchHealth(),
        fetchStats(),
        fetchTickets(),
      ]);
      setHealth(h);
      setStats(s);
      setTickets(t.tickets || []);
    } catch (err) {
      setHealth(null);
      setError(
        `Unable to reach API at ${API_BASE_URL}. (${err.message || "Network error"})`
      );
    }
  }, []);

  useEffect(() => {
    loadAll();
  }, [loadAll]);

  const pageTitle =
    page === "dashboard"
      ? "Dashboard"
      : page === "create"
        ? "Create Ticket"
        : "All Tickets";

  return (
    <div className="layout">
      <aside className="sidebar">
        <div className="brand">
          TicketRouter
          <span>FDE + MLOps Routing Suite</span>
        </div>

        <div className="nav-label">Main Menu</div>
        <button
          className={`nav-btn ${page === "dashboard" ? "active" : ""}`}
          onClick={() => setPage("dashboard")}
        >
          Dashboard
        </button>
        <button
          className={`nav-btn ${page === "create" ? "active" : ""}`}
          onClick={() => setPage("create")}
        >
          Create Ticket
        </button>
        <button
          className={`nav-btn ${page === "tickets" ? "active" : ""}`}
          onClick={() => setPage("tickets")}
        >
          All Tickets
        </button>

        <div className="sidebar-footer">
          API: {API_BASE_URL}
          <br />
          Model: {health?.model_version || "checking..."}
        </div>
      </aside>

      <div className="main">
        <header className="topbar">
          <h1>{pageTitle}</h1>
          <span className={`status-pill ${health?.model_loaded ? "ok" : "down"}`}>
            {health?.model_loaded
              ? "API & Model Healthy"
              : health
                ? "API Up (Model Missing)"
                : "API Offline"}
          </span>
        </header>

        <main className="content">
          {error && <div className="alert error">{error}</div>}
          {page === "dashboard" && (
            <ManagerDashboard stats={stats} tickets={tickets} onRefresh={loadAll} />
          )}
          {page === "create" && <CreateTicket onCreated={loadAll} />}
          {page === "tickets" && <AllTickets tickets={tickets} onUpdated={loadAll} />}
        </main>
      </div>
    </div>
  );
}
