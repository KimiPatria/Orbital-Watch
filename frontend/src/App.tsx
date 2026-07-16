import { useState } from "react";
import { NavLink, Route, Routes } from "react-router-dom";
import { api } from "./api";
import { usePipelineStatus } from "./ws";
import { Dashboard } from "./views/Dashboard";
import { OrbitView } from "./views/OrbitView";
import { ConjunctionDetailView } from "./views/ConjunctionDetail";
import { ModelExplorer } from "./views/ModelExplorer";
import { BriefingsView } from "./views/Briefings";

export function App() {
  const status = usePipelineStatus();
  const [starting, setStarting] = useState(false);
  const running = status != null && status.stage !== "idle" && status.stage !== "hello";

  const runNow = async () => {
    setStarting(true);
    try {
      await api.runPipeline();
    } finally {
      setTimeout(() => setStarting(false), 2000);
    }
  };

  return (
    <div className="app">
      <header className="topbar">
        <div className="brand">ORBITAL<span>WATCH</span></div>
        <nav>
          <NavLink to="/" end>Dashboard</NavLink>
          <NavLink to="/orbits">3D Orbits</NavLink>
          <NavLink to="/model">Uncertainty Model</NavLink>
          <NavLink to="/briefings">Briefings</NavLink>
        </nav>
        <div className="spacer" />
        <div className="live-status" title={status?.message}>
          <span className={`live-dot ${running ? "running" : ""}`} />
          {status ? `${status.stage}: ${status.message}` : "connecting…"}
        </div>
        <button className="run-btn" onClick={runNow} disabled={starting || running}>
          {running ? "Running…" : "Run pipeline"}
        </button>
      </header>
      <main className="app-body">
        <Routes>
          <Route path="/" element={<Dashboard />} />
          <Route path="/orbits" element={<OrbitView />} />
          <Route path="/conjunctions/:id" element={<ConjunctionDetailView />} />
          <Route path="/model" element={<ModelExplorer />} />
          <Route path="/briefings" element={<BriefingsView />} />
        </Routes>
      </main>
    </div>
  );
}
