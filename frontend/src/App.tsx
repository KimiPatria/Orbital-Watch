import { lazy, Suspense, useState } from "react";
import { NavLink, Route, Routes, useLocation } from "react-router-dom";
import { api } from "./api";
import { usePipelineStatus } from "./ws";
import { Dashboard } from "./views/Dashboard";
import { ConjunctionDetailView } from "./views/ConjunctionDetail";
import { ModelExplorer } from "./views/ModelExplorer";
import { BriefingsView } from "./views/Briefings";
import { ReplayView } from "./views/Replay";
import { CampaignView } from "./views/Campaign";
import { BrandSplash } from "./components/BrandSplash";
import { Loader } from "./components/Loader";

/* Code-split the 3D view: three.js + drei stay out of the boot bundle, and
 * the orbit stage's loading cover masks the chunk fetch when first opened. */
const OrbitView = lazy(() =>
  import("./views/OrbitView").then((m) => ({ default: m.OrbitView })),
);

/* Also code-split: the flight-software view pulls three.js and a multi-megabyte
 * telemetry film, neither of which belongs in the boot bundle. */
const FlightSoftwareView = lazy(() =>
  import("./views/FlightSoftware").then((m) => ({ default: m.FlightSoftwareView })),
);

export function App() {
  const status = usePipelineStatus();
  const location = useLocation();
  const [starting, setStarting] = useState(false);
  // Boot choreography: opaque splash → routes mount while the splash fades
  // ("reveal") → splash unmounts ("done").
  const [boot, setBoot] = useState<"splash" | "reveal" | "done">("splash");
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
      <header className={`topbar${running ? " running" : ""}`}>
        <div className="brand">ORBITAL<span>WATCH</span></div>
        <nav>
          <NavLink to="/" end>Dashboard</NavLink>
          <NavLink to="/orbits">3D Orbits</NavLink>
          <NavLink to="/model">Uncertainty Model</NavLink>
          <NavLink to="/briefings">Briefings</NavLink>
          <NavLink to="/campaign" className="nav-campaign">Avoidance</NavLink>
          <NavLink to="/flight" className="nav-fsw">Flight Software</NavLink>
          <NavLink to="/replay" className="nav-replay">Replay</NavLink>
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
        {/* keyed by path so every route change replays the entrance choreography;
            held back until the boot splash starts its exit fade so the
            choreography plays as the splash lifts */}
        {boot !== "splash" && (
          <div key={location.pathname} className="route-in">
            <Suspense fallback={<Loader label="loading module" />}>
              <Routes>
                <Route path="/" element={<Dashboard />} />
                <Route path="/orbits" element={<OrbitView />} />
                <Route path="/conjunctions/:id" element={<ConjunctionDetailView />} />
                <Route path="/model" element={<ModelExplorer />} />
                <Route path="/briefings" element={<BriefingsView />} />
                <Route path="/campaign" element={<CampaignView />} />
                <Route path="/flight" element={<FlightSoftwareView />} />
                <Route path="/replay" element={<ReplayView />} />
              </Routes>
            </Suspense>
          </div>
        )}
      </main>
      {boot !== "done" && (
        <BrandSplash full onReveal={() => setBoot("reveal")} onDone={() => setBoot("done")} />
      )}
    </div>
  );
}
