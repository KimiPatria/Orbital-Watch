import { BlueprintProvider, Button, Classes } from "@blueprintjs/core";
import { lazy, Suspense, useState } from "react";
import { Navigate, NavLink, Route, Routes, useLocation, useParams } from "react-router-dom";
import { api } from "./api";
import { BrandSplash } from "./components/BrandSplash";
import { Loader } from "./components/Loader";
import { usePipelineStatus } from "./ws";

/* three.js and the globe are the landing page, but stay out of the boot bundle
 * so the splash paints at once and masks their download. The chunk is fetched
 * at boot whatever the route, so moving to the globe later finds it ready. */
const globeChunk = import("./globe/GlobePage");
const GlobePage = lazy(() => globeChunk.then((m) => ({ default: m.GlobePage })));
const Search = lazy(() => import("./globe/Search").then((m) => ({ default: m.Search })));
const ModelExplorer = lazy(() => import("./views/ModelExplorer").then((m) => ({ default: m.ModelExplorer })));
const FlightSoftwareView = lazy(() =>
  import("./views/FlightSoftware").then((m) => ({ default: m.FlightSoftwareView })));

export function App() {
  const status = usePipelineStatus();
  const { pathname } = useLocation();
  const [starting, setStarting] = useState(false);
  const [splash, setSplash] = useState(true);
  const running = status != null && status.stage !== "idle" && status.stage !== "hello";
  const onGlobe = pathname === "/";

  const runNow = async () => {
    setStarting(true);
    try {
      await api.runPipeline();
    } finally {
      setTimeout(() => setStarting(false), 2000);
    }
  };

  return (
    <BlueprintProvider>
      <div className={`app ${Classes.DARK}`}>
        <header className="topbar">
          <div className="brand">ORBITAL<span>WATCH</span></div>
          <nav>
            <NavLink to="/" end>Globe</NavLink>
            <NavLink to="/model">Model report</NavLink>
            <NavLink to="/flight">Flight software</NavLink>
          </nav>
          <div className="spacer" />
          {onGlobe && <Suspense fallback={null}><Search /></Suspense>}
          <div className="live-status" title={status?.message}>
            <span className={`live-dot ${running ? "running" : ""}`} />
            {status ? [status.stage, status.message].filter(Boolean).join(": ") : "connecting to the API"}
          </div>
          <Button size="small" icon="refresh" loading={running || starting} onClick={runNow} text="Run pipeline" />
        </header>
        <main className={onGlobe ? "app-globe" : "app-body"}>
          {/* no loader animation on the globe: the boot splash is its only intro */}
          <Suspense fallback={onGlobe ? null : <Loader label="loading" />}>
            <Routes>
              <Route path="/" element={<GlobePage />} />
              <Route path="/model" element={<ModelExplorer />} />
              <Route path="/flight" element={<FlightSoftwareView />} />
              {/* pages that moved onto the globe */}
              <Route path="/conjunctions/:id" element={<ToEvent />} />
              <Route path="/orbits" element={<Navigate to="/" replace />} />
              <Route path="/briefings" element={<Navigate to="/?panel=briefings" replace />} />
              <Route path="/campaign" element={<Navigate to="/?panel=plans" replace />} />
              <Route path="/replay" element={<Navigate to="/?replay=iridium33-cosmos2251" replace />} />
              <Route path="*" element={<Navigate to="/" replace />} />
            </Routes>
          </Suspense>
        </main>
        {splash && <BrandSplash full onDone={() => setSplash(false)} />}
      </div>
    </BlueprintProvider>
  );
}

function ToEvent() {
  return <Navigate to={`/?event=${useParams().id}`} replace />;
}
