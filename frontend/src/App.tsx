import { BlueprintProvider, Button, Classes, Tag, Tooltip } from "@blueprintjs/core";
import { lazy, Suspense, useEffect, useState } from "react";
import { Navigate, NavLink, Route, Routes, useLocation, useNavigate, useParams } from "react-router-dom";
import { api, STATIC } from "./api";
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
          <Stories />
          <div className="spacer" />
          {onGlobe && <Suspense fallback={null}><Search /></Suspense>}
          {STATIC ? <SnapshotChip /> : (
            <>
              <div className="live-status" title={status?.message}>
                <span className={`live-dot ${running ? "running" : ""}`} />
                {status ? [status.stage, status.message].filter(Boolean).join(": ") : "connecting to the API"}
              </div>
              <Button size="small" icon="refresh" loading={running || starting} onClick={runNow} text="Run pipeline" />
            </>
          )}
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

/** Story buttons: a guided way in for visitors who do not know where to look.
 * Each appears only when its scenario is available (the public site withholds
 * the 2009 replay until its data source is settled). */
const STORIES = [
  { tour: "iridium", scenario: "iridium33-cosmos2251", label: "Replay the 2009 collision", icon: "history" },
  { tour: "models", scenario: "flock4g15-starlink6194", label: "Compare the error models", icon: "comparison" },
] as const;

function Stories() {
  const navigate = useNavigate();
  const [ids, setIds] = useState<string[]>([]);
  useEffect(() => {
    api.replayScenarios().then((s) => setIds(s.map((x) => x.id))).catch(() => {});
  }, []);
  const shown = STORIES.filter((s) => ids.includes(s.scenario));
  if (!shown.length) return null;
  return (
    <div className="stories">
      {shown.map((s) => (
        <Button key={s.tour} size="small" variant="outlined" icon={s.icon} text={s.label}
          onClick={() => navigate(`/?tour=${s.tour}`)} />
      ))}
    </div>
  );
}

/** Public site: when the snapshot's data was collected, instead of live status. */
function SnapshotChip() {
  const [asOf, setAsOf] = useState<string | null>(null);
  useEffect(() => { api.status().then((s) => setAsOf(s.last_ingest)).catch(() => {}); }, []);
  if (!asOf) return null;
  return (
    <Tooltip placement="bottom-end" content={<span style={{ maxWidth: 280, display: "block" }}>
      A published snapshot, refreshed every 6 hours by the screening pipeline. Planning, briefings and custom
      scenarios need the local backend (see the README).
    </span>}>
      <Tag minimal icon="time" className="snapshot-chip">Data as of {asOf.slice(0, 16).replace("T", " ")} UTC</Tag>
    </Tooltip>
  );
}

function ToEvent() {
  return <Navigate to={`/?event=${useParams().id}`} replace />;
}
