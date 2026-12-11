/** The way in for a first-time visitor, drawn over the globe: a one-line
 * banner until dismissed, and the guided tours (globe/tour.ts). Neither blocks
 * the console: everything behind them stays usable. */
import { Button, Spinner } from "@blueprintjs/core";
import { useEffect, useMemo, useState } from "react";
import { STATIC } from "../api";
import { useReplay } from "./inspector/useReplay";
import { getState, play, select, setState, setUq, setView, useGlobe, type Selection } from "./store";
import { endTour, startTour, stepTour, tourHome, TOURS } from "./tour";

const INTRO_KEY = "ocw.intro.v1";

export function StageGuide() {
  const tour = useGlobe((s) => s.tour);
  return (
    <>
      {tour ? <TourCard key={tour.id} id={tour.id} step={tour.step} /> : <Banner />}
      <p className="oc-small-note">The full console is built for a desktop screen.</p>
    </>
  );
}

/** Tours whose scenario is loaded: the public site withholds some scenarios. */
function useAvailableTours(): string[] {
  const scenarios = useGlobe((s) => s.scenarios);
  return useMemo(() => Object.values(TOURS)
    .filter((t) => scenarios.some((s) => s.id === t.scenario)).map((t) => t.id), [scenarios]);
}

function Banner() {
  const [shown, setShown] = useState(() => {
    try { return !localStorage.getItem(INTRO_KEY); } catch { return true; }
  });
  const size = useGlobe((s) => s.status?.catalog_size);
  const engaged = useGlobe((s) => s.selection !== null);
  const tours = useAvailableTours();
  if (!shown || !size || engaged) return null;
  const dismiss = () => {
    setShown(false);
    try { localStorage.setItem(INTRO_KEY, "1"); } catch { /* not remembered */ }
  };
  const first = tours.includes("iridium") ? "iridium" : tours[0];
  return (
    <div className="oc-guide-banner" role="note">
      <span>
        Screening {size.toLocaleString("en-US")} tracked objects around Earth for close
        approaches{STATIC ? ", updated every 6 hours" : ""}. Click any marker, or
      </span>
      {first && (
        <Button size="small" intent="primary" text={first === "iridium" ? "replay the 2009 collision" : "take the tour"}
          onClick={() => { dismiss(); startTour(first); }} />
      )}
      <Button size="small" variant="minimal" icon="cross" aria-label="dismiss" onClick={dismiss} />
    </div>
  );
}

const selKey = (s: Selection | null) =>
  !s ? "" : s.kind === "replay" ? `replay:${s.id}:${s.asOf ?? ""}` : JSON.stringify(s);

function TourCard({ id, step }: { id: string; step: number }) {
  const tour = TOURS[id];
  const { detail, error } = useReplay(tour.scenario);
  const uq = useGlobe((s) => (s.encounter?.source === "replay" ? s.encounter.uq : null));
  const framed = useGlobe((s) => s.encounter?.source === "replay" && !!s.encounter.uq);
  const status = useGlobe((s) => s.status);
  const tours = useAvailableTours();
  const steps = useMemo(
    () => (detail?.points.length ? tour.steps({ detail, uq, status }) : []),
    [tour, detail, uq, status]);
  const i = Math.min(step, Math.max(steps.length - 1, 0));
  const st = steps[i];
  const ready = steps.length > 0;

  // open the step: select what it shows (only if that is not already open)
  useEffect(() => {
    if (!st) return;
    if (st.home) {
      if (getState().selection) select(null);
      tourHome();
    } else if (st.select && selKey(st.select) !== selKey(getState().selection)) {
      select(st.select, { keepView: true });
    }
  }, [id, i, ready]); // eslint-disable-line react-hooks/exhaustive-deps

  // frame it once its encounter has loaded
  useEffect(() => {
    if (!st || st.home || !framed) return;
    if (st.model) setUq({ model: st.model });
    if (st.view) setView(st.view);
    if (st.dock) setState({ dock: st.dock, dockOpen: true });
    if (st.rate != null) play(st.rate);
  }, [id, i, framed]); // eslint-disable-line react-hooks/exhaustive-deps

  // arrow keys step; Esc leaves the tour with what it showed still open
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.target as Element).closest?.("input, textarea, select")) return;
      if (e.key === "ArrowRight") stepTour(1, steps.length);
      else if (e.key === "ArrowLeft") stepTour(-1, steps.length);
      else if (e.key === "Escape") endTour();
      else return;
      e.preventDefault();
      e.stopImmediatePropagation();
    };
    window.addEventListener("keydown", onKey, true);
    return () => window.removeEventListener("keydown", onKey, true);
  }, [steps.length]);

  return (
    <section className="oc-tour" aria-label={`Tour: ${tour.title}`} aria-live="polite">
      <header>
        <span className="kicker">{tour.title}{ready && ` · ${i + 1} of ${steps.length}`}</span>
        <Button size="small" variant="minimal" icon="cross" aria-label="leave the tour" onClick={endTour} />
      </header>
      {!st ? (
        error ? <p>This tour could not load its data: {error}</p>
          : detail && detail.points.length === 0
            ? <p>This scenario has not been run on this database yet. Open it from the Scenarios panel and run the replay, then start the tour again.</p>
            : <Spinner size={16} />
      ) : (
        <>
          <h2>{st.title}</h2>
          <p>{st.text}</p>
          <footer>
            <span className="dots" aria-hidden>
              {steps.map((_, k) => <i key={k} className={k === i ? "on" : undefined} />)}
            </span>
            <span className="grow" />
            {i > 0 && <Button size="small" icon="arrow-left" text="Back" onClick={() => stepTour(-1, steps.length)} />}
            {st.actions
              ? st.actions.filter((a) => !a.tour || tours.includes(a.tour)).map((a) => (
                <Button key={a.label} size="small" intent={a.primary ? "primary" : "none"} text={a.label}
                  onClick={() => (a.tour ? startTour(a.tour) : endTour())} />
              ))
              : <Button size="small" intent="primary" rightIcon="arrow-right" text="Next"
                  onClick={() => stepTour(1, steps.length)} />}
          </footer>
        </>
      )}
    </section>
  );
}
