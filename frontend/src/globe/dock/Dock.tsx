import { Button, ButtonGroup, SegmentedControl, Tab, Tabs, Tag } from "@blueprintjs/core";
import { clock, useClock, useClockRate } from "../clock";
import { goTo, homeTime, isArchive, play, select, setLayout, setState, useGlobe, type DockTab, type EventRow } from "../store";
import { f } from "../ui";
import { ApproachDock } from "./ApproachDock";
import { LeadupDock } from "./LeadupDock";
import { PlanDock } from "./PlanDock";
import { Timeline } from "./Timeline";
import { WeatherDock } from "./WeatherDock";

const FAR = [1, 60, 600, 3600], NEAR = [1, 5, 15, 30];

/** Transport for the scene clock, and the time-based charts. */
export function Dock(props: { events: EventRow[] }) {
  const dock = useGlobe((s) => s.dock);
  const open = useGlobe((s) => s.dockOpen);
  const enc = useGlobe((s) => !!s.encounter);
  const replay = useGlobe((s) => s.selection?.kind === "replay");
  const plan = useGlobe((s) => s.campaign?.campaign?.status === "certified");
  const archive = useGlobe(isArchive);
  const view = useGlobe((s) => s.view);
  const selected = useGlobe((s) => (s.selection?.kind === "event" ? s.selection.id : null));
  const now = useClock(1000);
  const rate = useClockRate();
  const rates = view === "globe" ? FAR : NEAR;

  /** Next or previous listed event from the selected one, else from the clock. */
  const step = (dir: 1 | -1) => {
    const list = props.events;
    const at = list.findIndex((e) => e.id === selected);
    const next = at >= 0 ? list[at + dir]
      : dir > 0 ? list.find((e) => e.tca > clock.t) : [...list].reverse().find((e) => e.tca < clock.t);
    if (next) select({ kind: "event", id: next.id }, { keepView: true });
  };

  return (
    <div className="oc-dock">
      <div className="oc-transport">
        <ButtonGroup>
          <Button size="small" icon="step-backward" aria-label="previous conjunction" onClick={() => step(-1)} />
          <Button size="small" icon={rate ? "pause" : "play"} aria-label={rate ? "pause" : "play"}
            onClick={() => play(rate ? 0 : rates[1])} />
          <Button size="small" icon="step-forward" aria-label="next conjunction" onClick={() => step(1)} />
        </ButtonGroup>
        <SegmentedControl size="small" value={String(rate)} onValueChange={(v) => play(Number(v))}
          options={rates.map((r) => ({ value: String(r), label: `${r}×` }))} />
        <span className="now">{f.utc(now, true)}</span>
        <Button size="small" variant="minimal" icon="reset"
          aria-label={archive ? "back to the start of the archive" : "back to now"} title={archive ? "Back to the start of the archive" : "Back to now"}
          onClick={() => { if (replay) select(null); goTo(homeTime()); }} />
        {(archive || replay) && <Tag minimal intent="warning">{replay ? "Replay" : "Archive"}</Tag>}
        <span className="grow" />
        <Tabs id="dock" selectedTabId={open ? dock : undefined}
          onChange={(id) => { setState({ dock: id as DockTab }); if (!open) setLayout({ dockOpen: true }); }}>
          <Tab id="timeline" title="Timeline" />
          <Tab id="approach" title="Approach" disabled={!enc} />
          {replay && <Tab id="leadup" title="Lead-up" />}
          {plan && <Tab id="plan" title="Drag plan" />}
          <Tab id="weather" title="Space weather" />
        </Tabs>
        <Button size="small" variant="minimal" icon={open ? "chevron-down" : "chevron-up"}
          aria-label={open ? "hide the charts" : "show the charts"} title={`${open ? "Hide" : "Show"} the charts ( \\ )`}
          onClick={() => setLayout({ dockOpen: !open })} />
      </div>
      {open && <div className="oc-dock-body">
        {dock === "timeline" && <Timeline events={props.events} />}
        {dock === "approach" && <ApproachDock />}
        {dock === "leadup" && <LeadupDock />}
        {dock === "plan" && <PlanDock />}
        {dock === "weather" && <WeatherDock />}
      </div>}
    </div>
  );
}
