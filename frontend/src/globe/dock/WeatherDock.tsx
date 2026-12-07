/** Space weather behind the drag planner's air density. */
import { useMemo } from "react";
import type { SpaceWeatherPoint } from "../../api";
import { LineChart, type Series, type XAnnotation } from "../../components/LineChart";
import { useClock } from "../clock";
import { DAY_MS } from "../orbit";
import { useGlobe } from "../store";
import { f, KV, Note } from "../ui";

/** CelesTrak's tags for where a day's values come from. */
const SOURCE: Record<string, string> = { OBS: "observed", INT: "interpolated", PRD: "daily forecast", PRM: "monthly forecast" };
/** The daily forecast runs 45 days past the last observation. */
const SPAN_MS = 45 * DAY_MS;

const values = (p: { f107: number | null; ap: number | null }) => `F10.7 ${f.num(p.f107)} sfu, Ap ${f.num(p.ap)}`;

export function WeatherDock() {
  const weather = useGlobe((s) => s.weather);
  const now = useClock(3_600_000);

  const days = useMemo(() => {
    const mid = Date.parse(weather?.coverage.last_observed ?? "");
    return (weather?.points ?? []).filter((p) =>
      p.data_type !== "PRM" && Math.abs(Date.parse(p.day) - mid) <= SPAN_MS);
  }, [weather]);

  if (!weather) return <div className="oc-cells"><div className="cell"><Note>Loading space weather.</Note></div></div>;

  const { coverage: c } = weather;
  const here = weather.points.find((p) => p.day === new Date(now).toISOString().slice(0, 10));
  return (
    <div className="oc-cells">
      {days.length > 1 ? (
        <>
          <Daily title="F10.7" field="f107" days={days} now={now} />
          <Daily title="Ap" field="ap" days={days} now={now} />
        </>
      ) : <div className="cell"><Note>No daily values loaded around the last observation ({c.last_observed ?? "none"}).</Note></div>}
      <div className="cell narrow">
        <KV rows={[
          ["Scene date", here ? values(here) : "not loaded", here && SOURCE[here.data_type]],
          c.today && ["Today", values(c.today), `${SOURCE[c.today.data_type] ?? c.today.data_type}, nearest available day`],
          ["Last observed", c.last_observed ?? "—"],
          ["Daily forecast", `${days.filter((p) => !p.observed).length} days`,
            "The planner charges more shift error for forecast days than for observed ones."],
          ["Cached", `${f.num(c.days)} days, to ${c.last ?? "—"}`, "From CelesTrak. Far dates are monthly forecasts."],
          ["Fetched", f.utc(c.fetched_at)],
          ["Drives", "air density in drag plans", "Higher F10.7 and Ap mean denser air, so the same attitude moves the asset further."],
        ]} />
      </div>
    </div>
  );
}

function Daily(props: { title: string; field: "f107" | "ap"; days: SpaceWeatherPoint[]; now: number }) {
  const { field, days, now } = props;
  const series = useMemo(() => {
    const points = (observed: boolean) => days.flatMap((p) => {
      const y = p[field];
      return p.observed === observed && y != null ? [{ x: Date.parse(p.day), y }] : [];
    });
    const both: Series[] = [
      { name: "observed", color: "var(--series-1)", points: points(true) },
      { name: "forecast", color: "var(--series-2)", points: points(false) },
    ];
    return both.filter((s) => s.points.length);
  }, [days, field]);
  const marker: XAnnotation[] = now >= Date.parse(days[0].day) && now <= Date.parse(days[days.length - 1].day)
    ? [{ x: now, label: "scene clock" }] : [];
  return (
    <div className="cell">
      <h3>{props.title}</h3>
      <div className="legend">
        {series.map((s) => (
          <div className="item" key={s.name}><span className="swatch" style={{ background: s.color }} />{s.name}</div>
        ))}
      </div>
      <LineChart compact height={140} showLegend={false} series={series} annotations={marker}
        xLabel="date" xFmt={(v) => new Date(v).toISOString().slice(5, 10)} yFmt={(v) => v.toFixed(0)} />
    </div>
  );
}
