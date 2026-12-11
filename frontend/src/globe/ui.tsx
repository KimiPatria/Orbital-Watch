/** The console's UI kit: thin, dense wrappers over Blueprint so every panel
 * looks the same. Panels should need nothing but these, Blueprint components,
 * and the charts in src/components. Styling lives in console.css. */
import { Section, SectionCard, Tag, Tooltip, type Intent } from "@blueprintjs/core";
import type { IconName } from "@blueprintjs/icons";
import type { ReactNode } from "react";
import { riskBand } from "../api";
import { GLOSSARY, type TermKey } from "./glossary";
import type { RiskLevel } from "./store";

/* ---------------------------------------------------------------- format -- */

export const f = {
  /** "2026-07-28 01:06:23Z"; pass a Date, ms or ISO string. */
  utc(t: number | string | null | undefined, secs = false): string {
    if (t == null) return "—";
    return new Date(t).toISOString().replace("T", " ").slice(0, secs ? 19 : 16) + "Z";
  },
  /** "07-28 01:06" for table cells. */
  short(t: number | string): string {
    return new Date(t).toISOString().slice(5, 16).replace("T", " ");
  },
  pc(v: number | null | undefined): string {
    if (v == null) return "—";
    return v < 1e-30 ? "<1e-30" : v.toExponential(1);
  },
  /** Distance with a unit that keeps 3 significant figures readable. */
  dist(km: number | null | undefined): string {
    if (km == null) return "—";
    if (km < 1) return `${Math.round(km * 1000)} m`;
    return km < 100 ? `${km.toFixed(2)} km` : `${Math.round(km).toLocaleString("en-US")} km`;
  },
  num(v: number | null | undefined, d = 0): string {
    return v == null ? "—" : v.toLocaleString("en-US", { minimumFractionDigits: d, maximumFractionDigits: d });
  },
  /** "T−2h 14m" / "T+35s" relative to `now`. */
  rel(t: number, now: number): string {
    const s = Math.round(Math.abs(t - now) / 1000);
    const sign = t >= now ? "T−" : "T+";
    if (s < 60) return `${sign}${s}s`;
    if (s < 3600) return `${sign}${Math.floor(s / 60)}m`;
    if (s < 86400) return `${sign}${Math.floor(s / 3600)}h ${Math.floor((s % 3600) / 60)}m`;
    return `${sign}${(s / 86400).toFixed(1)}d`;
  },
};

/* ------------------------------------------------------------------ risk -- */

export const RISK_INTENT: Record<RiskLevel, Intent> = { ALERT: "danger", WATCH: "warning", LOW: "none" };
/** Scene and canvas colours for the same three levels. */
export const RISK_COLOR: Record<RiskLevel, string> = { ALERT: "#e76a6e", WATCH: "#ec9a3c", LOW: "#8f99a8" };
export const RISK_ICON: Record<RiskLevel, string> = { ALERT: "▲", WATCH: "◆", LOW: "●" };

/** Entity colours: the asset is blue and the secondary magenta everywhere. */
export const ASSET_COLOR = "#4c90f0";
export const OBJECT_COLOR = "#d55181";
/** Planned (counterfactual) quantities: magenta AND dashed, never solid. */
export const PLAN_COLOR = "#d55181";

export function RiskTag(props: { pc: number | null; missKm: number }) {
  const label = riskBand(props.pc, props.missKm).label as RiskLevel;
  return <Tag minimal intent={RISK_INTENT[label]}>{RISK_ICON[label]} {label}</Tag>;
}

/* ---------------------------------------------------------------- layout -- */

/** A collapsible block in a side panel. `flush` drops the padding (tables). */
export function Block(props: {
  title: string;
  icon?: IconName;
  right?: ReactNode;
  flush?: boolean;
  /** Dashed edge: planned or constructed content, nothing measured. */
  planned?: boolean;
  closed?: boolean;
  children: ReactNode;
}) {
  return (
    <Section compact collapsible title={props.title} icon={props.icon}
      className={`oc-block${props.planned ? " planned" : ""}`}
      collapseProps={{ defaultIsOpen: !props.closed }}
      rightElement={props.right ? <span onClick={(e) => e.stopPropagation()}>{props.right}</span> : undefined}>
      <SectionCard padded={!props.flush}>{props.children}</SectionCard>
    </Section>
  );
}

/** Label/value rows. A row is [label, value, hint?]; falsy rows are skipped. */
export type Row = [ReactNode, ReactNode, string?] | null | false | undefined;
export function KV(props: { rows: Row[] }) {
  return (
    <dl className="oc-kv">
      {props.rows.map((r, i) => r && (
        <div key={i}>
          <dt>{r[2] ? <Tooltip content={<span className="oc-tip">{r[2]}</span>} placement="left"><span className="hinted">{r[0]}</span></Tooltip> : r[0]}</dt>
          <dd>{r[1]}</dd>
        </div>
      ))}
    </dl>
  );
}

/** A jargon word with its plain-language definition on hover or focus. */
export function Term(props: { k: TermKey; children: ReactNode }) {
  return (
    <Tooltip content={<span className="oc-tip">{GLOSSARY[props.k]}</span>} placement="top" hoverOpenDelay={150}>
      <span className="oc-term" tabIndex={0}>{props.children}</span>
    </Tooltip>
  );
}

/** Headline figures, two to four across. `term` explains the label. */
export function Figures(props: {
  items: { label: string; term?: TermKey; value: ReactNode; hint?: ReactNode; tone?: "danger" | "warning" | "success" }[];
}) {
  return (
    <div className="oc-figures">
      {props.items.map((x) => (
        <div key={x.label} className={x.tone ? `tone-${x.tone}` : undefined}>
          <span>{x.term ? <Term k={x.term}>{x.label}</Term> : x.label}</span><b>{x.value}</b>{x.hint && <small>{x.hint}</small>}
        </div>
      ))}
    </div>
  );
}

/** Secondary text: what a number means, or how far to trust it. */
export function Note(props: { children: ReactNode; warn?: boolean }) {
  return <p className={`oc-note${props.warn ? " warn" : ""}`}>{props.children}</p>;
}
