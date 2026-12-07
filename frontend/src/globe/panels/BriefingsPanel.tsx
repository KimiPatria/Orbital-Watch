import { Button, Spinner } from "@blueprintjs/core";
import { useEffect, useState } from "react";
import { api, type BriefingSummary } from "../../api";
import { Markdown } from "../../components/Markdown";
import { select, useGlobe } from "../store";
import { f, Note } from "../ui";

/** .oc-ev is laid out for the virtual event list; here the rows just stack. */
const ROW = { position: "static", width: "100%", height: "auto" } as const;

export function BriefingsPanel() {
  const briefings = useGlobe((s) => s.briefings);
  const [open, setOpen] = useState<number | null>(null);
  return (
    <>
      <header><h2>Briefings <small>{briefings.length}</small></h2></header>
      <div className="oc-scroll">
        {briefings.length === 0 && (
          <div style={{ padding: "4px 12px" }}>
            <Note>None yet. They are written only for events past the alert gate, or on request from an event.</Note>
          </div>
        )}
        {briefings.map((b) => (
          <Row key={b.id} b={b} open={open === b.id} toggle={() => setOpen(open === b.id ? null : b.id)} />
        ))}
      </div>
    </>
  );
}

function Row({ b, open, toggle }: { b: BriefingSummary; open: boolean; toggle: () => void }) {
  const selected = useGlobe((s) => s.selection?.kind === "event" && s.selection.id === b.conjunction_id);
  return (
    <>
      <div style={{ display: "flex", alignItems: "center" }}>
        <button type="button" className={`oc-ev${selected ? " sel" : ""}`} style={{ ...ROW, flex: 1, minWidth: 0 }}
          onClick={() => select({ kind: "event", id: b.conjunction_id })}>
          <b>{b.asset_name ?? "?"} vs {b.object_name ?? "?"}</b>
          <span className="r">Pc {f.pc(b.pc)}</span>
          <span>TCA {f.utc(b.tca)}</span>
          <span className="r">{f.dist(b.miss_km)}</span>
          <span style={{ gridColumn: "1 / -1" }}>
            Written {f.utc(b.created_at)}, {b.mode === "llm" ? b.model : "template"}
          </span>
        </button>
        <Button size="small" variant="minimal" icon={open ? "chevron-up" : "chevron-down"}
          aria-label={open ? "Hide briefing" : "Read briefing"} aria-expanded={open} onClick={toggle} />
      </div>
      {open && <Memo id={b.id} />}
    </>
  );
}

function Memo({ id }: { id: number }) {
  const [text, setText] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    let live = true;
    api.briefing(id).then((b) => live && setText(b.content_md)).catch((e) => live && setError(String(e)));
    return () => { live = false; };
  }, [id]);
  return (
    <div style={{ padding: "0 12px 10px" }}>
      {error ? <Note warn>Briefing unavailable: {error}</Note> : text === null ? <Spinner size={16} /> : (
        <>
          <Note>Numbers are as screened when this was written. The row above shows the latest record.</Note>
          <Markdown text={text} />
        </>
      )}
    </div>
  );
}
