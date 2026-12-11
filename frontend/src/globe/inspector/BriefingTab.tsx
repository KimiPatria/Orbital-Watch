import { Button } from "@blueprintjs/core";
import { useEffect, useState } from "react";
import { api, STATIC, type ConjunctionDetail } from "../../api";
import { Markdown } from "../../components/Markdown";
import { getState, setState, useGlobe } from "../store";
import { Block, Note, f } from "../ui";

type Briefing = NonNullable<ConjunctionDetail["briefing"]>;
const message = (e: unknown) => (e instanceof Error ? e.message : String(e));

function BriefingText({ id }: { id: number }) {
  const [md, setMd] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    let alive = true;
    api.briefing(id)
      .then((b) => alive && setMd(b.content_md))
      .catch((e) => alive && setError(message(e)));
    return () => { alive = false; };
  }, [id]);
  if (error) return <Note warn>Briefing unavailable: {error}</Note>;
  return md === null ? <Note>Loading the briefing…</Note> : <div style={{ marginTop: 10 }}><Markdown text={md} /></div>;
}

function Generate({ eventId }: { eventId: number }) {
  const llm = useGlobe((s) => s.status?.llm);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const run = async () => {
    setBusy(true);
    setError(null);
    try {
      const b: Briefing & { detail?: string } = await api.forceBriefing(eventId);
      if (!b.id) throw new Error(b.detail ?? "the server returned no briefing");
      const { detail } = getState();
      if (detail?.id === eventId) {
        setState({ detail: { ...detail, briefing: { id: b.id, mode: b.mode, model: b.model, created_at: b.created_at } } });
      }
      const [briefings, status] = await Promise.all([api.briefings(), api.status()]);
      setState({ briefings, status });
    } catch (e) {
      setError(message(e));
    } finally {
      setBusy(false);
    }
  };

  const usesLlm = llm?.enabled && llm.calls_today < llm.daily_cap;
  return (
    <>
      <Note>No briefing yet. Only events over the alert threshold get one automatically.</Note>
      <div className="oc-row">
        <Button size="small" icon="document" text="Generate briefing" loading={busy} onClick={run} />
        {llm && (
          <span>
            {usesLlm ? "Uses one LLM call" : llm.enabled ? "LLM cap reached, uses the template" : "LLM off, uses the template"}
            {llm.enabled && ` (${llm.calls_today} of ${llm.daily_cap} today)`}
          </span>
        )}
      </div>
      {error && <Note warn>Briefing failed: {error}</Note>}
    </>
  );
}

export function BriefingTab() {
  const detail = useGlobe((s) => s.detail);
  const error = useGlobe((s) => s.encounterError);
  if (!detail) {
    return (
      <Block title="Briefing">
        <Note warn={!!error}>{error ? `Event unavailable: ${error}` : "Loading the event record…"}</Note>
      </Block>
    );
  }
  const b = detail.briefing;
  return (
    <Block title="Briefing" right={b && <small>{b.mode === "llm" ? b.model : "template, no LLM"}</small>}>
      {b ? (
        <>
          <Note>Written {f.utc(b.created_at)}. Numbers in the text are from then; the event record may have been recomputed since.</Note>
          <BriefingText key={b.id} id={b.id} />
        </>
      ) : STATIC
        ? <Note>No briefing for this event. Only events over the alert threshold get one automatically.</Note>
        : <Generate key={detail.id} eventId={detail.id} />}
    </Block>
  );
}
