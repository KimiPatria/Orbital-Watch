import { Fragment, useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { api, fmt, type BriefingSummary } from "../api";
import { Markdown } from "../components/Markdown";

export function BriefingsView() {
  const [items, setItems] = useState<BriefingSummary[]>([]);
  const [open, setOpen] = useState<number | null>(null);
  const [content, setContent] = useState<string>("");

  useEffect(() => {
    api.briefings().then(setItems);
  }, []);

  const show = async (id: number) => {
    if (open === id) {
      setOpen(null);
      return;
    }
    const b = await api.briefing(id);
    setContent(b.content_md);
    setOpen(id);
  };

  return (
    <div className="card">
      <h2>Briefings</h2>
      {items.length === 0 ? (
        <div className="empty">
          None yet. Briefings are generated only for events crossing the alert
          threshold — rare by design. You can force one from any conjunction's
          detail page.
        </div>
      ) : (
        <table className="data">
          <thead>
            <tr>
              <th>Created</th><th>Event</th><th>TCA</th><th>Miss</th>
              <th>Pc</th><th>Mode</th><th></th>
            </tr>
          </thead>
          <tbody>
            {items.map((b) => (
              <Fragment key={b.id}>
                <tr>
                  <td>{fmt.date(b.created_at)}</td>
                  <td className="name">
                    {b.asset_name || "?"} vs {b.object_name || "?"}
                  </td>
                  <td>{fmt.date(b.tca)}</td>
                  <td>{fmt.km(b.miss_km)} km</td>
                  <td>{fmt.pc(b.pc)}</td>
                  <td>
                    <span className="badge">
                      <span className="dot" style={{
                        background: b.mode === "llm" ? "var(--series-1)" : "var(--text-muted)",
                      }} />
                      {b.mode === "llm" ? b.model : "template"}
                    </span>
                  </td>
                  <td>
                    <a onClick={() => show(b.id)} style={{ cursor: "pointer" }}>
                      {open === b.id ? "hide" : "read"}
                    </a>
                    {" · "}
                    <Link to={`/conjunctions/${b.conjunction_id}`}>event</Link>
                  </td>
                </tr>
                {open === b.id && (
                  <tr>
                    <td colSpan={7}>
                      <div className="expand-in">
                        <Markdown text={content} />
                      </div>
                    </td>
                  </tr>
                )}
              </Fragment>
            ))}
          </tbody>
        </table>
      )}
    </div>
  );
}
