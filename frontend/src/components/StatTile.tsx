export function StatTile(props: { label: string; value: string; hint?: string }) {
  return (
    <div className="card stat-tile">
      <div className="label">{props.label}</div>
      <div className="value">{props.value}</div>
      {props.hint && <div className="hint">{props.hint}</div>}
    </div>
  );
}
