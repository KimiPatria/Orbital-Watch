/** Orbital loading spinner: a glowing planet with two counter-rotating
 * satellites. Pure CSS animation (see .orbit-loader in theme.css). */
export function Loader(props: { label?: string }) {
  return (
    <div className="orbit-loader" role="status" aria-label={props.label ?? "loading"}>
      <div className="system">
        <div className="ring r1" />
        <div className="ring r2" />
        <div className="planet" />
      </div>
      <div className="msg">{props.label ?? "loading"}</div>
    </div>
  );
}
