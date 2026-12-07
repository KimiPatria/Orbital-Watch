import { useFrame, useThree } from "@react-three/fiber";
import { useRef, type RefObject } from "react";
import * as THREE from "three";
import { R_EARTH } from "../../components/orbitScene";
import { kinOf } from "./tracker";

export interface LabelItem { key: string; text: string; cls?: string }

/** Is `p` behind the Earth as seen from `cam`? */
function hidden(p: THREE.Vector3, cam: THREE.Vector3): boolean {
  const dx = p.x - cam.x, dy = p.y - cam.y, dz = p.z - cam.z;
  const len2 = dx * dx + dy * dy + dz * dz;
  const t = -(cam.x * dx + cam.y * dy + cam.z * dz) / len2;
  if (t <= 0 || t >= 1) return false;
  const x = cam.x + t * dx, y = cam.y + t * dy, z = cam.z + t * dz;
  return x * x + y * y + z * z < R_EARTH * R_EARTH;
}

/** Moves the DOM labels over their bodies. The spans themselves are rendered by
 * `LabelSpans` outside the canvas; this only writes transforms. */
export function LabelDriver(props: { layer: RefObject<HTMLDivElement> }) {
  const { camera, size } = useThree();
  const v = useRef(new THREE.Vector3());
  useFrame(() => {
    const placed: [number, number][] = [];
    for (const el of props.layer.current?.children ?? []) {
      const span = el as HTMLElement;
      const kin = kinOf(span.dataset.key!);
      let show = !!kin && !hidden(kin.p, camera.position);
      if (kin && show) {
        v.current.copy(kin.p).project(camera);
        show = v.current.z < 1;
        const x = ((v.current.x + 1) / 2) * size.width;
        let y = ((1 - v.current.y) / 2) * size.height;
        // step down past labels already placed here
        for (let i = 0; i < 4 && placed.some(([a, b]) => Math.abs(a - x) < 90 && Math.abs(b - y) < 12); i++) y += 12;
        if (show) placed.push([x, y]);
        span.style.transform = `translate(${x.toFixed(1)}px, ${(y - 7).toFixed(1)}px)`;
      }
      span.style.opacity = show ? "1" : "0";
    }
  });
  return null;
}

export function LabelSpans(props: { items: LabelItem[]; layer: RefObject<HTMLDivElement> }) {
  return (
    <div className="oc-labels" ref={props.layer} aria-hidden="true">
      {props.items.map((i) => <span key={i.key} data-key={i.key} className={i.cls}>{i.text}</span>)}
    </div>
  );
}
