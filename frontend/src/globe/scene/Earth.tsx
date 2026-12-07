import { useMemo, useRef } from "react";
import { useFrame } from "@react-three/fiber";
import * as THREE from "three";
import { coastlineSegments, landMaskTexture } from "../../coastlines";
import { R_EARTH } from "../../components/orbitScene";
import { earthSphereGeometry } from "../../earthSphere";
import { clock } from "../clock";
import { gmst, sunDirection } from "../orbit";

/** The Earth at the scene clock: turned by sidereal time under the inertial
 * (TEME, z-up) scene, and lit from where the Sun really is. Everything is drawn
 * from bundled coastline data; no imagery is fetched. `children` turn with it. */
export function Earth(props: { children?: React.ReactNode }) {
  const grid = useMemo(() => new THREE.WireframeGeometry(earthSphereGeometry(R_EARTH * 1.001, 24, 12)), []);
  const ocean = useMemo(() => earthSphereGeometry(R_EARTH, 96, 48), []);
  const coast = useMemo(() => coastlineSegments(R_EARTH * 1.002), []);
  const land = useMemo(() => landMaskTexture(2048, 1024, "#3b4a42", "#12263a"), []);
  const spin = useRef<THREE.Group>(null);
  const sun = useRef<THREE.DirectionalLight>(null);

  useFrame(() => {
    if (spin.current) spin.current.rotation.z = gmst(clock.t);
    const s = sunDirection(clock.t);
    sun.current?.position.set(s[0] * 100, s[1] * 100, s[2] * 100);
  });

  return (
    <>
      <ambientLight intensity={1.7} />
      <directionalLight ref={sun} intensity={2.4} />
      <group ref={spin}>
        {/* the handlers make the Earth opaque to picking: nothing behind it reacts */}
        <mesh geometry={ocean} onPointerMove={(e) => e.stopPropagation()} onClick={(e) => e.stopPropagation()}>
          <meshStandardMaterial map={land} roughness={0.95} metalness={0} />
        </mesh>
        <lineSegments geometry={grid} raycast={() => null}>
          <lineBasicMaterial color="#5f6b7c" transparent opacity={0.16} />
        </lineSegments>
        <lineSegments raycast={() => null}>
          <bufferGeometry>
            <bufferAttribute attach="attributes-position" args={[coast, 3]} />
          </bufferGeometry>
          <lineBasicMaterial color="#8fb3d1" transparent opacity={0.55} />
        </lineSegments>
        {props.children}
      </group>
      <mesh raycast={() => null}>
        <sphereGeometry args={[R_EARTH * 1.025, 48, 32]} />
        <meshBasicMaterial color="#2a6db5" transparent opacity={0.08}
          side={THREE.BackSide} blending={THREE.AdditiveBlending} depthWrite={false} />
      </mesh>
    </>
  );
}
