import * as THREE from "three";

/** Builds a sphere with Earth-fixed (ECEF) axes: +Z is the polar axis, matching
 * the z-up TEME convention used for satellite geometry elsewhere in this scene,
 * and standard equirectangular UVs (u=0 at lon=-180, v=1 at lat=+90) so a
 * canvas-drawn land/ocean texture lines up exactly with lon/lat-derived
 * geometry like coastlineSegments(). Three.js's built-in SphereGeometry uses Y
 * as its pole axis, which doesn't match this scene's z-up frame — reusing it
 * (even just for a wireframe graticule) puts its "poles" out on the true
 * equator instead of at the true north/south poles. The uv.y = 1 - v flip
 * mirrors what SphereGeometry itself does: WebGL samples textures bottom-row
 * first, so with a canvas texture's default flipY, v=1 (not v=0) is what
 * lands on the top row of the drawn image. */
export function earthSphereGeometry(radius: number, lonSegments = 64, latSegments = 32): THREE.BufferGeometry {
  const positions: number[] = [];
  const normals: number[] = [];
  const uvs: number[] = [];
  const indices: number[] = [];

  for (let i = 0; i <= latSegments; i++) {
    const v = i / latSegments;
    const lat = ((90 - v * 180) * Math.PI) / 180;
    const cosLat = Math.cos(lat), sinLat = Math.sin(lat);
    for (let j = 0; j <= lonSegments; j++) {
      const u = j / lonSegments;
      const lon = ((-180 + u * 360) * Math.PI) / 180;
      const x = cosLat * Math.cos(lon), y = cosLat * Math.sin(lon), z = sinLat;
      positions.push(radius * x, radius * y, radius * z);
      normals.push(x, y, z);
      uvs.push(u, 1 - v);
    }
  }

  const stride = lonSegments + 1;
  for (let i = 0; i < latSegments; i++) {
    for (let j = 0; j < lonSegments; j++) {
      const a = i * stride + j, b = a + 1, c = a + stride, d = c + 1;
      indices.push(b, a, d, a, c, d);
    }
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.Float32BufferAttribute(positions, 3));
  geo.setAttribute("normal", new THREE.Float32BufferAttribute(normals, 3));
  geo.setAttribute("uv", new THREE.Float32BufferAttribute(uvs, 2));
  geo.setIndex(indices);
  return geo;
}
