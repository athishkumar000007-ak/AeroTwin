import React, { useMemo } from "react";
import { Canvas } from "@react-three/fiber";
import { OrbitControls, Environment } from "@react-three/drei";
import * as THREE from "three";

function createBladeGeometry(radialSegs = 24, spanSegs = 40) {
  const positions = [];
  const indices = [];

  for (let i = 0; i <= spanSegs; i++) {
    const v = i / spanSegs; // 0 (root) -> 1 (tip)
    const z = v * 2.5;
    const twist = v * 0.9;
    const chord = 0.75 * (1.0 - 0.35 * v);
    const thickness = 0.14 * (1.0 - 0.45 * v);

    for (let j = 0; j <= radialSegs; j++) {
      const u = j / radialSegs;
      const angle = u * Math.PI * 2;
      const localX = Math.cos(angle) * (chord * 0.5);
      const localY = Math.sin(angle) * (thickness * 0.5) + 0.06 * Math.sin(u * Math.PI);

      const rotX = localX * Math.cos(twist) - localY * Math.sin(twist);
      const rotY = localX * Math.sin(twist) + localY * Math.cos(twist);

      positions.push(rotX, rotY, z);
    }
  }

  const rowStride = radialSegs + 1;
  for (let i = 0; i < spanSegs; i++) {
    for (let j = 0; j < radialSegs; j++) {
      const a = i * rowStride + j;
      const b = (i + 1) * rowStride + j;
      const c = (i + 1) * rowStride + (j + 1);
      const d = i * rowStride + (j + 1);

      indices.push(a, b, d);
      indices.push(b, c, d);
    }
  }

  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.Float32BufferAttribute(positions, 3));
  geometry.setIndex(indices);
  geometry.computeVertexNormals();
  return geometry;
}

function BladeMesh() {
  const geometry = useMemo(() => createBladeGeometry(), []);

  return (
    <mesh geometry={geometry} rotation={[-Math.PI / 2, 0, 0]}>
      <meshStandardMaterial color="#8fa3b8" metalness={0.65} roughness={0.3} />
    </mesh>
  );
}

export default function TurbineBladeViewer() {
  return (
    <div style={{ width: "100vw", height: "100vh", background: "#0f172a" }}>
      <Canvas camera={{ position: [2.5, 2.2, 3.2], fov: 45 }}>
        <ambientLight intensity={0.6} />
        <directionalLight position={[4, 6, 5]} intensity={1.4} />
        <BladeMesh />
        <OrbitControls makeDefault />
        <Environment preset="city" />
      </Canvas>
    </div>
  );
}