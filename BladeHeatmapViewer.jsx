import React, { useEffect, useMemo, useState } from "react";
import * as THREE from "three";
import { Canvas } from "@react-three/fiber";
import { OrbitControls } from "@react-three/drei";

function temperatureToColor(normalized) {
  const t = Math.max(0, Math.min(1, normalized));
  const color = new THREE.Color();
  // Cool blue (0.0) -> cyan/green -> warm yellow -> hot red (1.0)
  const hue = (1.0 - t) * 0.66;
  color.setHSL(hue, 0.95, 0.52);
  return color;
}

function BladeHeatmapCloud({ points }) {
  const geometry = useMemo(() => {
    const geom = new THREE.BufferGeometry();
    const positions = new Float32Array(points.length * 3);
    const colors = new Float32Array(points.length * 3);

    points.forEach((pt, idx) => {
      // Scale coordinates slightly for comfortable camera framing
      positions[idx * 3] = pt.x * 3.0 - 1.5;
      positions[idx * 3 + 1] = pt.y * 3.0 - 0.6;
      positions[idx * 3 + 2] = pt.z * 3.0 - 0.3;

      const c = temperatureToColor(pt.normalized ?? 0.5);
      colors[idx * 3] = c.r;
      colors[idx * 3 + 1] = c.g;
      colors[idx * 3 + 2] = c.b;
    });

    geom.setAttribute("position", new THREE.BufferAttribute(positions, 3));
    geom.setAttribute("color", new THREE.BufferAttribute(colors, 3));
    return geom;
  }, [points]);

  useEffect(() => {
    return () => geometry.dispose();
  }, [geometry]);

  return (
    <points geometry={geometry}>
      <pointsMaterial size={0.14} vertexColors sizeAttenuation />
    </points>
  );
}

export default function BladeHeatmapViewer({ dataUrl = "/heatmap_data.json" }) {
  const [payload, setPayload] = useState(null);
  const [error, setError] = useState("");

  useEffect(() => {
    let active = true;
    fetch(dataUrl)
      .then((res) => {
        if (!res.ok) throw new Error(`HTTP ${res.status} while loading ${dataUrl}`);
        return res.json();
      })
      .then((json) => {
        if (active) setPayload(json);
      })
      .catch((err) => {
        if (active) setError(err.message);
      });

    return () => {
      active = false;
    };
  }, [dataUrl]);

  if (error) {
    return <div style={{ color: "#f87171" }}>Heatmap load failed: {error}</div>;
  }

  if (!payload) {
    return <div>Loading PINN thermal heatmap...</div>;
  }

  return (
    <div style={{ width: "100%", height: "480px", background: "#0b1020", borderRadius: "12px" }}>
      <div style={{ padding: "8px 14px", color: "#e2e8f0", fontSize: "14px" }}>
        t = {payload.time}s | Points: {payload.count} | T Range:{" "}
        {payload.temp_min?.toFixed(1)} – {payload.temp_max?.toFixed(1)}
      </div>
      <Canvas camera={{ position: [0, 0.5, 4.5], fov: 45 }}>
        <ambientLight intensity={0.7} />
        <directionalLight position={[4, 6, 5]} intensity={1.1} />
        <BladeHeatmapCloud points={payload.points || []} />
        <OrbitControls enableDamping />
      </Canvas>
    </div>
  );
}