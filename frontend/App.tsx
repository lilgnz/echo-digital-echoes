// Echo — App.tsx — "Final Cut Pro for AI storytelling"
// Frontend: React + TypeScript + Canvas/WebGL 2D vector plane + timeline
// Backend: FastAPI (backend/main.py) — WS /ws/generate streams tokens.
// Steering: backend/steering.py — attention bias (layer 15) + vectors (layer 18).
import { useState } from "react";
import VectorPlane, { PlaneState } from "./components/VectorPlane";
import Timeline from "./components/Timeline";

export default function App() {
  const [plane, setPlane] = useState<PlaneState>({ tension: 0.3, tone: 0.5, focus: -1 });
  const [text, setText] = useState("");
  const [boxes, setBoxes] = useState<string[]>([]);

  async function generate() {
    // In production: const ws = new WebSocket("ws://localhost:8000/ws/generate")
    // send { prompt, tension, tone, focus }; append each {type:"token"} live.
    // Prototype build in the web artifact mirrors this exactly.
    setText("Elara stood at the edge of the cliff…");
  }

  return (
    <main className="min-h-screen bg-black text-white p-6">
      <header><h1 className="text-3xl font-bold">ECHO</h1>
        <p className="text-zinc-400">Real-time LLM narrative steering — Final Cut Pro for AI storytelling.</p></header>
      <section className="grid md:grid-cols-2 gap-6 mt-6">
        <div>
          <h2>Story — live streaming</h2>
          <p onClick={(e) => {
            const w = (e.target as HTMLElement).textContent;
            if (w) setBoxes([...boxes, w.trim()]);
          }}>{text || "Press Generate. Click any word to draw an attention box around it (bias 2.0–5.0, layer 15)."}</p>
          <button onClick={generate} className="bg-amber-400 text-black px-4 py-2 rounded-lg mt-3">Generate</button>
          <div className="mt-4"><Timeline tokenCount={text.split(" ").length} cursor={text.split(" ").length} onScrub={(n) => setText(text.split(" ").slice(0, n).join(" "))} /></div>
        </div>
        <div>
          <h2>2D Vector Plane</h2>
          <VectorPlane value={plane} onChange={setPlane} />
          <p className="text-xs text-zinc-400 mt-2">Attention boxes: {boxes.join(", ") || "none — click a word in the story"}</p>
        </div>
      </section>
    </main>
  );
}
