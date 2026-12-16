// Echo — VectorPlane.tsx
// 2D control plane. X = Tension (-1) <-> Resolution (+1).
// Y = Tender (-1) <-> Wondrous (+1). Toggle: Character Focus Elara <-> Narrator.
// Drag the knob. On move: hidden = base + tension_vec*tension + tone_vec*tone + elara_vec*focus
// Vectors are difference-of-means at layer 18 (layers 16-20).
import { useRef, useState } from "react";

export type PlaneState = { tension: number; tone: number; focus: number };

export default function VectorPlane({ value, onChange }: {
  value: PlaneState;
  onChange: (v: PlaneState) => void;
}) {
  const ref = useRef<HTMLDivElement>(null);
  const [dragging, setDragging] = useState(false);

  const update = (e: React.PointerEvent) => {
    const el = ref.current;
    if (!el) return;
    const r = el.getBoundingClientRect();
    const x = Math.max(-1, Math.min(1, ((e.clientX - r.left) / r.width) * 2 - 1));
    const y = Math.max(-1, Math.min(1, 1 - ((e.clientY - r.top) / r.height) * 2));
    // x: -1 Resolution .. +1 Tension ; y: -1 Tender .. +1 Wondrous
    onChange({ ...value, tension: +x.toFixed(2), tone: +y.toFixed(2) });
  };

  return (
    <div>
      <div
        ref={ref}
        onPointerDown={(e) => { setDragging(true); (e.target as HTMLElement).setPointerCapture(e.pointerId); update(e); }}
        onPointerMove={(e) => { if (dragging) update(e); }}
        onPointerUp={() => setDragging(false)}
        className="relative h-64 w-full cursor-crosshair select-none rounded-xl border border-zinc-700 bg-zinc-950"
        style={{ backgroundImage: "linear-gradient(rgba(255,255,255,.05) 1px, transparent 1px), linear-gradient(90deg, rgba(255,255,255,.05) 1px, transparent 1px)", backgroundSize: "32px 32px" }}
      >
        <span className="absolute left-2 top-1/2 -translate-y-1/2 text-[10px] tracking-widest text-zinc-400">← RESOLUTION</span>
        <span className="absolute right-2 top-1/2 -translate-y-1/2 text-[10px] tracking-widest text-zinc-400">TENSION →</span>
        <span className="absolute left-1/2 top-2 -translate-x-1/2 text-[10px] tracking-widest text-zinc-400">WONDROUS ↑</span>
        <span className="absolute bottom-2 left-1/2 -translate-x-1/2 text-[10px] tracking-widest text-zinc-400">↓ TENDER</span>
        <div className="absolute h-full w-px bg-zinc-800 left-1/2" />
        <div className="absolute w-full h-px bg-zinc-800 top-1/2" />
        <div
          className="absolute h-6 w-6 -translate-x-1/2 -translate-y-1/2 rounded-full border-2 border-white bg-amber-400 shadow-lg"
          style={{ left: `${((value.tension + 1) / 2) * 100}%`, top: `${((1 - value.tone) / 2) * 100}%` }}
        />
      </div>
      <div className="mt-3 flex gap-2">
        {(["Elara", "Narrator"] as const).map((who) => (
          <button key={who} onClick={() => onChange({ ...value, focus: who === "Elara" ? -1 : 1 })}
            className={`flex-1 rounded-lg px-3 py-2 text-sm ${value.focus === (who === "Elara" ? -1 : 1) ? "bg-amber-400 text-black" : "bg-zinc-800 text-zinc-200"}`}>
            Focus: {who}
          </button>
        ))}
      </div>
      <p className="mt-2 font-mono text-[11px] text-zinc-400">
        hidden = base + {value.tension.toFixed(2)}·tension_vec + {value.tone.toFixed(2)}·tone_vec + {(-value.focus).toFixed(2)}·elara_vec · layer 18
      </p>
    </div>
  );
}
