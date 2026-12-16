// Echo — Timeline.tsx
// Timeline scrubbing: drag the cursor back/forth. We do NOT just jump in text.
// We truncate the KV-cache to token N and re-run generation from N with a new seed.
// Store full KV-cache up to token N; scrub => truncate cache => continue.
import React from "react";

export default function Timeline({ tokenCount, cursor, onScrub }: {
  tokenCount: number;
  cursor: number;
  onScrub: (n: number) => void;
}) {
  return (
    <div>
      <div className="flex justify-between font-mono text-[11px] text-zinc-400">
        <span>TOKEN 0</span>
        <span>CURSOR {cursor} / {tokenCount} TOKENS · KV-CACHE {tokenCount}</span>
        <span>TOKEN {tokenCount}</span>
      </div>
      <input type="range" min={0} max={Math.max(tokenCount, 1)} value={cursor}
        onChange={(e) => onScrub(Number(e.target.value))}
        className="w-full accent-amber-400" />
      <p className="font-mono text-[11px] text-zinc-400">
        Scrub → truncate KV-cache to token N → new random seed → fresh content from N.
      </p>
    </div>
  );
}
