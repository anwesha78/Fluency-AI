// Delicate waveform drawings (thin strokes). Pure SVG, colours from CSS variables.

type Seg = { h: number; fluent: boolean };

/** Fine vertical strokes: a stuttered phrase (grey) followed by the same phrase spoken fluently (accent). */
function strokes(): Seg[] {
  const out: Seg[] = [];
  const s = (h: number) => out.push({ h, fluent: false });
  // repetition: three short identical bursts
  for (let r = 0; r < 3; r++) {
    [0.35, 0.75, 0.55, 0.25].forEach(s);
    s(0.03);
    s(0.03);
  }
  // prolongation: a held, even sound
  for (let i = 0; i < 16; i++) s(0.42 + 0.03 * Math.sin(i * 1.7));
  // block: near silence
  for (let i = 0; i < 12; i++) s(0.02);
  // interjection: a small "um"
  [0.18, 0.28, 0.3, 0.22, 0.12].forEach(s);
  s(0.03);
  // fluent phrase
  for (let i = 0; i < 70; i++) {
    const env = Math.sin((i / 70) * Math.PI) ** 0.6;
    const syl = 0.55 + 0.45 * Math.abs(Math.sin(i * 0.55));
    out.push({ h: Math.max(0.06, env * syl * 0.95), fluent: true });
  }
  return out;
}

export function HairStrokes({
  accent,
  grey = "var(--wave)",
  height = 120,
  gap = 5,
  width = 1.25,
  className = "",
  part = "all",
}: {
  accent: string;
  grey?: string;
  height?: number;
  gap?: number;
  width?: number;
  className?: string;
  part?: "all" | "stutter" | "fluent";
}) {
  const segs = strokes().filter((g) => part === "all" || (part === "fluent") === g.fluent);
  const W = segs.length * gap;
  const mid = height / 2;
  return (
    <svg viewBox={`0 0 ${W} ${height}`} className={className} preserveAspectRatio="none" aria-hidden="true">
      {segs.map((g, i) => {
        const half = Math.max(0.6, (g.h * height) / 2);
        return (
          <line
            key={i}
            x1={i * gap + gap / 2}
            x2={i * gap + gap / 2}
            y1={mid - half}
            y2={mid + half}
            stroke={g.fluent ? accent : grey}
            strokeWidth={width}
            strokeLinecap="round"
            vectorEffect="non-scaling-stroke"
          />
        );
      })}
    </svg>
  );
}
