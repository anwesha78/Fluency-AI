// Delicate waveform drawings for the hero variants. Pure SVG, no animation beyond a fade.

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
  grey = "#B9B6AE",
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

/** A single continuous hairline: broken and halting on the left, a calm even wave on the right. */
export function HairLine({ accent, grey = "#B3AFA6", className = "" }: { accent: string; grey?: string; className?: string }) {
  const H = 100;
  const mid = H / 2;
  const pts = (from: number, to: number, f: (x: number) => number) => {
    const p: string[] = [];
    for (let x = from; x <= to; x += 1) p.push(`${x},${(mid - f(x)).toFixed(2)}`);
    return p.join(" ");
  };
  // stuttered part 0..440
  const stut = (x: number) => {
    if (x < 150) {
      const k = x % 50; // three repeated packets
      return k < 34 ? 22 * Math.sin((k / 34) * Math.PI) * Math.sin(k * 0.9) : 0;
    }
    if (x < 260) return 12 * Math.sin(x * 0.7); // held sound: flat, even
    if (x < 360) return 0; // block: silence
    if (x < 400) return 8 * Math.sin(((x - 360) / 40) * Math.PI) * Math.sin(x * 0.8); // "um"
    return 0;
  };
  const flu = (x: number) => {
    const t = (x - 440) / 560;
    const env = Math.sin(t * Math.PI) ** 0.7;
    return 30 * env * Math.sin(x * 0.32) * (0.75 + 0.25 * Math.sin(x * 0.05));
  };
  return (
    <svg viewBox={`0 0 1000 ${H}`} className={className} preserveAspectRatio="none" aria-hidden="true">
      <polyline points={pts(0, 440, stut)} fill="none" stroke={grey} strokeWidth="1.25" vectorEffect="non-scaling-stroke" strokeLinejoin="round" />
      <polyline points={pts(440, 1000, flu)} fill="none" stroke={accent} strokeWidth="1.5" vectorEffect="non-scaling-stroke" strokeLinejoin="round" />
    </svg>
  );
}
