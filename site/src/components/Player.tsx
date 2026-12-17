"use client";

import { useEffect, useRef, useState } from "react";

// Only one clip on the page plays at a time.
let current: HTMLAudioElement | null = null;

function fmt(s: number) {
  if (!Number.isFinite(s)) return "0:00";
  const m = Math.floor(s / 60);
  return `${m}:${String(Math.floor(s % 60)).padStart(2, "0")}`;
}

export function Player({
  src,
  peaks,
  dur,
  label,
  tone = "ink",
}: {
  src: string;
  peaks: number[];
  dur: number;
  label: string;
  tone?: "ink" | "accent";
}) {
  const audio = useRef<HTMLAudioElement>(null);
  const [playing, setPlaying] = useState(false);
  const [t, setT] = useState(0);
  const [loading, setLoading] = useState(false);
  const wrap = useRef<HTMLDivElement>(null);
  const [n, setN] = useState(peaks.length);

  useEffect(() => {
    const el = wrap.current;
    if (!el) return;
    const ro = new ResizeObserver(([e]) => setN(Math.max(24, Math.min(peaks.length, Math.floor(e.contentRect.width / 4.5)))));
    ro.observe(el);
    return () => ro.disconnect();
  }, [peaks.length]);

  useEffect(() => {
    const a = audio.current;
    if (!a) return;
    let raf = 0;
    const tick = () => {
      setT(a.currentTime);
      raf = requestAnimationFrame(tick);
    };
    const onPlay = () => {
      if (current && current !== a) current.pause();
      current = a;
      setPlaying(true);
      setLoading(false);
      raf = requestAnimationFrame(tick);
    };
    const onPause = () => {
      setPlaying(false);
      cancelAnimationFrame(raf);
      setT(a.currentTime);
    };
    const onEnd = () => {
      a.currentTime = 0;
      setT(0);
    };
    a.addEventListener("play", onPlay);
    a.addEventListener("pause", onPause);
    a.addEventListener("ended", onEnd);
    a.addEventListener("waiting", () => setLoading(true));
    a.addEventListener("playing", () => setLoading(false));
    return () => {
      cancelAnimationFrame(raf);
      a.pause();
      a.removeEventListener("play", onPlay);
      a.removeEventListener("pause", onPause);
      a.removeEventListener("ended", onEnd);
    };
  }, [src]);

  const toggle = () => {
    const a = audio.current;
    if (!a) return;
    if (a.paused) {
      setLoading(true);
      a.play().catch(() => setLoading(false));
    } else a.pause();
  };

  const frac = Math.min(1, t / dur);
  const color = tone === "accent" ? "var(--accent)" : "var(--fg)";
  // Down-sample to n bars (max of each bucket) so lines never crowd together.
  const bars = Array.from({ length: n }, (_, i) => {
    const a = Math.floor((i * peaks.length) / n);
    const b = Math.max(a + 1, Math.floor(((i + 1) * peaks.length) / n));
    return Math.max(...peaks.slice(a, b));
  });
  const W = bars.length * 4;

  return (
    <div className="flex items-center gap-4">
      <button
        type="button"
        onClick={toggle}
        aria-label={`${playing ? "Pause" : "Play"}: ${label}`}
        className="grid h-11 w-11 shrink-0 place-items-center rounded-full border transition-colors"
        style={playing || tone === "accent" ? { background: color, borderColor: color, color: "var(--bg)" } : { borderColor: "var(--line)" }}
      >
        {playing ? (
          <svg viewBox="0 0 12 12" className="h-3 w-3" aria-hidden="true">
            <path d="M3 2h2v8H3zM7 2h2v8H7z" fill="currentColor" />
          </svg>
        ) : (
          <svg viewBox="0 0 12 12" className={`ml-0.5 h-3 w-3 ${loading ? "animate-pulse" : ""}`} aria-hidden="true">
            <path d="M3 1.8v8.4L10 6z" fill="currentColor" />
          </svg>
        )}
      </button>
      <div ref={wrap} className="relative min-w-0 flex-1">
        <svg viewBox={`0 0 ${W} 40`} preserveAspectRatio="none" className="h-10 w-full" aria-hidden="true">
          {bars.map((p, i) => {
            const h = Math.max(0.8, p * 36) / 2;
            const played = i / bars.length < frac;
            return (
              <line
                key={i}
                x1={i * 4 + 2}
                x2={i * 4 + 2}
                y1={20 - h}
                y2={20 + h}
                stroke={played ? color : "var(--wave)"}
                strokeWidth="1.3"
                strokeLinecap="round"
                vectorEffect="non-scaling-stroke"
              />
            );
          })}
        </svg>
        <input
          type="range"
          min={0}
          max={dur}
          step={0.1}
          value={t}
          aria-label={`Seek: ${label}`}
          aria-valuetext={`${fmt(t)} of ${fmt(dur)}`}
          onChange={(e) => {
            const a = audio.current;
            if (a) a.currentTime = Number(e.target.value);
            setT(Number(e.target.value));
          }}
          className="absolute inset-0 h-full w-full cursor-pointer opacity-0"
        />
      </div>
      <span className="tabular w-10 shrink-0 text-right text-[12px] text-muted">{fmt(playing || t > 0 ? t : Math.round(dur))}</span>
      <audio ref={audio} src={src} preload="none" />
    </div>
  );
}
