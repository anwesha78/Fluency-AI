"use client";

import { motion, useReducedMotion } from "framer-motion";
import { useEffect, useState } from "react";

type Kind = "rep" | "pro" | "blk" | "int" | null;

const N = 60;

/** A deterministic "fluent speech" envelope: syllable bumps on a slow phrase contour. */
function fluent(): number[] {
  return Array.from({ length: N }, (_, i) => {
    const phrase = 0.55 + 0.3 * Math.sin((i / N) * Math.PI);
    const syll = 0.5 + 0.5 * Math.abs(Math.sin(i * 0.9 + 0.4));
    return Math.max(0.12, Math.min(1, phrase * (0.45 + 0.6 * syll)));
  });
}

/** The same sentence with stutters: a repeated burst, a held sound, a silent block and an "um". */
function stuttered(): { h: number[]; kind: Kind[] } {
  const h: number[] = [];
  const kind: Kind[] = [];
  const push = (v: number, k: Kind = null) => {
    h.push(v);
    kind.push(k);
  };
  for (let r = 0; r < 3; r++) {
    // "w- w- w-"
    [0.7, 0.95, 0.5].forEach((v) => push(v, "rep"));
    push(0.06, "rep");
  }
  [0.55, 0.8, 0.65, 0.4].forEach((v) => push(v));
  for (let i = 0; i < 11; i++) push(0.42 + 0.02 * Math.sin(i), "pro"); // "sssss"
  [0.75, 0.9, 0.6].forEach((v) => push(v));
  for (let i = 0; i < 7; i++) push(0.04, "blk"); // silence where the word is stuck
  [0.3, 0.38, 0.3].forEach((v) => push(v, "int")); // "um"
  const tail = fluent().slice(30);
  while (h.length < N) push(tail[h.length % tail.length]);
  return { h: h.slice(0, N), kind: kind.slice(0, N) };
}

const FLUENT = fluent();
const STUT = stuttered();

const KIND_CLASS: Record<Exclude<Kind, null>, string> = {
  rep: "bg-rep",
  pro: "bg-pro",
  blk: "bg-blk",
  int: "bg-int",
};

export function MorphWave() {
  const reduce = useReducedMotion();
  const [isFluent, setFluent] = useState(false);

  useEffect(() => {
    if (reduce) return;
    let t: ReturnType<typeof setTimeout>;
    const loop = (next: boolean) => {
      t = setTimeout(() => {
        setFluent(next);
        loop(!next);
      }, next ? 2200 : 3200);
    };
    loop(true);
    return () => clearTimeout(t);
  }, [reduce]);

  if (reduce) {
    return (
      <div className="space-y-6" role="img" aria-label="Waveform of stuttered speech, with repetitions, a held sound, a silent block and an um, above the same sentence spoken fluently.">
        <Bars heights={STUT.h} kinds={STUT.kind} fluent={false} animate={false} label="Stuttered input" />
        <Bars heights={FLUENT} kinds={[]} fluent animate={false} label="Fluent output" />
      </div>
    );
  }

  return (
    <div role="img" aria-label="Animated waveform: stuttered speech with repetitions, a held sound, a silent block and an um morphs into the same sentence spoken fluently.">
      <Bars
        heights={isFluent ? FLUENT : STUT.h}
        kinds={isFluent ? [] : STUT.kind}
        fluent={isFluent}
        animate
        label={isFluent ? "Fluent output, same voice" : "Stuttered input"}
      />
    </div>
  );
}

function Bars({
  heights,
  kinds,
  fluent,
  animate,
  label,
}: {
  heights: number[];
  kinds: Kind[];
  fluent: boolean;
  animate: boolean;
  label: string;
}) {
  return (
    <figure aria-hidden="true">
      <div className="flex h-36 items-center gap-[3px] sm:h-44 sm:gap-1">
        {heights.map((v, i) => {
          const k = kinds[i];
          const color = k ? KIND_CLASS[k] : fluent ? "bg-accent" : "bg-muted/55";
          return (
            <motion.span
              key={i}
              className={`block w-full flex-1 origin-center rounded-full transition-colors duration-700 ${color}`}
              style={{ height: "100%" }}
              initial={false}
              animate={{ scaleY: v }}
              transition={animate ? { type: "spring", stiffness: 70, damping: 14, delay: i * 0.012 } : { duration: 0 }}
            />
          );
        })}
      </div>
      <figcaption className="mt-4 flex items-center justify-between gap-4 font-mono text-xs uppercase tracking-[0.14em] text-muted">
        <span className="whitespace-nowrap">{label}</span>
        <span className="hidden gap-3 sm:flex">
          {fluent ? (
            <span className="text-accent">smooth · same speaker</span>
          ) : (
            <>
              <Legend c="bg-rep" t="repetition" />
              <Legend c="bg-pro" t="prolongation" />
              <Legend c="bg-blk" t="block" />
              <Legend c="bg-int" t="interjection" />
            </>
          )}
        </span>
      </figcaption>
    </figure>
  );
}

function Legend({ c, t }: { c: string; t: string }) {
  return (
    <span className="flex items-center gap-1.5 normal-case tracking-normal">
      <span className={`h-2 w-2 rounded-full ${c}`} />
      {t}
    </span>
  );
}
