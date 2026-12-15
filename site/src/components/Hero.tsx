"use client";

import { motion, useReducedMotion } from "framer-motion";
import { MorphWave } from "./MorphWave";

export function Hero() {
  const reduce = useReducedMotion();
  const rise = (d: number) =>
    reduce ? {} : { initial: { opacity: 0, y: 16 }, animate: { opacity: 1, y: 0 }, transition: { duration: 0.6, delay: d } };

  return (
    <section id="top" className="relative overflow-hidden">
      <div
        aria-hidden="true"
        className="pointer-events-none absolute inset-x-0 -top-40 mx-auto h-[520px] max-w-4xl rounded-full bg-accent/15 blur-3xl"
      />
      <div className="relative mx-auto grid max-w-6xl gap-14 px-5 pb-16 pt-12 sm:pb-20 sm:pt-24 lg:grid-cols-[1.05fr_1fr] lg:items-center lg:gap-16 lg:pb-28">
        <div>
          <motion.p {...rise(0)} className="mb-5 inline-flex items-center gap-2 rounded-full border border-line bg-surface px-3 py-1 font-mono text-xs text-muted">
            <span className="h-1.5 w-1.5 rounded-full bg-accent" />
            Open research · speech AI for stuttering
          </motion.p>
          <motion.h1
            {...rise(0.05)}
            className="font-display text-[2.6rem] font-semibold leading-[1.02] tracking-[-0.03em] sm:text-6xl lg:text-[3.7rem]"
          >
            Say it fluently.
            <br />
            <span className="block text-balance text-accent">Still sound like&nbsp;you.</span>
          </motion.h1>
          <motion.p {...rise(0.12)} className="mt-6 max-w-xl text-lg leading-relaxed text-muted">
            Fluency AI finds the repetitions, held sounds and blocks in a recording, fixes the words, and speaks them
            again smoothly in the speaker&apos;s own voice.
          </motion.p>
          <motion.div {...rise(0.18)} className="mt-9 flex flex-wrap gap-3">
            <a
              href="#demo"
              className="rounded-full bg-accent px-6 py-3 font-medium text-on-accent shadow-[0_8px_30px_-10px_var(--accent)] transition hover:brightness-110"
            >
              Try the demo
            </a>
            <a href="#results" className="rounded-full border border-line bg-surface px-6 py-3 font-medium transition hover:border-fg/40">
              See the research
            </a>
          </motion.div>
          <motion.dl {...rise(0.24)} className="mt-12 grid max-w-lg grid-cols-3 gap-6 border-t border-line pt-6">
            {[
              ["19%→1%", "stuttered frames"],
              ["0.745", "voice similarity"],
              ["5.7%", "word error rate"],
            ].map(([v, l]) => (
              <div key={l}>
                <dt className="sr-only">{l}</dt>
                <dd className="whitespace-nowrap font-display text-xl font-semibold tracking-tight sm:text-2xl">{v}</dd>
                <dd className="mt-1 text-xs text-muted">{l}</dd>
              </div>
            ))}
          </motion.dl>
        </div>

        <motion.div
          {...(reduce ? {} : { initial: { opacity: 0, scale: 0.97 }, animate: { opacity: 1, scale: 1 }, transition: { duration: 0.8, delay: 0.1 } })}
          className="rounded-[28px] border border-line bg-surface p-6 shadow-[0_30px_80px_-40px_rgba(0,0,0,0.35)] sm:p-8"
        >
          <div className="mb-6 flex items-center justify-between">
            <span className="font-mono text-xs text-muted">How it sounds, in one picture</span>
            <span className="rounded-full bg-accent-soft px-2.5 py-1 font-mono text-[11px] text-accent">illustration</span>
          </div>
          <MorphWave />
          <p className="mt-6 rounded-2xl bg-surface-2 p-4 text-[15px] leading-relaxed">
            <span className="text-muted line-through decoration-rep decoration-2">I w- w- want to</span>{" "}
            <span className="text-muted line-through decoration-pro decoration-2">sssay</span>{" "}
            <span className="text-muted line-through decoration-int decoration-2">um</span> …
            <span className="mx-2 text-accent">→</span>
            <span className="font-medium">I want to say this.</span>
          </p>
        </motion.div>
      </div>
    </section>
  );
}
