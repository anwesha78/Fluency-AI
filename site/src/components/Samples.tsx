"use client";

import audio from "../../public/samples/samples.json";
import { SAMPLES, SYSTEMS, type Kind, type Sample, type Token } from "@/content/samples";
import { useId, useState } from "react";
import { Player } from "./Player";
import { Reveal, SectionHead } from "./ui";

type Clip = { src: string; dur: number; peaks: number[] };
type Audio = { target: string; clips: Record<string, Clip> };
const AUDIO = audio as unknown as Record<string, Audio>;

const MARK: Record<Kind, string> = {
  repetition: "decoration-[#a87a3c] dark:decoration-[#d2a865]",
  prolongation: "decoration-[#4d6f91] dark:decoration-[#8fb0d1]",
  block: "decoration-[#7d5b82] dark:decoration-[#b996be]",
};

function Transcript({ tokens }: { tokens: Token[] }) {
  return (
    <>
      {tokens.map((tk, i) =>
        typeof tk === "string" ? (
          <span key={i}>{tk}</span>
        ) : (
          <span key={i} title={tk.note} className={`underline decoration-[1.5px] underline-offset-[5px] ${MARK[tk.kind]}`}>
            {tk.t}
            <span className="sr-only"> ({tk.note})</span>
          </span>
        ),
      )}
    </>
  );
}

function SampleCard({ s, n }: { s: Sample; n: number }) {
  const [sys, setSys] = useState<string>("B1_f5");
  const a = AUDIO[s.id];
  const name = useId();
  if (!a) return null;
  const input = a.clips.input;
  const out = a.clips[sys] ?? a.clips.B1_f5;
  const sysLabel = SYSTEMS.find((x) => x.key === sys)?.label ?? "";

  return (
    <article
      aria-labelledby={`${name}-h`}
      className={`rounded-[24px] border bg-surface p-6 shadow-soft sm:p-9 ${s.hard ? "border-dashed border-muted/50" : "border-line"}`}
    >
      <header className="flex flex-wrap items-start justify-between gap-4">
        <div>
          <h3 id={`${name}-h`} className="serif text-[26px] leading-tight">
            {s.hard ? s.hard.title : s.speaker}
          </h3>
          <p className="mt-1 text-[13px] text-muted">
            {s.hard ? `${s.speaker} · ` : ""}LibriSpeech speaker {s.id.split("-")[0]} · {Math.round(input.dur)} s
          </p>
        </div>
        <ul className="flex flex-wrap gap-2" aria-label="Stutter types">
          {s.hard && <li className="rounded-full bg-fg px-3 py-1 text-[12px] text-bg">Known limitation</li>}
          {s.tags.map((t) => (
            <li key={t} className="rounded-full border border-line px-3 py-1 text-[12px] text-muted">
              {t}
            </li>
          ))}
        </ul>
      </header>

      <div className="mt-8 grid gap-8 md:grid-cols-2 md:gap-10">
        <div>
          <p className="mb-3 text-[13px] font-medium">Stuttered input</p>
          <Player src={input.src} peaks={input.peaks} dur={input.dur} label={`${s.speaker}, stuttered input`} />
        </div>
        <div>
          <p className="mb-3 text-[13px] font-medium text-accent">Fluent output · same voice</p>
          <Player key={sys} src={out.src} peaks={out.peaks} dur={out.dur} label={`${s.speaker}, fluent output, ${sysLabel}`} tone="accent" />
        </div>
      </div>

      <div className="mt-8 grid gap-4 rounded-2xl bg-surface-2 p-5 text-[15px] leading-[1.75] sm:p-6 md:grid-cols-[1fr_auto_1fr] md:gap-6">
        <p className="text-muted">
          <span className="sr-only">Transcript of the stuttered input: </span>
          <Transcript tokens={s.input} />
        </p>
        <span aria-hidden="true" className="self-center text-center text-accent md:px-1">
          <span className="md:hidden">↓</span>
          <span className="hidden md:inline">→</span>
        </span>
        <p>
          <span className="sr-only">Corrected text spoken by the fluent output: </span>
          {a.target}
        </p>
      </div>

      {s.hard && <p className="mt-5 text-[14px] leading-relaxed text-muted">{s.hard.body}</p>}

      <fieldset className="mt-7">
        <legend className="mb-2.5 text-[12px] text-muted">Voice system</legend>
        <div className="grid grid-cols-3 gap-1 rounded-full border border-line p-1 sm:inline-grid">
          {SYSTEMS.map((x) => (
            <label
              key={x.key}
              className={`cursor-pointer whitespace-nowrap rounded-full px-2 py-1.5 text-center text-[12px] sm:px-3.5 sm:text-[13px] transition-colors has-[:focus-visible]:outline-2 has-[:focus-visible]:outline-accent ${
                sys === x.key ? "bg-fg text-bg" : "text-muted hover:text-fg"
              }`}
            >
              <input type="radio" name={name} value={x.key} checked={sys === x.key} onChange={() => setSys(x.key)} className="sr-only" />
              <span className="sm:hidden" aria-hidden="true">{x.short}</span>
              <span className="max-sm:sr-only">{x.label}</span>
            </label>
          ))}
        </div>
      </fieldset>
      <span className="sr-only">Card {n}</span>
    </article>
  );
}

export function Samples() {
  const all = SAMPLES;
  return (
    <section id="samples" aria-labelledby="samples-title" className="border-t border-line py-24 sm:py-32">
      <div className="mx-auto max-w-6xl px-6">
        <SectionHead id="samples" kicker="Listen" title={<>Hear the difference</>}>
          Real recordings from the public LibriStutter dataset. On the left, the stuttered input; on the right, the same
          words spoken fluently in a clone of that speaker&rsquo;s voice. Switch between the three voice systems to
          compare them.
        </SectionHead>
        <Reveal className="mt-8 flex flex-wrap justify-center gap-x-6 gap-y-2 text-[13px] text-muted">
          <span className="flex items-center gap-2">
            <span className="h-[2px] w-5 bg-[#a87a3c] dark:bg-[#d2a865]" aria-hidden="true" /> repetition
          </span>
          <span className="flex items-center gap-2">
            <span className="h-[2px] w-5 bg-[#4d6f91] dark:bg-[#8fb0d1]" aria-hidden="true" /> prolongation
          </span>
          <span className="flex items-center gap-2">
            <span className="h-[2px] w-5 bg-[#7d5b82] dark:bg-[#b996be]" aria-hidden="true" /> block
          </span>
        </Reveal>
        <div className="mt-14 space-y-8">
          {all.map((s, i) => (
            <Reveal key={s.id}>
              <SampleCard s={s} n={i + 1} />
            </Reveal>
          ))}
        </div>
        <p className="mx-auto mt-10 max-w-2xl text-center text-[13px] leading-relaxed text-muted">
          LibriStutter adds synthetic stutters to LibriSpeech audiobook recordings. Its labels cover repetitions and
          prolongations but no interjections, so none are shown here. Stutter types come from the dataset&rsquo;s
          annotations. The fluent output is generated from the corrected text and a short fluent clip of the same
          speaker.
        </p>
      </div>
    </section>
  );
}
