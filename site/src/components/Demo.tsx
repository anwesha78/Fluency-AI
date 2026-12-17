"use client";

import { useEffect, useRef, useState } from "react";
import { Card, Reveal, SectionHead } from "./ui";

// The backend is a public Hugging Face Space (Gradio, free CPU). No keys live in this page.
const SPACE = process.env.NEXT_PUBLIC_DEMO_SPACE ?? "";
const MAX_S = 20;

type Word = { text: string; disfluent: boolean; kind?: string };
type Update = {
  stage: "detect" | "transcribe" | "correct" | "revoice" | "done" | "error";
  message?: string;
  words?: Word[];
  corrected?: string;
  seconds?: number;
};

const STEPS = [
  ["wake", "Waking the server"],
  ["detect", "Detecting stutters"],
  ["transcribe", "Transcribing"],
  ["correct", "Correcting the text"],
  ["revoice", "Re-voicing (XTTS-v2)"],
] as const;
type StepKey = (typeof STEPS)[number][0];

async function durationOf(blob: Blob): Promise<number> {
  const ctx = new AudioContext();
  try {
    const buf = await ctx.decodeAudioData(await blob.arrayBuffer());
    return buf.duration;
  } finally {
    ctx.close();
  }
}

export function Demo() {
  const [clip, setClip] = useState<{ blob: Blob; url: string; name: string } | null>(null);
  const [consent, setConsent] = useState(false);
  const [recording, setRecording] = useState(false);
  const [elapsed, setElapsed] = useState(0);
  const [step, setStep] = useState<StepKey | null>(null);
  const [done, setDone] = useState<StepKey[]>([]);
  const [note, setNote] = useState("");
  const [error, setError] = useState("");
  const [result, setResult] = useState<{ words: Word[]; corrected: string; audio?: string } | null>(null);
  const rec = useRef<MediaRecorder | null>(null);
  const timer = useRef<ReturnType<typeof setInterval> | null>(null);
  const busy = step !== null;

  useEffect(() => () => {
    if (timer.current) clearInterval(timer.current);
  }, []);

  const reset = () => {
    setError("");
    setResult(null);
    setDone([]);
    setNote("");
  };

  const accept = async (blob: Blob, name: string) => {
    reset();
    try {
      const d = await durationOf(blob);
      if (d > MAX_S + 0.5) {
        setError(`That clip is ${d.toFixed(0)} seconds long. Please use ${MAX_S} seconds or less.`);
        return;
      }
      if (d < 1.5) {
        setError("That clip is very short. Please say at least one full sentence.");
        return;
      }
    } catch {
      setError("We couldn't read that file. Try a WAV, MP3 or M4A recording.");
      return;
    }
    setClip({ blob, url: URL.createObjectURL(blob), name });
  };

  const startRec = async () => {
    reset();
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const r = new MediaRecorder(stream);
      const parts: Blob[] = [];
      r.ondataavailable = (e) => parts.push(e.data);
      r.onstop = () => {
        stream.getTracks().forEach((t) => t.stop());
        if (timer.current) clearInterval(timer.current);
        setRecording(false);
        accept(new Blob(parts, { type: r.mimeType }), "recording");
      };
      r.start();
      rec.current = r;
      setRecording(true);
      setElapsed(0);
      const t0 = Date.now();
      timer.current = setInterval(() => {
        const s = (Date.now() - t0) / 1000;
        setElapsed(s);
        if (s >= MAX_S) r.stop();
      }, 200);
    } catch {
      setError("Microphone access was blocked. You can allow it in your browser, or upload a file instead.");
    }
  };

  const run = async () => {
    if (!clip || !consent) return;
    reset();
    if (!SPACE) {
      setError("The live demo is not connected yet. The samples above show finished results in the meantime.");
      return;
    }
    setStep("wake");
    setNote("Free servers sleep when nobody is using them. Waking up can take a minute or two.");
    try {
      const { Client, handle_file } = await import("@gradio/client");
      const app = await Client.connect(SPACE, {
        events: ["data", "status"],
        status_callback: (s) => {
          if (s.status === "sleeping" || s.status === "building" || s.status === "starting") {
            setNote("Waking the server up. This usually takes one to two minutes after a quiet spell.");
          }
        },
      });
      setDone(["wake"]);
      setStep("detect");
      setNote("");
      const job = app.submit("/run", [handle_file(clip.blob), consent]);
      // Never wait forever: give up after 6 minutes without finishing.
      let finished = false;
      let timedOut = false;
      const watchdog = setTimeout(() => {
        timedOut = true;
        job.cancel();
      }, 6 * 60 * 1000);
      for await (const ev of job) {
        if (timedOut) break;
        if (ev.type === "status" && ev.stage === "pending" && typeof ev.position === "number" && ev.position > 0) {
          setNote(`You are number ${ev.position + 1} in the queue.`);
        }
        if (ev.type === "status" && ev.stage === "error") throw new Error(typeof ev.message === "string" && ev.message ? ev.message : "The server reported an error.");
        if (ev.type !== "data") continue;
        const [u, audio] = ev.data as [Update, { url?: string } | null];
        if (u.stage === "error") throw new Error(u.message);
        const order: StepKey[] = ["wake", "detect", "transcribe", "correct", "revoice"];
        if (u.stage === "done") {
          finished = true;
          setDone(order);
          setStep(null);
          setNote(u.seconds ? `Finished in ${u.seconds.toFixed(0)} seconds.` : "");
        } else {
          const i = order.indexOf(u.stage as StepKey);
          setDone(order.slice(0, i));
          setStep(u.stage as StepKey);
          setNote("");
        }
        if (u.words || u.corrected || audio?.url) {
          setResult((r) => ({ words: u.words ?? r?.words ?? [], corrected: u.corrected ?? r?.corrected ?? "", audio: audio?.url ?? r?.audio }));
        }
        if (finished) break;
      }
      clearTimeout(watchdog);
      if (!finished) throw new Error(timedOut ? "It took too long." : "The connection closed early.");
    } catch (e) {
      setStep(null);
      const msg = e instanceof Error ? e.message : "";
      setError(
        msg && msg.length < 160
          ? `Something went wrong: ${msg} Please try again in a moment.`
          : "The demo server didn't respond. It may still be waking up. Please try again in a minute.",
      );
    }
  };

  return (
    <section id="demo" aria-labelledby="demo-title" className="border-t border-line py-24 sm:py-32">
      <div className="mx-auto max-w-6xl px-6">
        <SectionHead id="demo" kicker="Try it" title={<>Hear your own words, fluently</>}>
          Record or upload up to {MAX_S} seconds of your own speech. The demo finds the stutters, corrects the text and
          speaks it back in your voice.
        </SectionHead>

        <Reveal className="mt-14">
          <Card className="mx-auto grid max-w-4xl gap-10 p-6 sm:p-10 md:grid-cols-[1fr_1fr]">
            <div>
              <h3 className="text-[15px] font-semibold">1 · Your clip</h3>
              <div className="mt-4 flex flex-wrap gap-3">
                <button
                  type="button"
                  onClick={() => (recording ? rec.current?.stop() : startRec())}
                  disabled={busy}
                  className="rounded-full bg-fg px-5 py-2.5 text-[14px] text-bg transition-opacity disabled:opacity-40"
                >
                  {recording ? `Stop · ${elapsed.toFixed(0)} s` : "Record"}
                </button>
                <label className="cursor-pointer rounded-full border border-line px-5 py-2.5 text-[14px] has-[:focus-visible]:outline-2 has-[:focus-visible]:outline-accent">
                  Upload a file
                  <input
                    type="file"
                    accept="audio/*"
                    className="sr-only"
                    disabled={busy}
                    onChange={(e) => e.target.files?.[0] && accept(e.target.files[0], e.target.files[0].name)}
                  />
                </label>
              </div>
              {recording && (
                <p className="mt-3 text-[13px] text-muted" aria-live="polite">
                  Recording… it stops by itself at {MAX_S} seconds.
                </p>
              )}
              {clip && !recording && (
                <div className="mt-5">
                  <p className="mb-2 text-[13px] text-muted">Your clip ({clip.name})</p>
                  <audio controls src={clip.url} className="w-full" />
                </div>
              )}

              <h3 className="mt-9 text-[15px] font-semibold">2 · Consent</h3>
              <label className="mt-3 flex items-start gap-3 text-[14px] leading-relaxed">
                <input type="checkbox" checked={consent} onChange={(e) => setConsent(e.target.checked)} className="mt-1 h-4 w-4 accent-[var(--accent)]" />
                <span>
                  This is <strong>my own voice</strong>, and I agree to it being processed to make this one fluent
                  version. It is not stored.
                </span>
              </label>

              <button
                type="button"
                onClick={run}
                disabled={!clip || !consent || busy || recording}
                className="mt-8 w-full rounded-full bg-accent px-6 py-3.5 text-[15px] font-medium text-on-accent transition-opacity disabled:opacity-40"
              >
                {busy ? "Working…" : "Make it fluent"}
              </button>
              <p className="mt-4 text-[12.5px] leading-relaxed text-muted">
                Runs on free CPU hardware with XTTS-v2, because F5-TTS is too slow without a GPU. Expect one to three
                minutes for a 10-second clip. Text correction uses transparent rules, with no external AI service.
                Non-commercial research demo.
              </p>
            </div>

            <div aria-live="polite">
              <h3 className="text-[15px] font-semibold">3 · Result</h3>
              <ol className="mt-4 space-y-2.5">
                {STEPS.map(([k, label]) => {
                  const isDone = done.includes(k);
                  const active = step === k;
                  return (
                    <li key={k} className={`flex items-center gap-3 text-[14px] ${isDone || active ? "text-fg" : "text-muted"}`}>
                      <span
                        aria-hidden="true"
                        className={`grid h-5 w-5 place-items-center rounded-full border text-[11px] ${
                          isDone ? "border-accent bg-accent text-on-accent" : active ? "animate-pulse border-accent" : "border-line"
                        }`}
                      >
                        {isDone ? "✓" : ""}
                      </span>
                      {label}
                      <span className="sr-only">{isDone ? " (done)" : active ? " (in progress)" : ""}</span>
                    </li>
                  );
                })}
              </ol>
              {note && <p className="mt-4 text-[13px] text-muted">{note}</p>}
              {error && (
                <p role="alert" className="mt-5 rounded-xl border border-line bg-surface-2 p-4 text-[14px] leading-relaxed">
                  {error}
                </p>
              )}
              {result && (
                <div className="mt-6 space-y-4">
                  {result.words.length > 0 && (
                    <div>
                      <p className="text-[12px] text-muted">What we heard (removed words underlined)</p>
                      <p className="mt-1 text-[15px] leading-[1.75] text-muted">
                        {result.words.map((w, i) => (
                          <span key={i}>
                            {w.disfluent ? (
                              <span className="underline decoration-[#a87a3c] decoration-[1.5px] underline-offset-[5px] dark:decoration-[#d2a865]">
                                {w.text}
                                <span className="sr-only"> (stutter{w.kind ? `: ${w.kind}` : ""})</span>
                              </span>
                            ) : (
                              w.text
                            )}{" "}
                          </span>
                        ))}
                      </p>
                    </div>
                  )}
                  {result.corrected && (
                    <div>
                      <p className="text-[12px] text-muted">Corrected</p>
                      <p className="mt-1 text-[15px] leading-[1.75]">{result.corrected}</p>
                    </div>
                  )}
                  {result.audio && (
                    <div>
                      <p className="mb-2 text-[12px] text-accent">Fluent, in your voice</p>
                      <audio controls src={result.audio} className="w-full" />
                      <a href={result.audio} download="fluency-ai.wav" className="mt-2 inline-block text-[13px] underline underline-offset-4">
                        Download
                      </a>
                    </div>
                  )}
                </div>
              )}
            </div>
          </Card>
        </Reveal>
      </div>
    </section>
  );
}
