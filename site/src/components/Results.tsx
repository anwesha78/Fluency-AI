import data from "@/content/results.json";
import { Card, Reveal, SectionHead } from "./ui";

const d = data;
const ci = (v: number[], dp = 1, unit = "") => (
  <span className="text-muted">
    {" "}
    [{v[1].toFixed(dp)}–{v[2].toFixed(dp)}
    {unit}]
  </span>
);

function Stage1() {
  const rows = [
    ["Whisper alone", d.stage1.whisper, false],
    ["+ rules corrector (used in the demo)", d.stage1.rules, false],
    ["+ LLM corrector, deletions only", d.stage1.llm, true],
  ] as const;
  const max = 12;
  return (
    <Card className="p-7 sm:p-9">
      <h3 className="serif text-[28px]">Text correction</h3>
      <p className="mt-2 text-[14px] text-muted">Word error rate on {d.n_speakers} held-out speakers. Lower is better.</p>
      <ul className="mt-7 space-y-5">
        {rows.map(([label, v, best]) => (
          <li key={label}>
            <div className="flex items-baseline justify-between gap-4 text-[14px]">
              <span>{label}</span>
              <span className={`tabular ${best ? "font-semibold" : ""}`}>
                {v[0].toFixed(1)}%{ci(v)}
              </span>
            </div>
            <div className="mt-2 h-[3px] rounded-full bg-surface-2">
              <div className={`h-full rounded-full ${best ? "bg-accent" : "bg-muted/50"}`} style={{ width: `${(v[0] / max) * 100}%` }} />
            </div>
          </li>
        ))}
      </ul>
    </Card>
  );
}

function Detector() {
  const [f1, lo, hi] = d.detector.macro_f1;
  return (
    <Card className="flex flex-col p-7 sm:p-9">
      <h3 className="serif text-[28px]">Stutter detection</h3>
      <p className="mt-2 text-[14px] text-muted">Fine-tuned WavLM on the SEP-28k test set: macro F1 over six classes (five stutter types and fluent speech).</p>
      <p className="tabular mt-8 text-[52px] font-semibold leading-none tracking-[-0.03em]">{f1.toFixed(1)}%</p>
      <p className="mt-3 text-[14px] text-muted">
        95% CI {lo}–{hi}. The reproduced published baseline scores {d.detector.baseline.toFixed(1)}%.
      </p>
    </Card>
  );
}

function Stage2() {
  const s = d.stage2;
  const rows = [
    { name: "F5-TTS", note: "default", r: s.B1_f5 },
    { name: "Kokoro + Seed-VC", note: "", r: s.A_seedvc },
    { name: "XTTS-v2", note: "used in the live demo", r: s.B2_xtts },
  ];
  const best = {
    secs: Math.max(...rows.map((x) => x.r.secs_clean[0])),
    utmos: Math.max(...rows.map((x) => x.r.utmos[0])),
    wer: Math.min(...rows.map((x) => x.r.wer_vs_intended[0])),
  };
  const B = (on: boolean, txt: string) => <span className={on ? "font-semibold" : ""}>{txt}</span>;
  return (
    <Card className="p-7 sm:p-9 lg:col-span-2">
      <h3 className="serif text-[28px]">Speech in the speaker&rsquo;s own voice</h3>
      <p className="mt-2 text-[14px] text-muted">
        {d.n_items} recordings from {d.n_speakers} held-out LibriStutter speakers. Best clone value in bold.
      </p>
      <div className="mt-7 overflow-x-auto" tabIndex={0} role="region" aria-label="Voice cloning results table (scrolls sideways on small screens)">
        <table className="tabular w-full min-w-[640px] text-left text-[14px]">
          <caption className="sr-only">Voice cloning results per system</caption>
          <thead className="text-[12px] text-muted">
            <tr className="border-b border-line">
              <th scope="col" className="py-3 pr-4 font-normal">System</th>
              <th scope="col" className="py-3 pr-4 font-normal">Voice match ↑</th>
              <th scope="col" className="py-3 pr-4 font-normal">Naturalness (1–5) ↑</th>
              <th scope="col" className="py-3 pr-4 font-normal">Word errors ↓</th>
              <th scope="col" className="py-3 pr-4 font-normal">Stuttered speech ↓</th>
              <th scope="col" className="py-3 font-normal">Speed (T4)</th>
            </tr>
          </thead>
          <tbody>
            {rows.map(({ name, note, r }) => (
              <tr key={name} className="border-b border-line">
                <th scope="row" className="py-4 pr-4 font-medium">
                  {name}
                  {note && <span className="block text-[12px] font-normal text-muted">{note}</span>}
                </th>
                <td className="py-4 pr-4">{B(r.secs_clean[0] === best.secs, r.secs_clean[0].toFixed(3))}</td>
                <td className="py-4 pr-4">{B(r.utmos[0] === best.utmos, r.utmos[0].toFixed(2))}</td>
                <td className="py-4 pr-4">{B(r.wer_vs_intended[0] === best.wer, `${r.wer_vs_intended[0].toFixed(1)}%`)}</td>
                <td className="py-4 pr-4">{r.disfluent_share[0].toFixed(1)}%</td>
                <td className="py-4">{(1 / (r.rtf?.[0] ?? 1)).toFixed(1)}× faster than real time</td>
              </tr>
            ))}
            <tr className="text-muted">
              <th scope="row" className="py-4 pr-4 font-normal">Stuttered input</th>
              <td className="py-4 pr-4">—</td>
              <td className="py-4 pr-4">{s.input.utmos[0].toFixed(2)}</td>
              <td className="py-4 pr-4">{s.input.wer_vs_intended[0].toFixed(1)}%</td>
              <td className="py-4 pr-4">{s.input.disfluent_share[0].toFixed(1)}%</td>
              <td className="py-4">—</td>
            </tr>
            <tr className="text-muted">
              <th scope="row" className="py-4 pr-4 font-normal">Real fluent recording</th>
              <td className="py-4 pr-4">{d.ceiling.toFixed(3)}*</td>
              <td className="py-4 pr-4">{s.clean.utmos[0].toFixed(2)}</td>
              <td className="py-4 pr-4">{s.clean.wer_vs_intended[0].toFixed(1)}%</td>
              <td className="py-4 pr-4">{s.clean.disfluent_share[0].toFixed(1)}%</td>
              <td className="py-4">—</td>
            </tr>
          </tbody>
        </table>
      </div>
      <p className="mt-5 text-[12.5px] leading-relaxed text-muted">
        Voice match is ECAPA speaker-embedding similarity to the real speech. *The best a perfect clone could reach:
        another real recording of the same speaker. Naturalness is UTMOS, an automatic estimate. Word errors are
        measured by a separate, larger Whisper model. Stuttered speech is the share of audio our detector flags.
      </p>
    </Card>
  );
}

function Listening() {
  return (
    <Card className="grid gap-6 p-7 sm:p-9 lg:col-span-2 lg:grid-cols-[1fr_1.4fr] lg:items-center">
      <div>
      <h3 className="serif text-[28px]">Human listening test</h3>
      <p className="mt-2 text-[14px] text-muted">Naturalness and voice similarity rated by people, plus A/B preference.</p>
      </div>
      <div>
      <p className="inline-flex w-fit items-center gap-2 rounded-full border border-line px-3.5 py-1.5 text-[13px]">
        <span className="h-1.5 w-1.5 rounded-full bg-accent" aria-hidden="true" />
        Pending
      </p>
      <p className="mt-4 text-[14px] leading-relaxed text-muted">
        Volunteers are rating anonymised clips now. Results, including the author&rsquo;s own ratings marked separately,
        will appear here when everyone has finished.
      </p>
      </div>
    </Card>
  );
}

const LIMITS = [
  ["Silent blocks are mostly missed", `When a speaker is stuck in silence, the detector flags only about ${d.block_recall}% of it, and Whisper may write stray words into the gap. Word errors rise from ${d.block_wer[0]}% to ${d.block_wer[1]}% with 2-second blocks.`],
  ["Loud background voices break it", `With other people talking as loudly as the speaker (0 dB), Whisper transcribes them instead: ${d.babble0_wer}% word error rate. Quieter chatter (10 dB below the speaker) roughly doubles word errors.`],
  ["Not real time", `About ${d.latency_t4.A}–${d.latency_t4.B1_f5} seconds of processing for a 15-second recording on a T4 GPU, and slower on a laptop. It suits "record, then listen", not live conversation.`],
  ["Needs some fluent speech", "Cloning needs a few seconds of fluent speech from the same person. With only 5 seconds of audio, a usable reference was found for just 14 of 33 speakers."],
  ["Tested on synthetic stutters", "LibriStutter adds stutters to audiobook recordings. Real stuttered speech, real microphones and non-native accents still need testing."],
] as const;

export function Results() {
  return (
    <section id="results" aria-labelledby="results-title" className="border-t border-line py-24 sm:py-32">
      <div className="mx-auto max-w-6xl px-6">
        <SectionHead id="results" kicker="Research" title={<>Measured, not assumed</>}>
          Every number comes from held-out speakers that were never used for tuning, with 95% confidence intervals.
          Methods, code and failures are open on GitHub.
        </SectionHead>
        <Reveal className="mt-16 grid grid-cols-1 gap-6 lg:grid-cols-2">
          <Stage1 />
          <Detector />
          <Stage2 />
          <Listening />
          <Card className="p-7 sm:p-9 lg:col-span-2">
            <h3 className="serif text-[28px]">Where it struggles</h3>
            <ul className="mt-7 grid gap-x-10 gap-y-7 sm:grid-cols-2 lg:grid-cols-3">
              {LIMITS.map(([t, body]) => (
                <li key={t}>
                  <p className="text-[15px] font-semibold">{t}</p>
                  <p className="mt-1 text-[14px] leading-relaxed text-muted">{body}</p>
                </li>
              ))}
            </ul>
          </Card>
        </Reveal>
      </div>
    </section>
  );
}
