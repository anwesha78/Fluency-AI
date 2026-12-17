import data from "@/content/results.json";
import { Reveal } from "./ui";
import { HairStrokes } from "./waves";

const d = data;
const input = d.stage2.input.disfluent_share[0];
const f5 = d.stage2.B1_f5.disfluent_share[0];

const STATS = [
  {
    value: `${d.reduction_pct}%`,
    label: "less stuttered speech",
    note: `Share of speech flagged as stuttered: ${input}% → ${f5}%, on ${d.n_speakers} unseen speakers`,
  },
  {
    value: d.stage2.B1_f5.secs_clean[0].toFixed(3),
    label: "voice match to the real speaker",
    note: `Speaker similarity; a real recording of the same speaker scores ${d.ceiling.toFixed(3)}`,
  },
  {
    value: `${d.stage1.llm[0]}%`,
    label: "word error rate",
    note: `Corrected transcript, vs ${d.stage1.whisper[0]}% with Whisper alone`,
  },
];

export function Hero() {
  return (
    <section id="top" aria-labelledby="hero-title">
      <div className="mx-auto max-w-6xl px-6 pb-24 pt-14 text-center sm:pt-24">
        <Reveal>
          <p className="text-[13px] uppercase tracking-[0.18em] text-muted">Assistive speech research</p>
          <h1 id="hero-title" className="serif mx-auto mt-7 max-w-4xl text-[56px] leading-[0.98] tracking-[-0.015em] sm:text-[88px] lg:text-[104px]">
            Speak freely.
            <br />
            <em className="text-accent">Sound like yourself.</em>
          </h1>
          <p className="mx-auto mt-8 max-w-xl text-[18px] leading-[1.65] text-muted">
            Fluency AI listens to a recording, gently removes repetitions, held sounds and pauses, and speaks the words
            again in the speaker&rsquo;s own voice.
          </p>
          <div className="mt-10 flex flex-wrap items-center justify-center gap-x-8 gap-y-4">
            <a href="#demo" className="rounded-full bg-fg px-7 py-3.5 text-[15px] text-bg transition-opacity hover:opacity-90">
              Try the demo
            </a>
            <a href="#results" className="text-[15px] underline-offset-[6px] hover:underline">
              See the research &rarr;
            </a>
          </div>
        </Reveal>

        <Reveal delay={0.3} className="mt-20 sm:mt-24">
          <figure>
            <HairStrokes accent="var(--accent)" className="h-24 w-full sm:h-28" />
            <figcaption className="mt-5 flex justify-between border-t border-line pt-4 text-[13px] text-muted">
              <span>Stuttered recording</span>
              <span className="text-accent">Fluent, in the same voice</span>
              <span className="sr-only">
                Illustration: a waveform with repeated bursts, a held sound and a silent pause becomes an even, fluent
                waveform.
              </span>
            </figcaption>
          </figure>
        </Reveal>

        <Reveal delay={0.45}>
          <ul className="mt-16 grid gap-5 text-left sm:grid-cols-3">
            {STATS.map((s) => (
              <li key={s.label} className="rounded-[20px] border border-line bg-surface p-7 shadow-soft">
                <span aria-hidden="true" className="block h-[2px] w-7 rounded-full bg-accent" />
                <p className="tabular mt-6 text-[48px] font-semibold leading-none tracking-[-0.03em] sm:text-[52px]">{s.value}</p>
                <p className="mt-4 text-[15px] font-semibold">{s.label}</p>
                <p className="mt-1.5 text-[13.5px] leading-relaxed text-muted">{s.note}</p>
              </li>
            ))}
          </ul>
          <p className="mt-7 text-[13px] text-muted">
            Evaluated on public LibriStutter speakers · full methods and limitations{" "}
            <a href="#results" className="underline underline-offset-4">
              below
            </a>
            .
          </p>
        </Reveal>
      </div>
    </section>
  );
}
