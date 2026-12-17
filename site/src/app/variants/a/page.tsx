import { Fade } from "@/components/variants/Fade";
import { HairStrokes } from "@/components/variants/waves";

// Variant A: serif editorial. Centred, magazine-like, deep teal accent.
const C = { bg: "#FAF9F6", ink: "#111111", grey: "#64625D", line: "#E6E3DC", accent: "#1F5752" };

export default function VariantA() {
  return (
    <div style={{ background: C.bg, color: C.ink }} className="min-h-screen">
      <header className="mx-auto flex max-w-6xl items-center justify-between px-6 py-7">
        <a href="#" className="text-[26px] leading-none" style={{ fontFamily: "var(--font-instrument)" }}>
          Fluency<span style={{ color: C.accent }}>.</span>
        </a>
        <nav className="hidden items-center gap-9 text-[14px] md:flex" style={{ color: C.grey }}>
          <a href="#">Samples</a>
          <a href="#">How it works</a>
          <a href="#">Demo</a>
          <a href="#">Research</a>
          <a href="#">Privacy</a>
        </nav>
        <a href="#" className="rounded-full border px-4 py-2 text-[14px]" style={{ borderColor: C.line }}>
          Try the demo
        </a>
      </header>

      <main className="mx-auto max-w-6xl px-6 pb-24 pt-12 text-center sm:pt-20">
        <Fade>
          <p className="text-[13px] tracking-[0.18em] uppercase" style={{ color: C.grey }}>
            Assistive speech research
          </p>
          <h1
            className="mx-auto mt-7 max-w-4xl text-[56px] leading-[0.98] tracking-[-0.015em] sm:text-[88px] lg:text-[104px]"
            style={{ fontFamily: "var(--font-instrument)" }}
          >
            Speak freely.
            <br />
            <em style={{ color: C.accent }}>Sound like yourself.</em>
          </h1>
          <p className="mx-auto mt-8 max-w-xl text-[18px] leading-[1.65]" style={{ color: C.grey }}>
            Fluency listens to a recording, gently removes repetitions, held sounds and pauses, and speaks the words again
            in the speaker&rsquo;s own voice.
          </p>
          <div className="mt-10 flex flex-wrap items-center justify-center gap-x-8 gap-y-4">
            <a href="#" className="rounded-full px-7 py-3.5 text-[15px] text-white" style={{ background: C.ink }}>
              Try the demo
            </a>
            <a href="#" className="text-[15px] underline-offset-[6px] hover:underline" style={{ color: C.ink }}>
              See the research &rarr;
            </a>
          </div>
        </Fade>

        <Fade delay={0.35} className="mt-20 sm:mt-24">
          <HairStrokes accent={C.accent} className="h-24 w-full sm:h-28" />
          <div className="mt-5 flex justify-between border-t pt-4 text-[13px]" style={{ borderColor: C.line, color: C.grey }}>
            <span>Stuttered recording</span>
            <span style={{ color: C.accent }}>Fluent, in the same voice</span>
          </div>
        </Fade>

        <Fade delay={0.6}>
          <dl className="mx-auto mt-16 grid max-w-3xl grid-cols-3 divide-x" style={{ borderColor: C.line }}>
            {[
              ["19% → 1%", "of speech flagged as stuttered"],
              ["0.75", "voice similarity, of 0.80 possible"],
              ["5.7%", "word error rate"],
            ].map(([v, l]) => (
              <div key={l} className="px-3 sm:px-6" style={{ borderColor: C.line }}>
                <dd className="text-[30px] leading-none sm:text-[40px]" style={{ fontFamily: "var(--font-instrument)" }}>
                  {v}
                </dd>
                <dt className="mt-3 text-[12px] leading-snug sm:text-[13px]" style={{ color: C.grey }}>
                  {l}
                </dt>
              </div>
            ))}
          </dl>
        </Fade>
      </main>
    </div>
  );
}
