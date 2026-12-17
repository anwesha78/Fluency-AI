import { Fade } from "@/components/variants/Fade";
import { HairLine } from "@/components/variants/waves";

// Variant C: soft, warm, human. Rounded ivory panel, one continuous hairline, sage accent.
const C = { bg: "#F8F6F1", panel: "#F1ECE3", ink: "#141414", grey: "#66625B", line: "#E3DDD2", accent: "#4D6A55" };

const promises = [
  ["Your voice, not a stock one", "The fluent version is spoken in the voice from your own recording.", "M4 12c2-5 4-5 6 0s4 5 6 0 2-3 4-2"],
  ["Nothing kept", "Demo audio is processed and then discarded. It is never stored.", "M12 3l7 3v5c0 4.5-3 8-7 10-4-2-7-5.5-7-10V6z"],
  ["Measured honestly", "Every number, method and known failure is published openly.", "M5 19V9m7 10V5m7 14v-7"],
] as const;

export default function VariantC() {
  return (
    <div style={{ background: C.bg, color: C.ink }} className="min-h-screen">
      <header className="mx-auto flex max-w-6xl items-center justify-between px-6 py-7">
        <a href="#" className="text-[22px] italic" style={{ fontFamily: "var(--font-fraunces)", fontVariationSettings: '"SOFT" 100' }}>
          Fluency
        </a>
        <nav className="hidden items-center gap-9 text-[14px] md:flex" style={{ color: C.grey }}>
          <a href="#">Listen</a>
          <a href="#">How it works</a>
          <a href="#">Try it</a>
          <a href="#">Research</a>
          <a href="#">Privacy</a>
        </nav>
        <a href="#" className="rounded-full px-4 py-2 text-[14px] text-white" style={{ background: C.accent }}>
          Try the demo
        </a>
      </header>

      <main className="mx-auto max-w-6xl px-4 pb-20 sm:px-6">
        <Fade>
          <section className="rounded-[36px] px-6 pb-14 pt-16 sm:px-14 sm:pb-16 sm:pt-24" style={{ background: C.panel }}>
            <h1
              className="max-w-3xl text-[50px] font-[340] leading-[1.02] tracking-[-0.02em] sm:text-[76px]"
              style={{ fontFamily: "var(--font-fraunces)", fontVariationSettings: '"SOFT" 100, "opsz" 144' }}
            >
              Every word,
              <br />
              <em style={{ color: C.accent }}>in your own voice.</em>
            </h1>
            <p className="mt-7 max-w-lg text-[18px] leading-[1.7]" style={{ color: C.grey }}>
              For people who stutter, and everyone who listens. Fluency turns a halting recording into calm, fluent speech
              that still sounds like you.
            </p>
            <div className="mt-10 flex flex-wrap items-center gap-x-7 gap-y-4">
              <a href="#" className="rounded-full px-7 py-3.5 text-[15px] text-white" style={{ background: C.ink }}>
                Listen to examples
              </a>
              <a href="#" className="text-[15px] underline decoration-1 underline-offset-[6px]" style={{ textDecorationColor: C.line }}>
                Try the demo
              </a>
            </div>

            <Fade delay={0.4} className="mt-16 sm:mt-20">
              <HairLine accent={C.accent} className="h-20 w-full sm:h-24" />
              <div className="mt-4 flex justify-between text-[13px]" style={{ color: C.grey }}>
                <span>As recorded</span>
                <span style={{ color: C.accent }}>As you meant it</span>
              </div>
            </Fade>
          </section>
        </Fade>

        <Fade delay={0.6}>
          <ul className="mt-6 grid gap-6 px-2 sm:grid-cols-3 sm:px-6">
            {promises.map(([t, d, icon]) => (
              <li key={t} className="flex gap-4 py-4">
                <svg viewBox="0 0 24 24" className="mt-0.5 h-6 w-6 shrink-0" fill="none" stroke={C.accent} strokeWidth="1.2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                  <path d={icon} />
                </svg>
                <div>
                  <p className="text-[15px] font-medium">{t}</p>
                  <p className="mt-1.5 text-[14px] leading-relaxed" style={{ color: C.grey }}>
                    {d}
                  </p>
                </div>
              </li>
            ))}
          </ul>
        </Fade>
      </main>
    </div>
  );
}
