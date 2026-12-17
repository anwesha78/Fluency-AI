import { Fade } from "@/components/variants/Fade";
import { HairStrokes } from "@/components/variants/waves";

// Variant B: minimal product. Split layout, a quiet before/after "device" card, midnight-blue accent.
const C = { bg: "#FAF9F6", card: "#FFFFFF", ink: "#111111", grey: "#67655F", line: "#E7E4DD", accent: "#1F3354" };

function Play({ filled }: { filled?: boolean }) {
  return (
    <span
      className="grid h-10 w-10 shrink-0 place-items-center rounded-full border"
      style={filled ? { background: C.accent, borderColor: C.accent } : { borderColor: C.line }}
      aria-hidden="true"
    >
      <svg viewBox="0 0 12 12" className="ml-0.5 h-3 w-3">
        <path d="M3 1.8v8.4L10 6z" fill={filled ? "#fff" : C.ink} />
      </svg>
    </span>
  );
}

export default function VariantB() {
  return (
    <div style={{ background: C.bg, color: C.ink }} className="min-h-screen">
      <header className="border-b" style={{ borderColor: C.line }}>
        <div className="mx-auto flex max-w-6xl items-center justify-between px-6 py-5">
          <a href="#" className="flex items-center gap-2.5 text-[17px] font-medium tracking-tight">
            <svg viewBox="0 0 24 24" className="h-6 w-6" aria-hidden="true">
              <circle cx="12" cy="12" r="11.25" fill="none" stroke={C.ink} strokeWidth="1" />
              <path d="M6 12c1.5-4 3-4 4.5 0s3 4 4.5 0 3-4 3 0" fill="none" stroke={C.accent} strokeWidth="1.4" strokeLinecap="round" />
            </svg>
            Fluency
          </a>
          <nav className="hidden items-center gap-8 text-[14px] md:flex" style={{ color: C.grey }}>
            <a href="#">Samples</a>
            <a href="#">How it works</a>
            <a href="#">Demo</a>
            <a href="#">Research</a>
            <a href="#">Privacy</a>
          </nav>
          <a href="#" className="rounded-full px-4 py-2 text-[14px] text-white" style={{ background: C.ink }}>
            Try the demo
          </a>
        </div>
      </header>

      <main className="mx-auto grid max-w-6xl items-center gap-16 px-6 pb-24 pt-14 sm:pt-24 lg:grid-cols-[1fr_1.05fr]">
        <Fade>
          <h1
            className="text-[48px] font-[350] leading-[1.04] tracking-[-0.02em] sm:text-[64px] lg:text-[72px]"
            style={{ fontFamily: "var(--font-fraunces)", fontVariationSettings: '"opsz" 144' }}
          >
            Fluent speech,
            <br />
            in your own voice.
          </h1>
          <p className="mt-7 max-w-md text-[18px] leading-[1.65]" style={{ color: C.grey }}>
            Fluency removes stuttering from a recording and speaks the same words again, smoothly, in a voice that is
            still recognisably yours.
          </p>
          <div className="mt-10 flex flex-wrap items-center gap-x-7 gap-y-4">
            <a href="#" className="rounded-full px-7 py-3.5 text-[15px] text-white" style={{ background: C.accent }}>
              Try the demo
            </a>
            <a href="#" className="text-[15px]" style={{ color: C.ink }}>
              See the research <span style={{ color: C.grey }}>&rarr;</span>
            </a>
          </div>
          <p className="mt-12 max-w-md border-t pt-5 text-[13px] leading-relaxed" style={{ borderColor: C.line, color: C.grey }}>
            Evaluated on 33 public LibriStutter speakers. Results, methods and limitations are published in full.
          </p>
        </Fade>

        <Fade delay={0.3}>
          <figure
            className="rounded-[22px] border p-6 sm:p-8"
            style={{ background: C.card, borderColor: C.line, boxShadow: "0 1px 2px rgba(17,17,17,0.04), 0 24px 48px -28px rgba(17,17,17,0.18)" }}
          >
            <figcaption className="flex items-baseline justify-between text-[13px]" style={{ color: C.grey }}>
              <span>Example · public LibriStutter recording</span>
              <span>F5-TTS</span>
            </figcaption>

            <div className="mt-7 flex items-center gap-4">
              <Play />
              <div className="min-w-0 flex-1">
                <div className="mb-1.5 flex justify-between text-[12px]" style={{ color: C.grey }}>
                  <span>Before</span>
                  <span>0:14</span>
                </div>
                <HairStrokes accent={C.accent} part="stutter" height={60} gap={6} className="h-12 w-full" />
              </div>
            </div>

            <div className="mt-6 flex items-center gap-4">
              <Play filled />
              <div className="min-w-0 flex-1">
                <div className="mb-1.5 flex justify-between text-[12px]" style={{ color: C.grey }}>
                  <span style={{ color: C.accent }}>After · same voice</span>
                  <span>0:11</span>
                </div>
                <HairStrokes accent={C.accent} part="fluent" height={60} gap={6} className="h-12 w-full" />
              </div>
            </div>

            <div className="mt-8 rounded-2xl p-5 text-[15px] leading-[1.7]" style={{ background: "#F6F5F1" }}>
              <p style={{ color: C.grey }}>
                I{" "}
                <span className="underline decoration-dotted decoration-1 underline-offset-4">w&ndash; w&ndash;</span> want
                to <span className="underline decoration-dotted decoration-1 underline-offset-4">um</span>{" "}
                <span className="underline decoration-dotted decoration-1 underline-offset-4">s&ndash;sss</span>ay this
              </p>
              <p className="mt-1">I want to say this.</p>
            </div>
          </figure>
        </Fade>
      </main>
    </div>
  );
}
