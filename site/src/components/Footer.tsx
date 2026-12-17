import { Wordmark } from "./Nav";

const LINKS = [
  ["GitHub", "https://github.com/anwesha78"],
  ["LinkedIn", "https://www.linkedin.com/in/anwesha-sahoo"],
  ["Email", "mailto:anwesha7020@gmail.com"],
] as const;

const STACK = ["WavLM", "Whisper", "F5-TTS", "Kokoro + Seed-VC", "XTTS-v2", "PyTorch", "Next.js", "Hugging Face Spaces"];

export function Footer() {
  return (
    <footer id="about" aria-labelledby="about-title" className="border-t border-line">
      <div className="mx-auto grid max-w-6xl gap-14 px-6 py-20 md:grid-cols-[1.3fr_1fr]">
        <div>
          <p className="text-[13px] uppercase tracking-[0.18em] text-muted">About</p>
          <h2 id="about-title" className="serif mt-5 text-[40px] leading-[1.05]">
            Anwesha Sahoo
          </h2>
          <p className="mt-4 max-w-md text-[15.5px] leading-relaxed text-muted">
            B.Tech CSE (AI &amp; Data Science), Jaypee University of Information Technology, 2027. Fluency AI is my
            final-year B.Tech project.
          </p>
          <ul className="mt-7 flex flex-wrap gap-3">
            {LINKS.map(([t, href]) => (
              <li key={t}>
                <a
                  href={href}
                  {...(href.startsWith("http") ? { target: "_blank", rel: "noopener noreferrer" } : {})}
                  className="inline-block rounded-full border border-line px-4 py-2 text-[14px] transition-colors hover:border-fg/40"
                >
                  {t}
                  {href.startsWith("http") && <span className="sr-only"> (opens in a new tab)</span>}
                </a>
              </li>
            ))}
          </ul>
        </div>
        <div>
          <h3 className="text-[13px] uppercase tracking-[0.18em] text-muted">Built with</h3>
          <ul className="mt-5 flex flex-wrap gap-2">
            {STACK.map((s) => (
              <li key={s} className="rounded-full bg-surface-2 px-3 py-1.5 text-[13px]">
                {s}
              </li>
            ))}
          </ul>
          <p className="mt-8 text-[13px] leading-relaxed text-muted">
            Audio samples: LibriStutter (Kourkounakis et al.), derived from LibriSpeech, CC BY-NC 4.0. Stutter
            detector trained on SEP-28k.
          </p>
        </div>
      </div>
      <div className="border-t border-line">
        <div className="mx-auto flex max-w-6xl flex-wrap items-center justify-between gap-4 px-6 py-7 text-[13px] text-muted">
          <Wordmark />
          <span>© 2026 Anwesha Sahoo · Non-commercial research project</span>
        </div>
      </div>
    </footer>
  );
}
