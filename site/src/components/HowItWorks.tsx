import { Reveal, SectionHead } from "./ui";

const STEPS = [
  ["Detect", "A fine-tuned WavLM model listens in short windows and marks where speech is stuttered, and how."],
  ["Transcribe", "Whisper writes down what was said, word by word, with timestamps."],
  ["Correct", "Simple, transparent rules remove repeated words, fillers and false starts, keeping what the speaker meant."],
  ["Re-voice", "A voice-cloning model speaks the corrected words in the speaker's own voice, from a few seconds of their fluent speech."],
] as const;

export function HowItWorks() {
  return (
    <section id="how" aria-labelledby="how-title" className="border-t border-line py-24 sm:py-32">
      <div className="mx-auto max-w-6xl px-6">
        <SectionHead id="how" kicker="How it works" title={<>Four quiet steps</>}>
          Each step is a separate, measurable stage. If one goes wrong, you can see which.
        </SectionHead>
        <ol className="mt-16 grid gap-px overflow-hidden rounded-[22px] border border-line bg-line sm:grid-cols-2 lg:grid-cols-4">
          {STEPS.map(([title, text], i) => (
            <li key={title} className="bg-surface p-8">
              <Reveal delay={i * 0.12}>
                <span className="serif text-[52px] leading-none text-accent">{String(i + 1).padStart(2, "0")}</span>
                <h3 className="mt-6 text-[18px] font-semibold">{title}</h3>
                <p className="mt-2.5 text-[15px] leading-relaxed text-muted">{text}</p>
              </Reveal>
            </li>
          ))}
        </ol>
      </div>
    </section>
  );
}
