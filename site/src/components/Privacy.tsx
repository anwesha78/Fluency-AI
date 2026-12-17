import { Reveal, SectionHead } from "./ui";

const POINTS = [
  ["Processed, then discarded", "Audio you send to the demo is used once, to make your fluent version. It is not saved, logged or shared, and the server deletes its temporary copy within ten minutes."],
  ["Only your own voice", "Voice cloning is powerful. The demo asks you to confirm the recording is your own voice, limits clips to 20 seconds, and clones only the voice in that clip."],
  ["No third-party AI services", "The live demo corrects text with transparent rules on the same server. No transcript or audio is sent to an outside AI provider."],
  ["Public data only on this site", "Every sample here comes from LibriStutter, a public research dataset built from LibriSpeech audiobooks (CC BY-NC 4.0). No private recordings are published."],
  ["A tool, not a cure", "Stuttering is a natural way of speaking, not something to hide. Fluency AI is offered as an optional aid, for example for voice messages or practice, and never as a judgement."],
  ["Non-commercial", "This is a student research project. The demo uses XTTS-v2 under its non-commercial licence."],
] as const;

export function Privacy() {
  return (
    <section id="privacy" aria-labelledby="privacy-title" className="border-t border-line py-24 sm:py-32">
      <div className="mx-auto max-w-6xl px-6">
        <SectionHead id="privacy" kicker="Privacy & ethics" title={<>Your voice stays yours</>} />
        <Reveal>
          <ul className="mx-auto mt-16 grid max-w-5xl gap-x-12 gap-y-10 sm:grid-cols-2 lg:grid-cols-3">
            {POINTS.map(([t, body]) => (
              <li key={t} className="border-t border-line pt-6">
                <h3 className="text-[16px] font-semibold">{t}</h3>
                <p className="mt-2 text-[14.5px] leading-relaxed text-muted">{body}</p>
              </li>
            ))}
          </ul>
        </Reveal>
      </div>
    </section>
  );
}
