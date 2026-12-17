// Samples gallery. Public LibriStutter recordings only (CC BY-NC 4.0, derived from LibriSpeech).
// Stutter positions and types come from the dataset's annotation files; the surface text of each
// stutter is what Whisper heard. Where Whisper did not write the repeat down, it is shown as a
// bracketed note. The corrected text is exactly what the pipeline produced (rules corrector).
// The eight listening-test speakers are excluded while the test is live.

export type Kind = "repetition" | "prolongation" | "block";
export type Token = string | { t: string; kind: Kind; note: string };

export type Sample = {
  id: string;
  speaker: string;
  tags: string[];
  input: Token[];
  hard?: { title: string; body: string };
};

export const SAMPLES: Sample[] = [
  {
    id: "6925-80680-0013",
    speaker: "Speaker 1 · male",
    tags: ["Sound repetition", "Phrase repetition"],
    input: [
      "Years passed without a sign from the king. His wife might have been ",
      { t: "dead, dead,", kind: "repetition", note: "sound repetition" },
      " dead for all he seemed to care, though the queen still lived with ",
      { t: "[repeated phrase]", kind: "repetition", note: "phrase repetition, 1.3 s" },
      " the farmer, and the little prince had by this time grown up into a strong, handsome, and healthy youth. Out in the forest they seemed far from the world.",
    ],
  },
  {
    id: "7517-100429-0013",
    speaker: "Speaker 2 · female",
    tags: ["Word repetition", "Sound repetition"],
    input: [
      { t: "[repeated word]", kind: "repetition", note: "word repetition, 1.5 s" },
      " I am one of those who cannot write letters in another ",
      { t: "man's-", kind: "repetition", note: "word repetition" },
      " man's house, and when my pipe is well alight, I say to Miss Robinson, or whoever it ",
      { t: "may- may-", kind: "repetition", note: "sound repetition" },
      " may be, let's go and look at the pond.",
    ],
  },
  {
    id: "6000-55211-0006",
    speaker: "Speaker 3 · female",
    tags: ["Phrase repetition", "Word repetition", "Prolongation"],
    input: [
      "Why, how funny! Well, ",
      { t: "I'll come, I'll come,", kind: "repetition", note: "phrase repetition" },
      " I'll come, at eleven, you say, at Park Street? Yes, ",
      { t: "and-", kind: "repetition", note: "word repetition" },
      " and thank you, my dear. I tried to get Kate to go too, but she wouldn't. By the way, I'm going to bring ",
      { t: "you", kind: "prolongation", note: "prolongation" },
      " home to luncheon. Kate leaves this afternoon, you know.",
    ],
  },
  {
    id: "4830-25898-0013",
    speaker: "Speaker 4 · male",
    tags: ["Prolongation", "Word repetition", "Phrase repetition"],
    input: [
      "The words had hardly left her beak when a shadow ",
      { t: "above", kind: "prolongation", note: "prolongation" },
      " made her look up, give ",
      { t: "one-", kind: "repetition", note: "word repetition" },
      " one loud croak of alarm, and then scuttle away ",
      { t: "as fast as legs- as fast as legs-", kind: "repetition", note: "phrase repetition" },
      " as fast as legs and wings could carry her. Little Speckle, remembering the advice,",
    ],
  },
  {
    // Hard case: two 2 s silent blocks (room tone from the same recording) inserted into a public clip,
    // then run through the same pipeline on a laptop (src/fluency/gallery.py `hard`).
    id: "1088-129236-0029",
    speaker: "Speaker 5 · female",
    tags: ["Silent block ×2", "Word repetition"],
    input: [
      "The like force has ",
      { t: "the- the-", kind: "repetition", note: "word repetition" },
      " the passion over all his ",
      { t: "[2 s silence]", kind: "block", note: "silent block, 2 seconds" },
      " nature. It expands the sentiment. It makes the clown ",
      { t: "[2 s silence]", kind: "block", note: "silent block, 2 seconds" },
      " gentle, and gives the coward heart.",
    ],
    hard: {
      title: "Hard case: silent blocks",
      body:
        "We inserted two 2-second silent blocks, a kind of stutter where the speaker is stuck and no sound comes out. " +
        "The detector flagged none of either silence: it was trained on blocks you can hear, and pure silence looks like a pause. " +
        "Whisper also wrote a stray “na-” at the first block, which the rules turned into “name.”, so every clone says “name. nature.” " +
        "The repetition was still removed. Silent blocks are this system's clearest weakness.",
    },
  },
];

export const SYSTEMS = [
  { key: "B1_f5", label: "F5-TTS", short: "F5-TTS" },
  { key: "A_seedvc", label: "Kokoro + Seed-VC", short: "Seed-VC" },
  { key: "B2_xtts", label: "XTTS-v2", short: "XTTS-v2" },
] as const;
