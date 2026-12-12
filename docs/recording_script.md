# Recording script (your own voice)

Read this once before recording. Your recordings stay on your Mac in `data/my_voice/`.
That folder is git-ignored, and they are never uploaded to Kaggle, Groq or anywhere else.

## Setup

- A quiet room: no fan, AC, music or TV. Close the door. Soft furnishings help.
- The MacBook's built-in mic is fine. Sit about 30–40 cm away and keep that distance.
- Speak at your normal volume and pace. Don't perform; this is meant to sound like you.
- Leave about 1 s of silence at the start and end of each take.
- Run `python -m fluency.my_voice record`. It prompts each item: press Enter to start and
  Enter to stop, then listen back and keep or redo it. You can redo any single item later
  with `--only B03`.
- If you'd rather record on your phone, save the files and use `python -m fluency.my_voice import`.

## Part A: fluent reading (about 1.5–2 min, one take)

Read naturally. Small slips are fine; just carry on, as you would in conversation.

Every morning, the old harbour town wakes up slowly. Fishing boats drift back past the lighthouse while gulls argue over scraps on the pier. By seven o'clock the bakery on the corner has already sold its first batch of warm bread, and the smell of coffee follows people down the narrow street.

My friend Priya runs a small bookshop near the station. She says that the best customers are the ones who arrive with no plan at all. They wander between the shelves, pick up a novel about mountains or a guide to growing tomatoes, and leave an hour later with three books they never expected to buy.

Last summer we took a train along the coast to a village famous for its cliffs. The journey took just over four hours. We watched fields of yellow mustard give way to rocky hills, then to a sudden wide view of the sea. When we finally arrived, the wind was so strong that we could barely hear each other speak.

That evening we sat outside a tiny restaurant and ordered grilled fish, rice with lemon, and a sweet made from jaggery and coconut. The owner told us that his grandfather had built the place with his own hands in nineteen fifty-two. Above the door he had carved a single word: welcome.

Technology changes quickly, but some things stay the same. People still want to be heard clearly, to share a joke, to ask a question without fear of being judged. Good speech technology should make that easier for everyone, whatever their accent and however they speak.

## Part B: ten sentences with deliberate stutters

Say exactly what is written, stutters included. Markup:

- `w- w- w-`: repeat the first sound before saying the word.
- `my my my`, `can you, can you`: repeat the whole word or phrase.
- `um`, `uh`: say the filler.
- `Ssssss`, `llllll`: stretch that sound for about 1 s.
- `[block]`: hold the next sound silently, with lips or tongue closed and tension but no
  sound, for about 1–2 s, then release into the word.

| # | Say | Intended (what the corrected output should say) | Stutter types |
|---|---|---|---|
| B01 | I w- w- w- want to book a t- t- ticket to Mumbai for Friday. | I want to book a ticket to Mumbai for Friday. | sound repetition |
| B02 | My my my brother is a doctor in in Delhi. | My brother is a doctor in Delhi. | word repetition |
| B03 | Can you, can you, can you send me the report by tonight? | Can you send me the report by tonight? | phrase repetition |
| B04 | So, um, the meeting is, uh, moved to half past three. | So the meeting is moved to half past three. | interjection |
| B05 | Ssssssometimes the bus is late, and the queue gets llllllong. | Sometimes the bus is late, and the queue gets long. | prolongation |
| B06 | [block] Please [block] bring your passport tomorrow. | Please bring your passport tomorrow. | block |
| B07 | The p- p- price of the, uh, the the laptop went up by twenty percent. | The price of the laptop went up by twenty percent. | sound + word repetition, interjection |
| B08 | I think [block] that we should, we should leave at s- s- seven. | I think that we should leave at seven. | block, phrase + sound repetition |
| B09 | Mmmmmaybe we can can meet near the library. | Maybe we can meet near the library. | prolongation, word repetition |
| B10 | Uh, d- d- do you know where the, um, the station is? | Do you know where the station is? | interjection, sound + word repetition |

## Part C: the same ten sentences, read fluently

Read each *intended* sentence above (C01 = B01's intended text, and so on) naturally,
with no stutters. This gives the evaluation a fluent recording of the same words in
your voice, for speaker similarity, F0 and speaking rate.

Total: about 4 minutes of speech, 21 takes.
