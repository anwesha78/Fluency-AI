---
title: Fluency AI demo
emoji: 🗣️
colorFrom: green
colorTo: gray
sdk: gradio
sdk_version: 5.50.0
app_file: app.py
pinned: false
license: other
short_description: Stuttered speech to fluent speech in the same voice
---

# Fluency AI: live demo backend

Backend for the live demo on the Fluency AI website. It finds the stutters in a short recording, corrects the
transcript with transparent rules, and speaks the corrected text in the voice of that same recording.

- **Pipeline:** Silero VAD → Whisper-small → fine-tuned WavLM stutter detector (int8 ONNX) → rules corrector → XTTS-v2.
- **Hardware:** free CPU. XTTS-v2 is used because F5-TTS is too slow without a GPU. Expect about a minute for a 10-second clip.
- **Privacy:** audio is processed once and not stored; Gradio's temporary files are deleted within 10 minutes. No external AI service is called.
- **Use:** only with your own voice. Clips are limited to 20 seconds.
- **Licences:** XTTS-v2 under the Coqui Public Model License (non-commercial). Detector trained on SEP-28k.

Source: https://github.com/anwesha78/Fluency-AI (branch `upgrade`, `space/`).
