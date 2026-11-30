# PAW page template: voice + pictures (ComfyUI) + video

Turns a script (`scripts/<name>.txt`) into a natural voice with **VoiceStudio**, on GitHub Actions. Nothing to host.

**Make a voice:** add or edit `scripts/<name>.txt` and push, or open *Actions → Make the voice → Run workflow* and paste the text.
A few minutes later `out/<name>.wav` (and `out/<name>.json`, the sentences and pauses) appears in this repo and in the run's artifacts.
Blank lines in the script are paragraph breaks (a longer pause).

**Pictures (ComfyUI):** *Actions -> Make pictures (ComfyUI)*: one line per scene, e.g. `a crowded Mumbai street food stall at night, warm light`. ComfyUI runs on the free CPU runner (small model,
256-512px, a few minutes per picture) and can save the results into `refs/`, so the next voice run builds a video from them. The log prints seconds per step: that number tells us whether anything heavier
(like AI video) could ever fit a free runner. Pictures are AI-made, so label them as such; supplied reference images are safer for anything factual.

**Video:** put reference images in `refs/` and the same run also makes `out/<name>.mp4` (vertical 1080x1920): the images move gently, one per sentence in order,
with captions and the voice. Only your images are shown, nothing is invented. Try it locally with `python tools/render.py --help`.

Two engines (pick when you press *Run workflow*; a plain push uses `edge`):
* **edge** (default): Microsoft's neural voices via the `edge-tts` package. Free, no key, ~a minute per run. Indian English voices:
  `en-IN-NeerjaNeural`, `en-IN-PrabhatNeural`. It is an unofficial route into Microsoft's service: no promise it keeps working from GitHub's servers.
* **voicestudio**: VoiceStudio's Docker image on the runner, spoken through its ElevenLabs-compatible API. Heavy: slow on a CPU-only runner.

`tools/speak.py` speaks each sentence and joins them with human pauses.

## Before you use it
* **This repo must be public to be free, so everything in it is public:** scripts, voices and audio. Use it for scripts you are happy to publish;
  do not put a client's private numbers in `scripts/` unless they have agreed.
* **Model licence.** VoiceStudio's code is AGPL-3.0, but its default OmniVoice weights are CC-BY-NC (non-commercial). Check the model licence
  (`docs/licensing/model-inventory.md` in the VoiceStudio repo) before using the voice in paid client work.
* **Not tested end to end yet.** `tools/speak.py` was tested against stand-ins for both engines. Run `scripts/hello.txt` once on GitHub to prove each
  (for VoiceStudio the first run also downloads the model; if it times out, run it again, the download is cached).
* Cloning a voice: only with the owner's permission.

## Real first (the order we use)
1. **A real recording** (a person's voice-over) -> `audio/` (name it `reel12_gu.m4a`, `_hi` or `_en` so Whisper knows the language) -> transcript to check -> video on the real audio.
2. **Real photos and footage** of the actual subject in `refs/`.
3. A neural reading of the script (`edge`) only when there is no recording.
4. ComfyUI pictures only for mood scenes where no real image exists: they can invent details (the first test invented a US flag on a phone). Check every picture.

Whisper reads Hindi well and Gujarati less well. Always read the transcript before the video goes out: names, numbers and short words are where it slips.
