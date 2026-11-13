# Syllable Pronunciation Tutor

Internship project: evaluate open-source, pre-trained speech models for detecting
syllable-level pronunciation mistakes, then build a small game that uses the best one
to help young children practise saying the parts of a word.

**Deliverables (by priority)**
1. Report on model findings → `report/`
2. Notes on using coding agents to speed up work → `agent_log.md`
3. A playable game → `game/`

## How it works (planned pipeline)

1. **Expected:** target word → phonemes (dictionary / G2P) → grouped into syllables
2. **Heard:** child's audio → phoneme recognition model → phonemes
3. **Compare:** align expected vs heard phonemes; flag syllables containing mismatches

## Setup

Requires [uv](https://docs.astral.sh/uv/). From the project root:

```bash
uv sync                                                   # create .venv and install deps
uv run python -m src.transcribe data/samples/banana.wav   # first run downloads ~1.2 GB model
```

## Folder structure

| Path | Contents |
|---|---|
| `data/raw/` | Downloaded datasets (e.g. speechocean762). Not committed to git. |
| `data/recordings/` | Our own recorded clips. Not committed to git. |
| `data/samples/` | Tiny synthetic clips (macOS `say`) for smoke tests |
| `src/audio.py` | Load audio as 16 kHz mono |
| `src/models/` | One wrapper per model, all implementing `PhonemeModel.transcribe()` |
| `src/transcribe.py` | CLI: print the phonemes a model hears in audio files |
| `data/words.txt` | The 49 target words |
| `data/word_syllables.csv` | Correct syllables for each word (made by `src/phonemes.py`) |
| `data/error_types.csv` | The 18 error types and priorities (made by `src/error_types.py`) |
| `data/recording_plan.csv` | What to record: 141 items per speaker (made by `src/recording_plan.py`) |
| `src/phonemes.py` | Word → correct sounds, split into syllables |
| `src/error_types.py` | Error type definitions, priorities, which 8 are tested |
| `src/recording_plan.py` | The planned mistakes for each word, checked for typos |
| `src/labels.py` | Shared code for writing `data/recordings/labels.csv` (the answer key) |
| `src/synthetic_voices.py` | Makes synthetic test clips with Mac voices (speakers `tts_*`, `source=tts`) |
| `src/nchlt.py` | Adds a fixed random sample (20 speakers × 10 single words) of the NCHLT SA English corpus to the labels as `source=nchlt` (all correct speech → measures false alarms). Corpus zip lives in `data/raw/nchlt/` |
| `src/analyse.py` | Breaks down a results file: scores by word length, most common false alarms |
| `src/checker.py` | Compares heard vs correct sounds: clean → line up → name error types (`uv run python -m src.checker` shows the rules) |
| `src/evaluate.py` | Scores a model against the labels: `uv run python -m src.evaluate --model vitouphy --source tts` (`--model all`, `--oracle`, `--strict` options) |
| `src/listening_check.py` | Spot-check synthetic clips by ear |
| `src/recorder/app.py` | Browser recorder: `uv run python -m src.recorder.app`, then open http://127.0.0.1:7860 |
| `notebooks/` | Exploration and charts |
| `results/` | Metrics tables and plots |
| `report/` | The findings report |
| `game/` | The game |

## Models under evaluation

Short names are used with `--model` in `src.evaluate` / `src.transcribe` (registry: `src/models/__init__.py`).

- [x] `lv60` – `facebook/wav2vec2-lv-60-espeak-cv-ft` (wav2vec2, espeak IPA phonemes)
- [x] `xlsr53` – `facebook/wav2vec2-xlsr-53-espeak-cv-ft` (multilingual wav2vec2, espeak IPA phonemes)
- [x] `vitouphy` – `vitouphy/wav2vec2-xls-r-300m-timit-phoneme` (XLS-R fine-tuned on TIMIT, IPA tokens)
- [x] `mrrubino` – `mrrubino/wav2vec2-large-xlsr-53-l2-arctic-phoneme` (XLSR-53 on L2-ARCTIC non-native speech, IPA characters)
- [x] `allosaurus` – Allosaurus universal phone recogniser, English inventory
- [x] `whisper` – Whisper `base` + CMUdict (baseline: expected to "auto-correct" mispronunciations)
- [ ] GOP scoring via forced alignment
=======
# Syllable-Recognition-Internship-Project---Bytefuse
Syllable recognition tested and implemented using various publicly-available speech recognition models. Game built using best model to teach syllable pronunciation.
