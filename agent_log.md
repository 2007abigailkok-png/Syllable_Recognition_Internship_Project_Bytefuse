# Coding Agent Log

Running notes on using coding agents (Claude Code) during the project.
Feeds deliverable #2. Keep entries short: what I asked, what happened, what I learned.

| Date | Task | Agent did | Time saved / issues | Lesson |
|---|---|---|---|---|
| 2026-11-12 | Project setup | Proposed a plan + folder layout, created Python env with uv, wrote first model wrapper and transcribe script, generated test clips with macOS `say` | Setup done in one session. Model download (~1.2 GB) was slow. Agent worked around missing espeak by loading the tokenizer in decode-only mode | Check the agent's assumptions (e.g. dataset contents, licences) myself before relying on them in the report |


Tested 'banana' vs 'bamana' using wave2vec2. Model caught m -> n but was unsteady on the first sound (p/ f) and added tone marks.

Possible Issue -> Pronounciation. In South African English, for example, the 'r' at the end of 'tiger' is not explicitly pronounced. In US English, it is.

To get the samples to IPA (International Phonetic Alphabet), Claude and I used the transcribe.py file. It basically plays the sample using audio.py, 'listens' using wav2vec2_phoneme.py and the transcribes it using transcribe.py.

To get the true results into IPA, we use src/phonemes.py. It first looks up the ARPAbet pronounciation of the word, then finds the number of syllables in the word (every vowel centre corresponds to a syllable.)

Also built a way to collect synthetic data (using four AI voices), and labelled the different applicable error types for the syllable pronounciation.

In building the checker (checker.py), the following process was followed:
-> Clean the data: The expected pronounciation is South African English. E.g. the 'r' at the end of 'tiger' is dropped, vowels that differ only by accent grouped together. 

  '
  . Accent (the "r" problem). The dictionary is American, so tiger ends in ɚ and dinosaur ends in ɹ. South African and British speakers drop that
    "r". I'll apply the standard non-rhotic rule to both sides: an "r" that isn't followed by a vowel is dropped, and ɚ becomes ə. Dinosaur then expects
    …s ɔ and tiger expects …ɡ ə, matching how your users speak.
  
    B. Lenient vs strict vowels. Accents vary most in their vowels. A British speaker's "a" in banana is ɑ where an American's is æ. Treating that as a
    mistake would flood the results with false alarms that are really accent differences. So by default I'll group vowels that differ only by accent:
    HOWEVER, NB, this grouping, though eliminating accent errors, my introduce inaccuracy. E.g. bunanna == bananan due to 'up' 
  
    ┌─────────────┬────────────┬──────────────────────┐
    │    Group    │  Includes  │       Example        │
    ├─────────────┼────────────┼──────────────────────┤
    │ "a"         │ æ, a, ɑ    │ cat (US) vs cat (UK) │
    ├─────────────┼────────────┼──────────────────────┤
    │ "uh"        │ ə, ʌ, ɜ, ɐ │ up, banana           │
    ├─────────────┼────────────┼──────────────────────┤
    │ "e"         │ ɛ, e       │ bed                  │
    ├─────────────┼────────────┼──────────────────────┤
    │ "i" (short) │ ɪ, ɨ, ᵻ    │ sip                  │
    ├─────────────┼────────────┼──────────────────────┤
    │ "aw"        │ ɔ, ɒ       │ dog                  │
    ├─────────────┼────────────┼──────────────────────┤
    │ "oo"        │ u, ʉ       │ boot                 │
    ├─────────────┼────────────┼──────────────────────┤
    │ "oh"        │ oʊ, o      │ boat                 │
    └─────────────┴────────────┴──────────────────────┘
    '
  -> Edit distances (Levenshtein) used to find the differences between words
  -> Differences are translated into error types

The file, evaluate.py, is used to compare the different models to each other, using basic measures such as accuracy, precision, recall etc.

  ┌─────────────────┬──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────┐
  │      File       │                                                         What it does                                                         │
  ├─────────────────┼──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────┤
  │ src/checker.py  │ Cleans both sets of sounds, lines them up, and names the error types. Run uv run python -m src.checker to see all the rules  │
  │                 │ and worked examples.                                                                                                         │
  ├─────────────────┼──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────┤
  │ src/evaluate.py │ Runs a model on the labelled clips, checks each one, and scores it against the answer key. It saves the model's output, so   │
  │                 │ re-scoring after a change takes seconds.                                                                                     │
  └─────────────────┴──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────┘

  Results so far: wav2vec2 on 564 synthetic clips

  ┌──────────────────────────────┬───────────────────────┬───────────────────────┬──────────────────────┐
  │                              │ Oracle (checker only) │ Model, lenient vowels │ Model, strict vowels │
  ├──────────────────────────────┼───────────────────────┼───────────────────────┼──────────────────────┤
  │ Catch rate                   │ 100%                  │ 99%                   │ 99%                  │
  ├──────────────────────────────┼───────────────────────┼───────────────────────┼──────────────────────┤
  │ False alarm rate             │ 0%                    │ 54%                   │ 68%                  │
  ├──────────────────────────────┼───────────────────────┼───────────────────────┼──────────────────────┤
  │ Correct words passed cleanly │ 100%                  │ 25%                   │ 20%                  │
  ├──────────────────────────────┼───────────────────────┼───────────────────────┼──────────────────────┤
  │ Error type named correctly   │ 100%                  │ 86%                   │ 85%                  │
  └──────────────────────────────┴───────────────────────┴───────────────────────┴──────────────────────┘
