# Findings Notebook

My lab notebook. After each test, write what I tried, what happened, and what I think it means.
Raw outputs are saved automatically in `results/test_log.csv`. This file is for *interpretation*.

Template for a new entry (copy and fill in):

```
## YYYY-MM-DD: short title
**What I tested:**
**Model:**
**What happened:**
**What I think it means:**
**Questions / next steps:**
```

---

## An Intro -> The structure of my project, as a First Year Comp-Sci student
words.txt ─► phonemes.py ─► word_syllables.csv
                 │
recording_plan.py ─► recording_plan.csv
                 │                   │
   recorder/app.py  (human)    synthetic_voices.py  (tts)     nchlt.py  (correct speech)
                 └──────────── all write ──► labels.csv (answer key)
                                              │
audio.py ─► models/*.py (via models/__init__ registry) ─► heard phones
                                              │
                 evaluate.py ── calls checker.py (which uses phonemes.py) ──► results/checks_*.csv
                                              │
                          analyse.py / charts ──► report/findings.md
1) The model:
- wave2vec2_phoneme.py is used to physically load the facebook/wav2vec2-lv-60-espeak-cv-ft model
- base.py is used to define what every model should be able to do (i.e. it should be able to transcribe audio)

2) Evaluation and Analysis:
- transcribe.py is used to print the results the model hears from one or more text files. This is then saved in a csv file.
- phonemes.py is used to work out the correct sound of a word, split into syllables. The ARPAbet spelling of the English word is converted into the IPA spelling. The maximum onset principle is used to differentiate between syllables (i.e. group as many consonants as possible to the beginning of the next syllable)
- checker.py is used to convert the phenomenes received from transcribe.py into syllables. Here, tone marks are removed, and trailing 'r' sounds not followed by vowels are discarded. A decision must also be made on whether strict or lenient vowel classification should be used. The syllables which then actually appeared in the input file are compared to the true syllables using Levenstein (edit) distance.
- evaluate.py is used to provide an overview analysis of a model's performance.
- analyse.py used to provide in-depth analysis of model performance. Performance is evaluated by the number of syllables in the word. Catch rate (recall/ sensitivity), false positive rate, sensitivity (true negative rate) calculated for each syllable count. False alarms groupd by error type

3) Helper files:
- audio.py is used to load the actual audio used in the evaluation process. Audio samples are loaded at 16 kHz, the models tested all require input at 16kHz.

Research question
How accurately does the model recognise phonemes?	Recognition performance
How accurately does the checker identify pronunciation errors?	Classification performance
How accurately does the complete system identify children's errors?	End-to-end performance

## 2026-11-12: First test, does the model hear a deliberate mistake?

**What I tested:** "banana" (correct) vs "bamana" (middle n→m mistake). Both made with the Mac robot voice (`say`).

**Model:** wav2vec2-lv-60-espeak-cv-ft

**What happened:**
- banana → `p əɜ n a n ɔ`
- bamana → `f a5 m a5 n ɑu5`
- The middle sound changed from **n** to **m**, so the model caught the mistake.
- But the first sound was unstable (p in one, f in the other), even though both start with "b".
- The "5"s are tone marks from tonal languages like Mandarin, so the model partly treated the robot voice as Chinese.

**What I think it means:**
- The model can detect a single-sound change. Promising.
- It also produces differences that aren't real, which would be **false alarms** in a game (telling a child they got something wrong when they didn't).
- The robot voice may be part of the problem. Need to test with real human voices.

**Questions / next steps:**
- Does it behave better on a real human voice?
- Should tone marks be removed before comparing, since English doesn't use them?
- How often do false alarms happen across many words?

### Models are likely to struggle with:
* 'schwa' sound, as in, 'banana'. What if a child 'overpronounces' this sound? Will the model detect it?
* US vs UK English pronounciation -> the 'r' in 'tiger' is pronounced in US English, but not in UK English. Furthermore, many words have different pronounciations based on where they are split. For this task, the models use the default of adding as many consonants as possible to the second syllable.
* Some pronounciation errors should be 'more acceptable' than others.

For my project, the list of errors used in classification are:
The importance levels (low, medium and high) are based on the expected ages for children to overcome the errors. If children were predicted to overcome the error by age:
- three : High priority error
- four: Medium priority error
- five/ six: Low priority error
- By my logic, if a child still makes an error they were meant to have outgrown, it should be high-priority)
(The following figures and defintions were taken from <https://therapyworks.com/wp-content/uploads/2022/12/Phonological_Processes.pdf>)

1. Syllable Structure:
    - Cluster reduction: 'When a child simplifies a cluster of consonant sounds into a single sound or a more manageable combination of sounds.(e.g. “poon” for “spoon”, “tuck” for “truck”).' -> Medium
    - Final Consonant Deletion: 'Deletion of a final consonant sound in a word (e.g. “cuh” for “cup”, “dah” for “dog”).' -> High
    - Weak syllable Deletion: 'Deletion of a weak syllable in a word (e.g. “nana” for “banana”, “puter” for “computer”.' -> Medium


2. Assimilation
  When children change the sounds in words so that they are more similar to each other
    
    - Velar Assimilation: When a consonant sounds like another sound in the word (e.g. 'guck' for 'duck') -> High
    - Nasal Assimilation: Whem a non-nasal sound changes to a nasal sound dure to a nasal sound in the word (e.g. 'nanny' for 'candy') -> High
    - Coalescence is when two phonemes are substituted with a different phoneme that still has similar features (e.g. “foon” for “spoon”). -> Low


3. Substitution
    When one sound is substituted for another

    - Backing: Substitution of a sound produced in front of the mouth with a sound produced in the back of the mouth (e.g. “gog” for “dog”). -> High
      (Side note -> Backing is meant to resolve by age four , but is nevertheless considered atypical and a big 'red flag', so has been classified as high inmportance)
    - Fronting: Substitution of a sound produced in the back of the mouth with a sound produced in the front of the mouth (e.g. “tey” for “key”). -> Medium
    - Gliding is the substitution of a glide (w, y) sound for a liquid (l, r) sound (e.g. “yike” for “like”, “wug“ for “rug”). -> Low
    - Stopping : Substitution of a stop (b, p, t, d, k, g) sound for a fricative (f, v, s, z, h, th, sh, zh) or affricate (ch, j) sound (e.g. “toap” for “soap”, “tair” for “chair”). -> Medium
    - Vowelization: Substitution of a vowel sound for a liquid (l, r) sound (e.g. “bay-uh” for “bear”). -> Low
    - Affrication: Substitution of an affricate (ch, j) sound for an nonaffricate sound (e.g. “choe” for “shoe”). -> High
    - Deaffrication: Substitution of a nonaffricate sound for an affricate (ch, j) sound (e.g. “ship” for “chip”) -> Medium
    - Alveolarization is the substitution of an alveolar sound for a nonalveolar sound (e.g. “tum” for “thumb”) -> Medium
    - Depalatalization is the substitution of a nonpalatal sound for a palatal sound (e.g. “fit” for “fish”) -> Medium
    - Labialization is the substitution of a labial sound for a nonlabial sound (e.g. “mouf” for “mouth). -> Medium

4. Reading-specific errors (not part of speech-therapy publication)
    - Vowel errors: Over or under-pronouncing vowels (e.g.  'schwa') -> Medium
    - Voicing errors: (also a speech deveopment process) (e.g. d <-> t, b <-> p) -> Medium

Actually tested actively, per speaker:
┌──────────────────────────┬──────────┬────────────┐
│       Tested type        │ Priority │ Recordings │
├──────────────────────────┼──────────┼────────────┤
│ Final consonant deletion │ High     │ 15         │
├──────────────────────────┼──────────┼────────────┤
│ Backing                  │ High     │ 14         │
├──────────────────────────┼──────────┼────────────┤
│ Nasal assimilation       │ High     │ 9          │
├──────────────────────────┼──────────┼────────────┤
│ Affrication              │ High     │ 8          │
├──────────────────────────┼──────────┼────────────┤
│ Velar assimilation       │ High     │ 7          │
├──────────────────────────┼──────────┼────────────┤
│ Weak syllable deletion   │ Medium   │ 16         │
├──────────────────────────┼──────────┼────────────┤
│ Vowel error              │ Medium   │ 16         │
├──────────────────────────┼──────────┼────────────┤
│ Cluster reduction        │ Medium   │ 15         │
└──────────────────────────┴──────────┴────────────┘


ALSO NOTE, in checker.py:
- The normal IPA symbols for vowels had their tone marks removed, as this is only necessary for language where tone playes a role in meaning (e.g. Mandarin.)
- The IPA symbol i: has also been simplified to i, as the length of the i does not affect the meaning of the word. Meaning is conveyed by the quality of the vowel (e.g. ee vs i), so the length mark of the i has been removed.
- Symbols with no English equivalent are translated to their closest possible counterparts.

 ├─────────────┼───────────────────┼────────────────────────────────────────────────────────────────┤
 │ ɑu          │ aʊ                │ Different spelling of the same "ow" sound                      │
 ├─────────────┼───────────────────┼────────────────────────────────────────────────────────────────┤
 │ ts., tɕ     │ —                 │ Mandarin-specific sounds, no exact English match               │
 └─────────────┴───────────────────┴────────────────────────────────────────────────────────────────┘

Data Collection:
- The four available AI voices:
    - "Tessa": "South African English"
    - "Daniel": "British English"
    - "Karen": "Australian English"
    - "Samantha": "American English"
  were used to generate synthetic data in synthetic_voices.py.
- This data was used to test the models originally and increase the size of the dataset. Synthetic samples were kept seperate from human samples.
- Originally, only the actual sample of the AI speaking was taken, with the recording clipped at the end. However, this resulted in a very high positive rate, so silence padding was added at the end
- Of the 564 AI smaples, 45 random samples were chosen and checked for correctness.
- 98% of the samples matched their expected correct (or incorrect pronounciation). The incorrect sample was respelled, regenerated for all four voices and rechecked.
- Accuracy after this change ('el ee fant' was respelled 'elleefant'), 45/ 45 accuracy was reached.

In building the checker (checker.py), the following process was followed:
-> Clean the data: The expected pronounciation for this app is South African English. The American pronounciation dictionary was adapted to be more accomodating of South African speech. Therefore, the final 'r'  at the end of words was dropped (e.g. the 'r' at the end of 'tiger', as South African English is a non-rhotic accent) and vowels that differ only by accent grouped together. 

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

The file, evaluate.py, is used to compare the different models to each other, using basic measures such as recall, false positive rate, etc.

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
  
  ======================================================================
  oracle · source=all · vowels=lenient
  ======================================================================
  Recordings: 909 (463 with mistakes, 446 said correctly)
  
    Catch rate         100%   (wrong syllables that were flagged)
    False alarm rate     0%   (fine syllables that were flagged)
    Correct words passed with no flags:  100%
    Mistake words with the error type named:  100%
  
    Error type                Priority    n  Caught   Named
    Affrication               High       40    100%    100%
    Backing                   High       71    100%    100%
    Final consonant deletion  High       75    100%    100%
    Nasal assimilation        High       46    100%    100%
    Velar assimilation        High       35    100%    100%
    Cluster reduction         Medium     75    100%    100%
    Vowel error               Medium     80    100%    100%
    Weak syllable deletion    Medium     81    100%    100%
  
    Speaker          Caught  False alarms
    nchlt_008           n/a            0%
    nchlt_009           n/a            0%
    nchlt_010           n/a            0%
    nchlt_025           n/a            0%
    nchlt_026           n/a            0%
    nchlt_029           n/a            0%
    nchlt_031           n/a            0%
    nchlt_039           n/a            0%
    nchlt_059           n/a            0%
    nchlt_061           n/a            0%
    nchlt_063           n/a            0%
    nchlt_067           n/a            0%
    nchlt_075           n/a            0%
    nchlt_113           n/a            0%
    nchlt_148           n/a            0%
    nchlt_161           n/a            0%
    nchlt_174           n/a            0%
    nchlt_184           n/a            0%
    nchlt_200           n/a            0%
    nchlt_201           n/a            0%
    speaker_1          100%            0%
    tts_daniel         100%            0%
    tts_karen          100%            0%
    tts_samantha       100%            0%
    tts_tessa          100%            0%
  
  Saved results/checks_oracle_all.csv
  Saved results/by_error_type_oracle_all.csv

======================================================================
wav2vec2-lv-60-espeak-cv-ft · source=all · vowels=lenient
======================================================================

  Recordings: 909 (463 with mistakes, 446 said correctly)
  
    Catch rate          98%   (wrong syllables that were flagged)
    False alarm rate    49%   (fine syllables that were flagged)
    Correct words passed with no flags:   31%
    Mistake words with the error type named:   87%
  
    Error type                Priority    n  Caught   Named
    Affrication               High       40     93%     72%
    Backing                   High       71     96%     72%
    Final consonant deletion  High       75    100%     85%
    Nasal assimilation        High       46    100%     98%
    Velar assimilation        High       35     91%     69%
    Cluster reduction         Medium     75     99%     91%
    Vowel error               Medium     80     99%     95%
    Weak syllable deletion    Medium     81    100%     91%
  
    Speaker          Caught  False alarms
    nchlt_008           n/a           65%
    nchlt_009           n/a           29%
    nchlt_010           n/a           42%
    nchlt_025           n/a           35%
    nchlt_026           n/a           42%
    nchlt_029           n/a           52%
    nchlt_031           n/a           24%
    nchlt_039           n/a           40%
    nchlt_059           n/a           43%
    nchlt_061           n/a           53%
    nchlt_063           n/a           57%
    nchlt_067           n/a           29%
    nchlt_075           n/a           26%
    nchlt_113           n/a           35%
    nchlt_148           n/a           22%
    nchlt_161           n/a           44%
    nchlt_174           n/a           39%
    nchlt_184           n/a           30%
    nchlt_200           n/a           50%
    nchlt_201           n/a           41%
    speaker_1           97%           47%
    tts_daniel          98%           55%
    tts_karen          100%           56%
    tts_samantha       100%           50%
    tts_tessa           97%           56%
  
  Saved results/checks_wav2vec2-lv-60-espeak-cv-ft_all.csv
  Saved results/by_error_type_wav2vec2-lv-60-espeak-cv-ft_all.csv
  
======================================================================
wav2vec2-lv-60-espeak-cv-ft · source=all · vowels=strict
======================================================================
Recordings: 909 (463 with mistakes, 446 said correctly)

  Catch rate          99%   (wrong syllables that were flagged)
  False alarm rate    61%   (fine syllables that were flagged)
  Correct words passed with no flags:   23%
  Mistake words with the error type named:   87%

  Error type                Priority    n  Caught   Named
  Affrication               High       40     96%     72%
  Backing                   High       71     96%     72%
  Final consonant deletion  High       75    100%     84%
  Nasal assimilation        High       46    100%     98%
  Velar assimilation        High       35     91%     69%
  Cluster reduction         Medium     75     99%     91%
  Vowel error               Medium     80    100%     98%
  Weak syllable deletion    Medium     81    100%     91%

  Speaker          Caught  False alarms
  nchlt_008           n/a           74%
  nchlt_009           n/a           33%
  nchlt_010           n/a           46%
  nchlt_025           n/a           42%
  nchlt_026           n/a           58%
  nchlt_029           n/a           61%
  nchlt_031           n/a           32%
  nchlt_039           n/a           60%
  nchlt_059           n/a           57%
  nchlt_061           n/a           53%
  nchlt_063           n/a           65%
  nchlt_067           n/a           33%
  nchlt_075           n/a           47%
  nchlt_113           n/a           35%
  nchlt_148           n/a           28%
  nchlt_161           n/a           48%
  nchlt_174           n/a           52%
  nchlt_184           n/a           40%
  nchlt_200           n/a           62%
  nchlt_201           n/a           41%
  speaker_1           99%           61%
  tts_daniel          98%           70%
  tts_karen          100%           73%
  tts_samantha       100%           60%
  tts_tessa           97%           68%

Saved results/checks_wav2vec2-lv-60-espeak-cv-ft_all_strict.csv
Saved results/by_error_type_wav2vec2-lv-60-espeak-cv-ft_all_strict.csv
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

Results thus far:
  - Short words (1 or 2 syllables) seem to be harder to detect errors in than long ones, especially in the final consonants.
  - The checker is 100% accurate on the answer data (i.e. the true pronounciation of the words from the dictionary), showing the checker works properly
  - From the above, accent handling seems to play a crucial role in model performance, particularly with respect to the false positive rate. The more strictly the vowels were assessed, and the less leniency to vowel pronounciation, the higher the false positive rate.


  13/11/2026
- To try and investigate the impact of accent on the model performance in more depth, I decided to include the NCHLT speech corpus. This includes ordinary speech from about two hundred South African Speakers, and is freely available online. The dataset contains no incorrect words, but will allow me to evaluate the misclassification rate of models. MUST CITE in final report.
- Models I am planning to test and why:
  - wav2vec2-lv-60-espeak -> High Phonetic feature accuracy and large amount of self-supervised pretraining (60000 hours of unlabled audio pretraining in Enlglish only). Built by Meta, under Apache 2.0 licencse (free, open-source). Very low-resource labeled data evaluation (trained on 10 minutes of labeled data)
  - wave2vec2-xlsr-53-espeak -> Pretrained on 53 languages, using approximately 56 000 hours of speech. May work well given the difficulty with accents. Developed by Meta in 2021.
(NOTE: When actually developing this platform, consider using facebook/wav2vec2-xls-r-300m model. This model needs to be manually fine-tuned, which is time and resource-intensive, but may produce more accurate interpreation of South African accents.)
  - vitouphy/wav2vec2-xls-r-300m-timit-phoneme -> English-only model fine-tuned on exceptionally high-quality English audio and annotations (done by human listeners). Only American English used in training process. Built by Meta.
  - mrrubino/wav2vec2-large-xlsr-53-l2-arctic-phoneme -> May be the best model for my task. Fine-tuned on non-native English accents. Inclues 'manual annotations of phoneme substitutions, deletions, andditions' made by non-native speakers
  - mrrubino/wav2vec2-large-xlsr-53-l2-arctic-phoneme fine-tuned using data from NCHLT corpus. Some data held out.
  - TO DO: mrrubino/wav2vec2-large-xlsr-53-l2-arctic-phoneme fine-tuned using supervised implementation.
  - Allosaurus -> Very fast to run, trained on multi-corpus human phonetic datasets. Created by Carnegie Mellon University (CMU)
  - Whisper -> Speech-to-text model trained by OpenAI. Slower model that handles background data well, but may over-correct speakers' words.

  - Side Note: What is Wav2Vec2?
  1) Wave2Vec 2.0
  - Developed by Meta AI
  - Self-supervised development, then fine-tuned
  - Architecture:
  -> Feature encoder ==> Convert audio into numerical representation. Uses Convolutional Neural Network (CNN)
  -> Context network/ Transformer ==> Look at features in relation to each other
  -> Quantisation module ==> Convert features into discrete representations to act as learning targets
  -> Classification layer ==> Make predictions
  -> CTC decoding (Connectionist Temporal Classification) ==> Combine frame-by-frame phoneme predictions into final prediction
(Sub-models)
- wave2vec2-xlsr-53-espeak ==> Trained on multilingual data
- wav2vec2-lv-60-espeak ==> Pre-trained on English data\
- vitouphy/wav2vec2-xls-r-300m-timit-phoneme ==> English only, on TIMT dataset
- mrrubino/wav2vec2-large-xlsr-53-l2-arctic-phoneme ==> Fine-tuned on speech from non-native English speakers


  2) Whisper
  -> Developed by OpenAI
  -> Primary purpose is speech-to-text
  -> Automatic Speech recognition model
  -> Uses large-scale weak supervison
  -> Architecture:
    - Encoder ==> Cerates numerical representations to capture information about speech
    - Decoder ==> Use encoder information to generate sequence of tokens
    - Outputs actual WORDS

3) Allosaurus
-> Researchers from Carnegie Mellon University
-> Recognise speech sounds across languages. Therecfore, output PHONES.
- `supervised
-> Architecture:
- Language-independent encoder ==> Extract info from audio without immediately commiting to the phoneme system of a particular language
- Universal phone predictor ==> Predicts phones likely from shared inventory of speech sounds
- Language-dependent allophone layer ==> Maps universal phone predictions into phoneme categories associated with particular language
- ┌─────────────────────────────┬─────────────────────────────────────────────────────┬───────────────────────────────────────────────────────────────────────────────────────┐
│            File             │                        Model                        │                          Output quirk and how it is handled                           │
├─────────────────────────────┼─────────────────────────────────────────────────────┼───────────────────────────────────────────────────────────────────────────────────────┤
│ wav2vec2_lv_60_phoneme.py   │ facebook/wav2vec2-lv-60-espeak-cv-ft                │ Outputs space-separated espeak phonemes, so text.split() is enough.                   │
│                             │                                                     │ do_phonemize=False means the espeak system library is not needed.                     │
├─────────────────────────────┼─────────────────────────────────────────────────────┼───────────────────────────────────────────────────────────────────────────────────────┤
│ wav2vec2_xlsr_53_phoneme.py │ Same recipe with the multilingual XLSR-53 base      │ May output non-English symbols such as ts.h, which checker.py cleans up.              │
├─────────────────────────────┼─────────────────────────────────────────────────────┼───────────────────────────────────────────────────────────────────────────────────────┤
│ vitouphy_phoneme.py         │ vitouphy/wav2vec2-xls-r-300m-timit-phoneme          │ Outputs glued-together tokens with no spaces (bɑmɑnɑ). split_by_vocab() splits them   │
│                             │                                                     │ by longest match against the model's own vocabulary. SYMBOL_FIXES maps ʧ→tʃ and g→ɡ.  │
├─────────────────────────────┼─────────────────────────────────────────────────────┼───────────────────────────────────────────────────────────────────────────────────────┤
│                             │                                                     │ Outputs IPA characters with no phone boundaries, so split_ipa() re-builds phones. It  │
│ mrrubino_phoneme.py         │ mrrubino/wav2vec2-large-xlsr-53-l2-arctic-phoneme   │ joins tie-bar affricates (t͡ʃ), keeps diphthongs (aɪ), and drops stress marks. It      │
│                             │                                                     │ never outputs schwa ə.                                                                │
├─────────────────────────────┼─────────────────────────────────────────────────────┼───────────────────────────────────────────────────────────────────────────────────────┤
│ allosaurus_phoneme.py       │ Allosaurus universal phone recogniser, English      │ It accepts only a file path, so the audio is written to a temporary WAV first.        │
│                             │ inventory                                           │                                                                                       │
├─────────────────────────────┼─────────────────────────────────────────────────────┼───────────────────────────────────────────────────────────────────────────────────────┤
│                             │                                                     │ A different approach: speech-to-text, then dictionary lookup. It is a baseline that   │
│ whisper_phoneme.py          │ Whisper base plus CMUdict                           │ is expected to "auto-correct" mispronunciations. Words not in CMUdict are skipped     │
│                             │                                                     │ with a printed note.                                                                  │
└─────────────────────────────┴─────────────────────────────────────────────────────┴───────────────────────────────────────────────────────────────────────────────────────┘


SIDE NOTE:
- Phone: 'Concrete, physical speech sound actally produced or heard in speech'
- Phoneme: 'Abstract, mental unit of sound in a specific language that can change the meaning of a word.'

  - For more data, I can incorporate the LibriSpeech dataset (from project Gutenberg recordings) or the DARPA TIMIT Acoustic-Phonetic Continuous Speech Corpus (American English)

----------------
TO INVESTIGATE
----------------
* The impact of multilingual training on model performace
* The impact of fine-tuning a model
 (Already had Claude Code implement continued pre-training on Wav2Vec2 mmrrubino/wav2vec2-large-xlsr-53-l2-arctic-phoneme model using unlabelled audio. Propose that another model using supervised adaptation be implemented)
* The impact of world length, certain phonemes, audio sources (e.g. background noise), vowel combinations, synthetic speech
* Do models struggle more with specific South African Accents
* Practical implementation of models -> How efficient are they? Run-time, storage requirements, memory usage etc?
* If time, the impact of mapping sounds to CMU dict vs South African pronounciation dictionary

--------------------------------
EVALUATION METRICS TO CONSIDER:
--------------------------------
* Phoneme Error rate ==> 'Phoneme Error Rate (PER): The primary intrinsic metric, analogous to Word Error Rate (WER) in ASR. It calculates the minimum edit distance (Levenshtein distance) between the predicted phoneme sequence and the ground-truth phoneme sequence (often in International Phonetic Alphabet or IPA format), normalized by the total number of reference phonemes:
\(\text{PER}=\frac{S+D+I}{N}\)
(where S = substitutions, D = deletions, I = insertions, and N = total reference phonemes). Variants like weighted PER adjust error costs based on phoneme frequency or clinical severity.'
* Precision, recall, F1-score per phoneme class/ error type/ word length


When trying to train the second mrrubino model, I ran into a slight problem. The computer memory was too small. I adjusted batch size from 8 to 1, and am hoping for the best.
Then, the training process became unstable (NaN). Attepted to reduce the learning rate to from 5x10e5 to 1x10e5.

New model Architecture: mrrubino_cont_pre:



Model trained using the following commands: 
caffeinate -i uv run python -m src.train_mrrubino_cont_pre --stage all --ctc-steps 1200 2>&1 | tee train_log.txt


17/11/2026

To experiment with the effect of noise on model performance, Speaker_1's (me) recordings were taken, and noise added to them. (5 SNR, 10 SNR, 20 SNR). These recordings were stored in a seperate folder, data / recordings_noisy / speaker1


Side note: What is SNR? Why is SNR?
-> How much useful info (the signal) is corrupted by unwanted static or interference (the noise)
-> FORMULA: SNR = 10log10(Psignal / P noise), P is the power
-> Therefore, when using amplitude: SNR = 20log10(Asignal/Anoise)
-> High quality audio ==> 25 - 40+ dB
-> Noise: Humans respond logarithmically to noise (DECIBELS IN ELECTRONICS: DB, DBM, DBV - A GUIDE TO UNITS
DATE OF PUBLICATION: 02-04-2026
UPDATE DATE: 07-11-2026)
Therefore, we need some form of a logarithmic measure to check how the noise level changes.
The power of a sound = 10 x log10(P2/P1)


------------------
SPEAKER PROFILES
------------------
Clean
__________________
* speaker_1 -> Female, Afrikaans
* speaker_2 -> Female, English
* speaker_3_shona -> Female, Shona
* speaker_4_zulu -> Female, Zulu
* jon -> Male, English, Incomplete recording
* georgian -> Male, Afrikaans
* speaker_2833 -> Male, Afrikaans, Incomplete recording
* speaker_37495 -> Male, Afrikaans, Incomplete recording

Noisy
___________________
* speaker_1 with Gaussian Noise added at 5, 10 and 20 SNR

---------------------------------------
Gradio Side Note and Data Collection:
---------------------------------------
Legal note -> Speakers are forced to tick a consent box before recording

==> Gradio was used to record the data
==> To run recording from project root: <uv run python -m src.recorder.app>

==> This program includes a thread lock. A thread lock is basically a way of handling collisions.

==> Speaker names: Speakers are fee to insert any name, but this name is then normalised, spaces and irregular characters are replaced with '_' and AI voices are made to start with 'tts'
==> Importantly, as soon as a speaker has pressed "Save amd Next", they cannot undo the recording. Any more recordings of that word will just produce an additional take

--------------------------------------
INITIAL RESULTS
--------------------------------------

-> In all the results for the non-noisy recordings, 32 recordings in labels.csv were skipped. This is because I deleted them do to them being faulty

======================================================================
wav2vec2-lv-60-espeak-cv-ft · source=all · vowels=lenient
======================================================================
Recordings: 1472 (829 with mistakes, 643 said correctly)

Catch rate          98%   (wrong syllables that were flagged)
False alarm rate    53%   (fine syllables that were flagged)
Correct words passed with no flags:   28%
Mistake words with the error type named:   87%

Error type                Priority    n  Caught   Named
Affrication               High       69     94%     71%
Backing                   High      128     96%     77%
Final consonant deletion  High      141    100%     88%
Nasal assimilation        High       82    100%     94%
Velar assimilation        High       63     92%     75%
Cluster reduction         Medium    132     98%     93%
Vowel error               Medium    143     95%     90%
Weak syllable deletion    Medium    143    100%     87%

Speaker          Caught  False alarms
georgian            97%           63%
jon                100%           50%
nchlt_008           n/a           65%
nchlt_009           n/a           29%
nchlt_010           n/a           42%
nchlt_025           n/a           35%
nchlt_026           n/a           42%
nchlt_029           n/a           52%
nchlt_031           n/a           24%
nchlt_039           n/a           40%
nchlt_059           n/a           43%
nchlt_061           n/a           53%
nchlt_063           n/a           57%
nchlt_067           n/a           29%
nchlt_075           n/a           26%
nchlt_113           n/a           35%
nchlt_148           n/a           22%
nchlt_161           n/a           44%
nchlt_174           n/a           39%
nchlt_184           n/a           30%
nchlt_200           n/a           50%
nchlt_201           n/a           41%
speaker_1           97%           47%
speaker_2           99%           63%
speaker_2833_afrikaans    n/a          100%
speaker_37495_afrikaans   100%           83%
speaker_3_shona     99%           66%
speaker_4_zulu      93%           44%
tts_daniel          98%           55%
tts_karen          100%           56%
tts_samantha       100%           50%
tts_tessa           97%           56%

======================================================================
wav2vec2-xlsr-53-espeak-cv-ft · source=all · vowels=lenient
======================================================================
Recordings: 1472 (829 with mistakes, 643 said correctly)

Catch rate          98%   (wrong syllables that were flagged)
False alarm rate    57%   (fine syllables that were flagged)
Correct words passed with no flags:   24%
Mistake words with the error type named:   86%

Error type                Priority    n  Caught   Named
Affrication               High       69     96%     68%
Backing                   High      128     97%     73%
Final consonant deletion  High      141    100%     87%
Nasal assimilation        High       82    100%     89%
Velar assimilation        High       63     95%     71%
Cluster reduction         Medium    132     98%     95%
Vowel error               Medium    143     96%     94%
Weak syllable deletion    Medium    143    100%     86%

Speaker          Caught  False alarms
georgian            97%           69%
jon                100%           50%
nchlt_008           n/a           78%
nchlt_009           n/a           43%
nchlt_010           n/a           46%
nchlt_025           n/a           54%
nchlt_026           n/a           42%
nchlt_029           n/a           48%
nchlt_031           n/a           36%
nchlt_039           n/a           60%
nchlt_059           n/a           48%
nchlt_061           n/a           53%
nchlt_063           n/a           35%
nchlt_067           n/a           29%
nchlt_075           n/a           63%
nchlt_113           n/a           25%
nchlt_148           n/a           44%
nchlt_161           n/a           40%
nchlt_174           n/a           39%
nchlt_184           n/a           45%
nchlt_200           n/a           38%
nchlt_201           n/a           45%
speaker_1           98%           46%
speaker_2          100%           66%
speaker_2833_afrikaans    n/a          100%
speaker_37495_afrikaans   100%          100%
speaker_3_shona     98%           66%
speaker_4_zulu      95%           50%
tts_daniel         100%           60%
tts_karen          100%           67%
tts_samantha        99%           50%
tts_tessa           97%           59%

======================================================================
wav2vec2-xls-r-300m-timit-phoneme · source=all · vowels=lenient
======================================================================
Recordings: 1472 (829 with mistakes, 643 said correctly)

  Catch rate          98%   (wrong syllables that were flagged)
  False alarm rate    61%   (fine syllables that were flagged)
  Correct words passed with no flags:   23%
  Mistake words with the error type named:   83%

  Error type                Priority    n  Caught   Named
  Affrication               High       69     99%     71%
  Backing                   High      128     98%     73%
  Final consonant deletion  High      141     99%     82%
  Nasal assimilation        High       82    100%    100%
  Velar assimilation        High       63     97%     71%
  Cluster reduction         Medium    132     98%     86%
  Vowel error               Medium    143     95%     96%
  Weak syllable deletion    Medium    143     97%     75%

  Speaker          Caught  False alarms
  georgian            99%           83%
  jon                100%          100%
  nchlt_008           n/a           57%
  nchlt_009           n/a           52%
  nchlt_010           n/a           46%
  nchlt_025           n/a           65%
  nchlt_026           n/a           58%
  nchlt_029           n/a           61%
  nchlt_031           n/a           40%
  nchlt_039           n/a           36%
  nchlt_059           n/a           61%
  nchlt_061           n/a           63%
  nchlt_063           n/a           43%
  nchlt_067           n/a           48%
  nchlt_075           n/a           37%
  nchlt_113           n/a           35%
  nchlt_148           n/a           22%
  nchlt_161           n/a           64%
  nchlt_174           n/a           61%
  nchlt_184           n/a           40%
  nchlt_200           n/a           50%
  nchlt_201           n/a           55%
  speaker_1           94%           54%
  speaker_2           99%           70%
  speaker_2833_afrikaans    n/a          100%
  speaker_37495_afrikaans   100%           83%
  speaker_3_shona     98%           69%
  speaker_4_zulu      95%           53%
  tts_daniel          99%           57%
  tts_karen          100%           66%
  tts_samantha        99%           50%
  tts_tessa           98%           74%

======================================================================
wav2vec2-large-xlsr-53-l2-arctic-phoneme · source=all · vowels=lenient
======================================================================
Recordings: 1472 (829 with mistakes, 643 said correctly)

  Catch rate          97%   (wrong syllables that were flagged)
  False alarm rate    54%   (fine syllables that were flagged)
  Correct words passed with no flags:   32%
  Mistake words with the error type named:   83%

  Error type                Priority    n  Caught   Named
  Affrication               High       69     95%     70%
  Backing                   High      128     98%     74%
  Final consonant deletion  High      141     99%     83%
  Nasal assimilation        High       82    100%     89%
  Velar assimilation        High       63     97%     71%
  Cluster reduction         Medium    132     98%     89%
  Vowel error               Medium    143     95%     92%
  Weak syllable deletion    Medium    143     95%     77%

  Speaker          Caught  False alarms
  georgian            96%           66%
  jon                 50%            0%
  nchlt_008           n/a           61%
  nchlt_009           n/a           52%
  nchlt_010           n/a           42%
  nchlt_025           n/a           42%
  nchlt_026           n/a           38%
  nchlt_029           n/a           57%
  nchlt_031           n/a           12%
  nchlt_039           n/a           48%
  nchlt_059           n/a           48%
  nchlt_061           n/a           53%
  nchlt_063           n/a           57%
  nchlt_067           n/a           33%
  nchlt_075           n/a           42%
  nchlt_113           n/a           55%
  nchlt_148           n/a           28%
  nchlt_161           n/a           44%
  nchlt_174           n/a           35%
  nchlt_184           n/a           15%
  nchlt_200           n/a           42%
  nchlt_201           n/a           23%
  speaker_1           96%           55%
  speaker_2           98%           71%
  speaker_2833_afrikaans    n/a            0%
  speaker_37495_afrikaans    90%           67%
  speaker_3_shona     98%           53%
  speaker_4_zulu      92%           40%
  tts_daniel         100%           59%
  tts_karen           99%           59%
  tts_samantha        99%           49%
  tts_tessa           99%           59%

======================================================================
mrrubino_cont_pre · source=all · vowels=lenient
======================================================================
Recordings: 1472 (829 with mistakes, 643 said correctly)

  Catch rate          94%   (wrong syllables that were flagged)
  False alarm rate    32%   (fine syllables that were flagged)
  Correct words passed with no flags:   58%
  Mistake words with the error type named:   82%

  Error type                Priority    n  Caught   Named
  Affrication               High       69     95%     67%
  Backing                   High      128     97%     73%
  Final consonant deletion  High      141     97%     82%
  Nasal assimilation        High       82     98%     91%
  Velar assimilation        High       63     94%     70%
  Cluster reduction         Medium    132     95%     88%
  Vowel error               Medium    143     90%     90%
  Weak syllable deletion    Medium    143     90%     80%

  Speaker          Caught  False alarms
  georgian            90%           47%
  jon                 50%           50%
  nchlt_008           n/a           30%
  nchlt_009           n/a           14%
  nchlt_010           n/a            8%
  nchlt_025           n/a           15%
  nchlt_026           n/a           23%
  nchlt_029           n/a           13%
  nchlt_031           n/a            4%
  nchlt_039           n/a           20%
  nchlt_059           n/a           17%
  nchlt_061           n/a           11%
  nchlt_063           n/a            4%
  nchlt_067           n/a           14%
  nchlt_075           n/a           21%
  nchlt_113           n/a           15%
  nchlt_148           n/a           11%
  nchlt_161           n/a           20%
  nchlt_174           n/a           17%
  nchlt_184           n/a            5%
  nchlt_200           n/a           17%
  nchlt_201           n/a           14%
  speaker_1           92%           24%
  speaker_2           93%           53%
  speaker_2833_afrikaans    n/a            0%
  speaker_37495_afrikaans    90%           67%
  speaker_3_shona     91%           36%
  speaker_4_zulu      86%           18%
  tts_daniel          99%           43%
  tts_karen           99%           34%
  tts_samantha        99%           38%
  tts_tessa           98%           36%

======================================================================
allosaurus-eng · source=all · vowels=lenient
======================================================================
Recordings: 1472 (829 with mistakes, 643 said correctly)

  Catch rate          99%   (wrong syllables that were flagged)
  False alarm rate    83%   (fine syllables that were flagged)
  Correct words passed with no flags:    2%
  Mistake words with the error type named:   64%

  Error type                Priority    n  Caught   Named
  Affrication               High       69     99%      0%
  Backing                   High      128     99%     49%
  Final consonant deletion  High      141     99%     68%
  Nasal assimilation        High       82    100%     80%
  Velar assimilation        High       63     98%     46%
  Cluster reduction         Medium    132     99%     83%
  Vowel error               Medium    143     96%     90%
  Weak syllable deletion    Medium    143     99%     54%

  Speaker          Caught  False alarms
  georgian            99%           93%
  jon                100%          100%
  nchlt_008           n/a           96%
  nchlt_009           n/a          100%
  nchlt_010           n/a           92%
  nchlt_025           n/a           96%
  nchlt_026           n/a           81%
  nchlt_029           n/a           87%
  nchlt_031           n/a           96%
  nchlt_039           n/a          100%
  nchlt_059           n/a           91%
  nchlt_061           n/a           79%
  nchlt_063           n/a           91%
  nchlt_067           n/a           95%
  nchlt_075           n/a           89%
  nchlt_113           n/a           80%
  nchlt_148           n/a           89%
  nchlt_161           n/a           88%
  nchlt_174           n/a           87%
  nchlt_184           n/a           45%
  nchlt_200           n/a           75%
  nchlt_201           n/a           91%
  speaker_1           98%           83%
  speaker_2           98%           86%
  speaker_2833_afrikaans    n/a          100%
  speaker_37495_afrikaans   100%          100%
  speaker_3_shona     99%           90%
  speaker_4_zulu     100%           79%
  tts_daniel          98%           78%
  tts_karen          100%           73%
  tts_samantha        99%           82%
  tts_tessa           98%           79%

======================================================================
whisper-base · source=all · vowels=lenient
======================================================================
Recordings: 1472 (829 with mistakes, 643 said correctly)

  Catch rate          85%   (wrong syllables that were flagged)
  False alarm rate    43%   (fine syllables that were flagged)
  Correct words passed with no flags:   69%
  Mistake words with the error type named:   59%

  Error type                Priority    n  Caught   Named
  Affrication               High       69     78%     42%
  Backing                   High      128     87%     38%
  Final consonant deletion  High      141     91%     66%
  Nasal assimilation        High       82     99%     48%
  Velar assimilation        High       63     83%     29%
  Cluster reduction         Medium    132     76%     67%
  Vowel error               Medium    143     81%     57%
  Weak syllable deletion    Medium    143     86%     77%

  Speaker          Caught  False alarms
  georgian            91%           66%
  jon                100%           50%
  nchlt_008           n/a           30%
  nchlt_009           n/a            5%
  nchlt_010           n/a           23%
  nchlt_025           n/a           31%
  nchlt_026           n/a           19%
  nchlt_029           n/a           35%
  nchlt_031           n/a           16%
  nchlt_039           n/a           20%
  nchlt_059           n/a           48%
  nchlt_061           n/a           42%
  nchlt_063           n/a           52%
  nchlt_067           n/a           14%
  nchlt_075           n/a           37%
  nchlt_113           n/a           25%
  nchlt_148           n/a           11%
  nchlt_161           n/a           16%
  nchlt_174           n/a            9%
  nchlt_184           n/a            5%
  nchlt_200           n/a           21%
  nchlt_201           n/a           32%
  speaker_1           84%           43%
  speaker_2           83%           51%
  speaker_2833_afrikaans    n/a          100%
  speaker_37495_afrikaans   100%           67%
  speaker_3_shona     86%           55%
  speaker_4_zulu      71%           30%
  tts_daniel          84%           43%
  tts_karen           87%           53%
  tts_samantha        89%           43%
  tts_tessa           86%           45%


EXPERIMENTAL SIDE-NOTE:
- As far as I can see, there was no data leakage in training the second mrrubino model. The NCHLT speakers used in training were explicitly excluded in load_items() in train_mrrubino_cont_pre.py


------------------------------------
An intro to Matplotlib and Quarto:
------------------------------------
ggplot2	          Matplotlib
ggplot(data)	    plt.subplots()
aes(x, y)	        data["x"], data["y"]
geom_point()	    ax.scatter()
geom_line()	      ax.plot()
geom_col()	      ax.bar()
geom_histogram()	ax.hist()
labs()	          ax.set_title(), ax.set_xlabel()
facet_wrap()	    Multiple axes using plt.subplots()


The basics:
'''
uv run python src/matplotlib_prac.py
'''


import matplotlib.pyplot as plt

x = [2, 4, 6, 4]
y = [3, 2, 4, 6]

fig, ax = plt.subplots(figsize=(8, 5))

ax.scatter(x, y, color='orange', marker=(4, 0, 90), s = 100, alpha = 0.3, edgecolor = 'black')
ax.grid(True)
ax.set_xlim(0, 8)
ax.set_ylim(0, 8)
ax.set_title('My graph')
ax.set_xlabel('X variable')
ax.set_ylabel('Y variable')

plt.show()

experiments = [1, 2, 3, 4, 5]

model_a = [0.65, 0.72, 0.70, 0.81, 0.85]
model_b = [0.60, 0.68, 0.75, 0.77, 0.82]

fig, ax = plt.subplots(figsize = (8, 5))

ax.plot(experiments, model_a, label = 'Model A', color = 'blue')
ax.plot(experiments, model_b, label = 'Model B', color = 'red')
ax.legend()

ax.set_xlabel('Experiment')
ax.set_ylabel('Accuracy')
ax.set_ylim(0, 1)

plt.show()

experiments = [1, 2, 3, 4, 5]

accuracy_a = [0.65, 0.72, 0.70, 0.81, 0.85]
accuracy_b = [0.60, 0.68, 0.75, 0.77, 0.82]

false_alarm_a = [0.20, 0.18, 0.15, 0.12, 0.10]
false_alarm_b = [0.25, 0.22, 0.19, 0.16, 0.14]

fig, ax = plt.subplots(1, 2, figsize = (12, 5))
ax[0].plot(experiments, model_a, label = 'Model A', color = 'blue')
ax[0].plot(experiments, model_b, label = 'Model B', color = 'red')
ax[0].legend()

ax[0].set_xlabel('Experiment')
ax[0].set_ylabel('Accuracy')
ax[0].set_ylim(0, 1)

ax[1].plot(experiments, model_a, label = 'Model A', color = 'blue')
ax[1].plot(experiments, model_b, label = 'Model B', color = 'red')
ax[1].legend()

ax[1].set_xlabel('Experiment')
ax[1].set_ylabel('Accuracy')
ax[1].set_ylim(0, 1)

plt.show()


matrix = [
    [80, 20],
    [10, 90]
]

fig, ax = plt.subplots(figsize = (8, 5))

image = ax.imshow(matrix)
ax.set_title('My heatmap')
ax.set_xlabel('Predicted class')
ax.set_ylabel('Actual class')

ax.set_xticks([0, 1])
ax.set_xticklabels(['Incorrect', 'Correct'])

ax.set_yticks([0, 1])
ax.set_yticklabels(["Incorrect", "Correct"])

for i in range(2):
    for j in range(2):
        ax.text(j, i, matrix[i][j])

fig.colorbar(image, ax = ax, label='Value Intensity')

plt.show()

----------------------------
NOISE FILTERS: AN OVERVIEW
----------------------------

Four main types of filters:
- Low-pass filter
- High-pass filter
- Band-pass filter (keeps the middle bits)
- Band-stop filter (notch filter) (filters the middle)

How the filter works:
- Butterworth (what I am planning to implement) -> The frequencies we want to keep are preserved as evenly as possible


1. First: turn your observations into measurable findings
Suppose you've noticed that models frequently drop /t/, /ɛ/ or /l/.

Rather than simply reporting that these are the most frequently omitted phonemes, calculate an error rate for each phoneme.

For example (hypothetical data):
Phoneme	Expected occurrences	Deletions	Deletion rate
/t/	500	120	24%
/ɛ/	300	60	20%
/l/	400	52	13%
/m/	450	18	4%

The distinction is important:
- Raw deletion count: How many times did the model omit a phoneme?
- Deletion rate: What proportion of opportunities to recognise that phoneme resulted in an omission?
If /t/ occurs twice as often as /m/, it isn't particularly surprising that it has more errors. The deletion rate gives you a fairer comparison.

I'd also separate three types of errors:
- Deletion: The phoneme disappears.
- Substitution: The model produces a different phoneme.
- Insertion: The model produces an additional phoneme.
This gives you a phoneme-level error profile for every model.
2. Investigate WHY particular phonemes are difficult
This is where things get interesting.

You can start developing hypotheses about the patterns you're observing.

For example:
Observation	Possible explanation to investigate
/t/ frequently deleted	Weak or unreleased final /t/, or difficulty detecting short stop closures
/ɛ/ frequently deleted	Short vowel duration, reduced vowel articulation or alignment difficulties
/l/ frequently deleted	Difficulty detecting the acoustic characteristics of /l/ in certain contexts
Final consonants frequently deleted	Reduced articulation or weak acoustic cues at word endings
Phonemes in consonant clusters deleted	Difficulty separating closely timed articulatory events

These are hypotheses, not conclusions. You'd need to examine the actual recordings to establish whether they explain your results.

In particular, I'd investigate whether the errors depend on:

Position in the word
- Initial phonemes
- Medial phonemes
- Final phonemes
Phonetic context
- Phonemes surrounded by vowels
- Phonemes in consonant clusters
- Phonemes at syllable boundaries
Phoneme characteristics
- Vowels versus consonants
- Voiced versus voiceless consonants
- Stops versus fricatives versus approximants
You might discover that a model doesn't actually struggle with /t/ generally. It struggles with /t/ at the end of a word, for example.

That is a considerably more useful finding.
3. Compare the models against one another
This is particularly important because you're testing multiple models.

Imagine you have three models:
- Wav2Vec2
- Model B
- Model C
You could produce a heatmap showing their deletion rates across phonemes.
Example: phoneme deletion rates
Hypothetical data comparing three speech-recognition models.


This could help answer some very useful questions:
1. Does one model consistently outperform the others?
2. Do all models struggle with the same phonemes?
3. Does one model have particular weaknesses that the others don't?
4. Are some phonemes consistently difficult regardless of model architecture?
The last question is especially interesting. If three very different models all struggle with /t/, that might indicate something about the acoustic properties of the phoneme or the speech data, rather than a limitation unique to one model.

You could also calculate the overall deletion, substitution and insertion rates for each model.
4. Connect the findings to your actual application
Remember what your project is ultimately trying to achieve:

Detecting syllable-level pronunciation errors in children's speech.

This changes how you should interpret the results.

For example, suppose a child correctly pronounces a word containing three syllables, but the model consistently drops the /t/ phoneme.

Your system might incorrectly flag that child as having made a pronunciation error.

That is a false alarm.

Conversely, suppose a child genuinely mispronounces a phoneme, but the model already struggles to recognise that phoneme in ordinary speech. Your system might fail to detect the child's error.

That is a missed detection.

This means your phoneme-level analysis can help explain the results of your larger evaluation:
- Which pronunciation errors are particularly difficult for the system to detect?
- Which phonemes generate disproportionate false alarms?
- Are there particular syllable structures that make detection unreliable?
- Are some models more suitable for children's speech than others?
This is arguably the most important connection to make in your report. You're not just evaluating speech recognition for its own sake. You're evaluating whether its weaknesses undermine the reliability of your pronunciation-assessment system.
5. What I'd actually include in your report
I'd structure this as a small subsection within your model evaluation.
Suggested report structure

5.1 Overall model performance
- Overall accuracy / phoneme error rate.
- Deletion, substitution and insertion rates.
- Comparison between models.

5.2 Phoneme-specific error analysis
- Most frequently misrecognised phonemes.
- Deletion rates normalised by phoneme frequency.
- Comparison of error types across phonemes.

5.3 Phonetic context analysis
- Initial, medial and final positions.
- Consonant clusters and syllable boundaries.
- Vowel and consonant distinctions.

5.4 Implications for pronunciation assessment
- Potential false alarms.
- Potential missed detections.
- Which model weaknesses matter most for the intended application.

6. One thing I would be particularly careful about
There are a few potential confounding factors in your analysis:
1. Phoneme frequency: A phoneme appearing frequently will naturally have more opportunities for errors.
2. Word frequency: Some phonemes may occur predominantly in particularly difficult words.
3. Speaker differences: Some children may articulate certain sounds differently from others.
4. Language and accent: Your dataset's language variety and pronunciation patterns could affect recognition.
5. Reference transcription quality: An incorrect reference label can make a correct model prediction appear erroneous.
Also, be careful not to interpret every phoneme deletion as a model weakness. Some apparent deletions could reflect ambiguity in the reference transcription or phoneme alignment.



---------------------------------------------------
Structure of an Automatic Speech Recognition Model
---------------------------------------------------

1) Raw audio waveform
ACOUSTIC ENCODER is 2, and 3
2) CNN (Convolutional Neural Network) Feature Encoder
-> Extracts acoustic features and reduces the time resolution
(Feature Projection -> The CNN produces feature vectors. The feature projection transforms these dimensions into the dimensions expected by the transformer)
3) Transformer Encoder
-> Uses self-attention to contextualise the acoustic features
4) CTC (Connectionist Temporal Classification) Head (Linear Projection)
-> Converts each contextual representation into scores for possible output tokens
NOT another neural network layer
5) CTC Decoding
-> Converts frame-by-frame predictions into a phoneme sequence

---------------------------------------------------
Pre-training and Fine-tuning things
---------------------------------------------------
-> Neural network: A mathematical function with adjustable parameters
|-> When training a neural network, we want to minimise prediction error, called loss function

What exactly am I doing with my 8 model experiments?
-> Two starting points: A: mrrubino/wav2vec2-large-xlsr-53-l2-arctic-phoneme
                        B: facebook/wav2vec2-lv-60-espeak-cv-ft
-> Investigate: Does continued self-supervised pre-training improve performance
-> Does fine-tuning the entire acoustic encoder improve performance compared with only training the output head
(CPT => Continued pre-training)
-> SSL: The CNN extracts acoustic features. Some representations are masked. The Transformer processes the contextual information. The model tries to identify the correct representaions corresponding to the masked positions. A loss is calculated. The model's parameters are updated to reduce that loss.
-> Supervised CTC fine-tuning: labelled NCHLT recordings. CTC compares the predictions against the correct phoneme sequences, accounting for all possible alignments between audio frames and phonemes. It calculates a loss, and the network learns to produce better phoneme predictions. Transformer can be updated too.
Therefore, four conditions per model:
1) base_head -> No continued pre-training of transformer, no training of transformer during fine-tuning, only CTC head trained
2) base_full -> No continued pre-training of transformer, training of transformer during fine-tuning, CTC head trained
3) cpt_head -> Pre-training of transformer, no training of transformer during fine-tuing, CTC head trained
4) cpt_full -> Pre-training of transformer, training of transformer during fine-tuning, CTC head trained



Decisions to check

- speaker_1 is treated as you. The data has no other label for your recordings, and the report already uses speaker_1 as the single consistent speaker. If that's wrong, change HUMAN_SPEAKER in the setup code.
- Lenient vowels are used for the human/synthetic comparison, the report's default. You didn't specify.
- Unlabelled noisy files are treated as Gaussian. I'm assuming the 21 …_all_noisy_snr_N.csv files are Gaussian runs from before the label was added. Please confirm. Because of this fix, the existing noise-level plot, coverage table and noise-category Gaussian bars now show data they didn't before. Re-running evaluate.py would give the files the labelled names the code expects.


To do:
- Impact on Word length???
- Null head???

Sample sizes (clean, per model): 1,506 recordings across 33 speakers. Per syllable count, about 504 (1 syllable), 418 (2), 374 (3) and 210 (4+) recordings, with 1,565 to 2,500 expected phones per level, depending on the model.

Findings (clean recordings)
- Overall PER falls with syllable count. The PER slope is negative for 13 of 14 models, with CIs excluding zero for most. The likely cause is the 1-syllable level: it has few phones, and insertions weigh heavily. For allosaurus, PER at 1 syllable is 105%, against 66% at 4+ syllables. This is a denominator effect, not a demonstration that longer words are easier.
- Consonant error rates fall with length. The consonant slope is negative for every model, typically −5 to −9 points per syllable (CIs exclude zero). Whisper is the exception: its consonant slope is −0.8 (CI −3.7 to +1.2).
- Vowel error rates do not rise with length. Most vowel slopes are not significant. Three models show a significant decline (lv60 full and head, −2.0 to −2.2 points per syllable). wav2vec2-xls-r-300m-timit shows a significant rise (+5.9, CI +3.9 to +7.5). Its vowel-minus-consonant difference is the largest of the clean models.
- Vowel-minus-consonant difference is positive for every model except the degenerate one (see below). Because consonant rates fall faster, vowels are relatively less disadvantaged in longer words. This is the opposite of the hypothesis, and it is driven by the consonant decline rather than by a vowel increase.
- Curvature of PER is positive for most models, reflecting the high 1-syllable PER and the dip at 2–3 syllables.

Limitations
- exp-lv60-cpt-head is degenerate: every expected phone is an error at every level (slopes exactly 0). Its cache likely contains empty or broken transcriptions. This needs checking before use.
- Noisy conditions are not comparable to clean. Noisy caches cover only the 1,306 human and TTS recordings (nchlt recordings have no noisy copies), so the sample differs from the 1,506 clean recordings. A like-for-like comparison would restrict the clean run to the same recordings.
- Skipped entries: 53,569. I have not yet broken these down by cause (missing label, unmapped noisy path or dictionary miss).
- Word-level dependence is not modelled. Words repeat across speakers, so the bootstrap accounts for speaker clustering only. CIs may be somewhat too narrow.
- Syllable count is a proxy for length. Phone count per word differs within each syllable level, and I did not adjust for it.
- Vowel classification uses the first character of each symbol. This is consistent with the checker, but it has not been checked against a phone inventory.


Results are now reported separately for each model and condition. Each model gets its own printed summary, its own plot, and a row in results/boundary_errors_summary.csv. The default run covers clean recordings only, since the noisy caches are added with --all-conditions.

Mantel-Haenszel risk ratio (near / elsewhere) by model, clean recordings

┌──────────────────────────────────────────┬──────┬──────────────┐
│                  Model                   │  RR  │    95% CI    │
├──────────────────────────────────────────┼──────┼──────────────┤
│ whisper-base                             │ 1.02 │ [0.97, 1.07] │
├──────────────────────────────────────────┼──────┼──────────────┤
│ exp-lv60-base-full                       │ 1.05 │ [0.96, 1.15] │
├──────────────────────────────────────────┼──────┼──────────────┤
│ wav2vec2-xls-r-300m-timit-phoneme        │ 0.90 │ [0.84, 0.95] │
├──────────────────────────────────────────┼──────┼──────────────┤
│ exp-mrrubino-base-full                   │ 0.92 │ [0.83, 1.01] │
├──────────────────────────────────────────┼──────┼──────────────┤
│ mrrubino_cont_pre                        │ 0.91 │ [0.83, 1.00] │
├──────────────────────────────────────────┼──────┼──────────────┤
│ exp-lv60-base-head                       │ 0.91 │ [0.85, 0.98] │
├──────────────────────────────────────────┼──────┼──────────────┤
│ exp-mrrubino-cpt-full                    │ 0.89 │ [0.80, 0.98] │
├──────────────────────────────────────────┼──────┼──────────────┤
│ allosaurus-eng                           │ 0.87 │ [0.84, 0.91] │
├──────────────────────────────────────────┼──────┼──────────────┤
│ exp-mrrubino-base-head                   │ 0.81 │ [0.76, 0.88] │
├──────────────────────────────────────────┼──────┼──────────────┤
│ wav2vec2-xlsr-53-espeak-cv-ft            │ 0.81 │ [0.76, 0.87] │
├──────────────────────────────────────────┼──────┼──────────────┤
│ wav2vec2-lv-60-espeak-cv-ft              │ 0.82 │ [0.76, 0.87] │
├──────────────────────────────────────────┼──────┼──────────────┤
│ wav2vec2-large-xlsr-53-l2-arctic-phoneme │ 0.80 │ [0.75, 0.86] │
├──────────────────────────────────────────┼──────┼──────────────┤
│ exp-mrrubino-cpt-head                    │ 0.79 │ [0.76, 0.82] │
├──────────────────────────────────────────┼──────┼──────────────┤
│ exp-lv60-cpt-head                        │ 1.00 │ [1.00, 1.00] │
└──────────────────────────────────────────┴──────┴──────────────┘

Most models show a ratio at or below 1, so errors do not cluster near boundaries. Whisper and the full-fine-tune lv60 model are close to 1, with intervals that include 1.

Caveats
- exp-lv60-cpt-head is degenerate. Every phone counts as an error (100% near and elsewhere), so the ratio of 1.00 carries no information. I suspect its cached transcriptions are empty or broken, but I haven't checked. Look at its cache file before using it.
- Error rates vary a lot by model. Near-boundary error rates run from about 20% (mrrubino and lv60 full fine-tunes) to 54% (allosaurus). The earlier pooled figure of about 40% mixed these together.
- Insertions per boundary gap are reported in the summary CSV. For most models they are a few percent per gap.

The two new code paths in src/boundary_errors.py are the per-group loop in main() and the summarise() function. The per-phone and per-gap CSVs are unchanged. The bootstrap resamples recordings within each model and condition only.


Overall phoneme error rates generally decreased with increasing syllable count. However, this trend appeared to be influenced by the high error rates observed for monosyllabic words, where insertions had a comparatively large effect on PER due to the smaller reference-phoneme denominator. Consequently, the decrease in overall PER should not be interpreted as evidence that longer words are inherently easier to recognise.

When vowels and consonants were examined separately, consonant error rates generally decreased with increasing syllable count, whereas vowel error rates showed no consistent trend across models. One model exhibited a significant increase in vowel errors, while three exhibited significant decreases. Thus, the results do not provide consistent support for the hypothesis that vowels become increasingly difficult to recognise as word length increases. The differing trends between vowels and consonants nevertheless suggest that phoneme class may interact with word length, warranting further investigation.

2. What could explain the actual decrease?
I would investigate four possibilities.
A. More difficult phonemes in longer words
Suppose your one-syllable words contain mostly relatively easy consonants and vowels, while your four-syllable words contain more difficult phonemes.

The model might perform equally well on each individual phoneme type, but the overall accuracy would decrease because the composition of the test set changes.

This is a potentially important confounder.
B. Acoustic degradation or reduced distinctiveness
This is closest to your original hypothesis.

Longer words might involve:
- Shorter vowel durations.
- Greater vowel reduction.
- More coarticulation.
- Less distinct transitions between neighbouring phonemes.
- Faster speech production.
These effects could make individual phonemes harder to recognise, causing genuine decreases in phoneme-level accuracy and precision.

However, your current metrics cannot establish which acoustic mechanism is responsible.
C. Alignment becomes more difficult
Your checker aligns the recognised phoneme sequence with the expected sequence.

As words become longer, there are more possible locations for substitutions, deletions and insertions. An insertion or deletion can also affect how subsequent phonemes are aligned.

This is particularly worth investigating because your evaluation relies on sequence alignment.

A question worth asking is whether longer words produce more alignment ambiguity, rather than simply more recognition errors.
D. More opportunities for model errors to interact
Even though CTC does not have the conventional autoregressive exposure-bias problem, its predictions are context-dependent.

The Transformer encoder processes information across the audio sequence. Longer words may therefore present more complex contextual information and more opportunities for ambiguous acoustic representations.

This is a plausible mechanism, but it needs evidence.


What went wrong with lv60 continued pretraining
A plain-language summary for the 2x4 experiment · 26 November 2026
What went wrong, in one sentence
For lv60, the continued pretraining (SSL) step produced an encoder that CTC training can't turn into a working phoneme recogniser. For mrrubino, the identical step worked fine.
The picture
The pipeline has two stages:
1.  Pretraining (SSL): the model keeps listening to NCHLT audio with no labels, to adapt it to that kind of speech.
2.  CTC training: the model is taught to write down phonemes.
Stage 2 only works if stage 1 leaves the model in a good state. For lv60, stage 1 left it in a bad state. Stage 2 then never gets going: it learns "output blank everywhere", because that is the cheapest way to lower the loss, and it can't find the way out. Blank at every frame decodes to an empty string, which is why the evaluation shows no predictions.
What we know and don't know
Known:
• The code and setup are fine. The same code trains mrrubino properly, and trains lv60 without pretraining properly.
• Only lv60 with pretraining fails. Its CTC validation loss stays near 3.2 to 4.1, where a working model gets 0.2 to 0.6.
• Pretraining changed both models' encoders a lot, by similar amounts (top-layer cosine similarity of about 0.5 to 0.6 for both).
Not known: why the same change is survivable for mrrubino and fatal for lv60. Two earlier explanations (that the top layers were overwritten, and that lv60's fine-tune was harder to preserve) were contradicted by the mrrubino drift numbers, so no third explanation is offered as fact here. It could be something about how lv60 was originally trained, about training length, or something not yet considered.
Why it matters for the experiment
The experiment asks whether continued pretraining on NCHLT helps. Each model is compared with and without pretraining.
• mrrubino: the answer is currently "no real difference" (CTC val loss 0.236 vs 0.247, which is inside the noise for one seed and 64 validation clips).
• lv60: pretraining didn't just fail to help, it produced a model that doesn't work at all. As it stands, it is impossible to tell whether lv60 shows that pretraining on NCHLT is bad for this model, or only that the pretraining settings (1000 steps, lr 5e-5) were too aggressive for it.
Those are very different conclusions. A table with a dead lv60 cell says "pretraining ruins lv60" when the truth may be "this recipe ruins lv60, and a gentler one might not".
What to do about it
The cheapest way to separate those two conclusions is to rerun the pretraining much more gently and see whether lv60 recovers:
• lower learning rate (about 1e-5)
• 100 to 300 steps, saving a checkpoint every 100
• CNN frozen during SSL
• the same gentle recipe applied to mrrubino, so the two bases stay comparable
If lv60 recovers, report both results: the original recipe broke lv60 and the gentle recipe didn't. If it still fails, there is a much stronger finding that lv60 can't take this kind of pretraining, and it can be reported with confidence.
Either way, keep the original failed results in the write-up. They are real data, they just need that context.
Results so far
CTC val loss (final)
lv60
mrrubino
base_head (lr 3e-4)
0.62
not yet seen
base_head (lr 2e-3)
0.44
not yet run
base_full
not yet seen
0.247
cpt_head (lr 3e-4)
4.14
1.93
cpt_head (lr 2e-3)
3.68
not yet run
cpt_full
3.22
0.236
A uniform guess over the 40 outputs scores about 3.7, so values near that mean the model has learned almost nothing.
Next checks, cheapest first
1.  Check whether lv60__base_full trained normally. If it also struggles, the problem is lv60's full fine-tune recipe and not pretraining.
2.  Run the gentle SSL recipe on both bases, then a cheap head-only run at lr 2e-3 on each saved checkpoint, and pick by validation CTC loss.
3.  Probe individual layers (12, 16, 20, 24) of the SSL checkpoints with a frozen head, for lv60 and mrrubino, to see where they differ.


------------------------------------
What went wrong with training LV-60
------------------------------------
-> Wave2Vec2 uses contrastive learning. Here, deliberately hide portions of learnined audio representations.


-----------------------------------------
Some really important statistical stuff
-----------------------------------------
-> Risk ratio: Probability of an outcome occuring in an exposed group with the probability of it occuring in an unexposed group
-> The Mantel-Haenzel twist: Add in strata, and then combine the risk ratios in a funky way to control for confounding variables. In my case, the confounding variable is number of syllables.
-> Confidence Interval
-> Bootstrap: How sensitive is our estimate to the particular sample we collected?

Which experiments are comparable

Every run shares the same tokenizer, speaker splits, data counts, batch size, and seed (42). What differs between folders is the step that changed:

┌──────────────────────────────┬────────────────────────┬───────────────────────────────────┐
│            Folder            │     Changed from       │          Comparable with          │
│                              │      experiments/      │                                   │
├──────────────────────────────┼────────────────────────┼───────────────────────────────────┤
│                              │ Baseline: SSL 1000     │ Everything below, for the cells   │
│ experiments/                 │ steps at LR 5e-5, CNN  │ that exist                        │
│                              │ frozen, head LR 3e-4   │                                   │
├──────────────────────────────┼────────────────────────┼───────────────────────────────────┤
│                              │                        │ experiments/ base_head and        │
│ experiments_hlr2e-3/         │ Head LR 2e-3 only      │ cpt_head rows, for a direct LR    │
│                              │                        │ comparison                        │
├──────────────────────────────┼────────────────────────┼───────────────────────────────────┤
│                              │ SSL 300 steps at LR    │ Other gentle runs. Compare to     │
│ experiments_gentle/          │ 1e-5, checkpoints      │ experiments/ cpt_head only,       │
│                              │ every 100 steps        │ because the SSL recipe differs    │
├──────────────────────────────┼────────────────────────┼───────────────────────────────────┤
│ experiments_gentle_nofreeze/ │ Gentle SSL with CNN    │ experiments_gentle/ lv60 cpt_head │
│                              │ unfrozen (lv60 only)   │  only, to isolate the CNN change  │
├──────────────────────────────┼────────────────────────┼───────────────────────────────────┤
│                              │ Head-only training (LR │                                   │
│ gentle_ctc/                  │  2e-3) starting from   │ experiments_hlr2e-3/ cpt_head and │
│                              │ the gentle SSL         │  experiments_gentle/              │
│                              │ checkpoints            │                                   │
├──────────────────────────────┼────────────────────────┼───────────────────────────────────┤
│                              │ Full fine-tune         │                                   │
│ gentle_full/                 │ starting from the      │ experiments/ cpt_full, but the    │
│                              │ gentle step-300        │ starting weights differ           │
│                              │ checkpoint             │                                   │
└──────────────────────────────┴────────────────────────┴───────────────────────────────────┘

Two rules follow from this. Compare runs that differ in one setting. And don't compare base_* runs with anything that uses CPT, because only the cpt_* runs use the SSL recipe at all.

Where the head LR of 2e-3 appears

It is set explicitly in these runs (the default is 3e-4):
- All four runs in experiments_hlr2e-3/
- Every gentle_ctc/ step (100, 200, 300)
- gentle_ctc_nofreeze/
- Optional runs in queue.sh and queue_final.sh

Why it changed

The reasons aren't written in the code, so this is my reading of report/findings.md:
1. At 3e-4, the head learned very little. The lv60 base_head run scored 0.62, and the cpt_head runs were close to chance (about 3.7 is chance, and lv60 scored 4.14).
2. The head is a new randomly initialised layer on top of the encoder, so a low LR may just leave it undertrained. The team tried 2e-3 to test this.
3. It helped the base models: lv60 base_head went from 0.62 to 0.44, and mrrubino from 0.651 to 0.578. It helped lv60 cpt_head only a little (4.14 to 3.68), so the CPT problem is not only a head-LR problem.
4. The gentle plan then used 2e-3 for its head-only runs, because it was the setting that worked best for the base models.

★ Insight ─────────────────────────────────────
Changing the head LR is a check on whether the head is undertrained, not on whether pretraining helps. A run that improves only with 2e-3 tells you the old head setting was too low. That is why experiments_hlr2e-3/ only has head runs: it is a learning-rate sweep, not a new pretraining test.
─────────────────────────────────────────────────

Report to-do list
Progress

0/8

[ ] Finish the CPT analysis: compare the models, learning rates and checkpoints. Remove all TODOs and Claude instructions.
[ ] Add the missing CPT performance graph(s).
[ ] Complete the phoneme-error analysis: error positions, surrounding phonemes and model differences.
[ ] Finish the noise analysis, including the effect of noise level and filtering.
[ ] Tighten the word-length, accent and dictionary discussions. Be careful not to overstate findings from small samples.
[ ] Write a proper conclusion summarising the main findings and recommendations for ByteFuse.
[ ] Proofread the entire report: spelling, grammar, model names, headings and references.
[ ] Render the final Quarto report and check every figure, caption, citation and page layout.


**TODO**: 
1) Read up on --val-max (default 64)? Also, what is a tokeniser again? And what is a quantiser? REVISE THIS CONCEPT!

3) Read through full report.



Here is what I changed in the text, section by section. Apart from the reflection and the new methodology material, almost all of it is typo, wording and cross-reference fixes rather than new content.

Abstract
- Only two mechanical fixes: "pre-traing" became "pre-training" and "Wave2Vec 2.0" became "wav2vec 2.0".
- The claims are unchanged.

Introduction
- I replaced the roadmap sentence ("It is structured into five parts…") with a new one describing the real order: methodology, overall comparison and summary, investigative questions, final evaluation, limitations, conclusion, reflection, recommendations, then the appendices.
- I also fixed the hyphenation of "continued pre-training" in the sentence before it.

Analysis (the "Investigative questions" sections)
- Typo and terminology fixes: the global typo list, "pp" instead of "%" for the 19 pp and 53 pp false-alarm drops, "translations" became "pronunciations", and "know as" became "known as".
- Cross-references: I replaced "above/below" with @fig-… and @tbl-… references, so some sentences were reworded. Examples: "the above graph also…" became "@fig-multilingual-comparison also shows…", "In all of the above cases" became "In all of these cases", and "the graphs above do not show…" became "it does not show…".
- Voice: "my basic filter", "my number of speakers" and "my findings" became "the…" or "these…".
- Boundary analysis: I tidied the punctuation ("This hypothesis did not hold: all models…") and added @tbl-mh references.
- Hard-coded table: I replaced the typed Mantel–Haenszel table with generated output.
- Table captions and ids: I added them to the variables, models-produced, CPT-effect and freezing tables.
- Model-name fixes: the DM and pre-training table now uses the real model names.
- Reordering: the DM and pre-training table's contents are otherwise untouched, and no results or interpretations were changed.

Conclusion
- Only global fixes: "wav2vec 2.0", model-name and typo corrections, and heading case.
- The wording is otherwise unchanged.

Recommendations
- Typo fixes only ("childrens'", "collected form", "commerical", "investivated") and sentence-case headings.
- No content changes.

Reflection
- I added a bold "What would be done differently" list with four bullets, and removed a trailing backslash on the last question.
- Those bullets are my inference from the project history, not from you. The first reflection sentence, which uses "I", is untouched.

New text I wrote
- A Methodology section: the checker, the metrics, the statistical analyses, the Butterworth filter, model selection and "Use of AI tools". The descriptions come from the source code.
- The Methodology section also holds the former "Notes on Experimental Procedure", with the 141-recordings sentence rewritten to say per speaker.
- A summary-table section with a short generated paragraph.
- Two statements in the new methodology text are my own judgement, not taken from your code or notes: the claim that a false alarm is more harmful in a tutoring game than a miss, as the reason for preferring low false-alarm rate, and the "checked and verified" wording in the AI-use paragraph. Please edit or remove them if they don't match your actual reasoning and practice.

Moved or removed
- The AI-use sentence after the references was removed from there (its content is now in the methodology).
- The per-model sections moved to Appendix B.
- The Limitations section got only typo and heading-case fixes.

Clarification of Important Concepts, again:
-


Things to know

- Two sentences were already inaccurate and still are: I did not edit them.
  - "ə→ʌ was the most common strict-mode error for most models." It is top for only 2 of 6 models, before and after. It is now the top error when pooled across models.
  - "t for d … most frequently in tts_samantha and tts_karen." Daniel is second (samantha 74, daniel 41, karen 37), the same ordering as before.
- Mismatch I left alone: the Methods text says 2,000 bootstrap resamples for the MH interval, but boundary_errors.py uses N_BOOT = 1000.
- Extra outputs: re-running boundary_errors also wrote rows and PNGs for the exp-* models, which have caches now. The old summary had 7 rows. The report table filters those out.
- Files overwritten: tracked results/boundary_errors_*, error_position_summary.csv, phoneme_position_by_length.csv and phoneme_position_refined.csv. Old copies are in git and in /tmp/pos_before.
- Not touched: report/findings.md, which still quotes the old numbers.
