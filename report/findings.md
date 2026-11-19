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
