To Include in Power-Point Presentation:

Page 1: Cover: Animated picture of two South African children chatting under Boabab tree. Must seem wholesome and full of light. It must be clear that they are talking.
Include the title: 'Performance of ASR Models on South African Speech"
Subtitle: 'by Abigail Kok, for Baobab Reader Team, Bytefuse"

(20 seconds)

Page 2: Brief Methodology section
Collected data from various South African speakers, synthetic data and online resources
Investigated wav2vec 2.0 models released by Meta AI, as well as allosaurus model released by OpenAI
(Ran out of Claude tokens on day 2)
Developed a system of determining phoneme errors by comparing heard words to existing pronunciation dictionaries
Dove into various rabbit holes from which I barely emerged

Please predsent Page 2 as a simple methodology diagram

(1 min, 30 seconds)


Page 3:
Impact of continued pre-training and fine-tuning models
CPT vs fine-tuning
Continued Pre-training as well as fine-tuning on two wav2vec 2.0 models
Ended up with three degenerate models, although the others were fairly good
Experimented with various other factors, including fine-tuning scope, CPT or not, CTC head learning rate, whether or not the CNN is frozen during fine-tuning
Loved reading up about all these beautiful things. I can finally explain what a CTC is and the basic architecture of a wav2vec2 model!

(1 min 30 seconds)

Page 4:
Impact of Word Length on model performance
Tested words like dinosaur etc.
Models tended to struggle a bit more with shorter words.
With longer words, the model has a bit more context on the surrounding words and can make more accurate predictions
Insert Figure 17: Phoneme error rate by word length for each model (no noise, lenient vowels, all speakers).

Impact of noise on model performance
Noise was not at all beneficial to model performance
Performance most certainly declined.
However, when I filtered the sound using a Butterworth Band-pass filter, only the no-noise recordings improved.
Was very cool to see.
Possibility is that the band-pass filter removed little enough signal in the no-noise, but too much in the nosiy
Insert Figure 27: Accuracy by noise category for each model at 10 dB SNR: noisy recordings (left) and filtered-noise recordings (right).

(CONDENSE THIS SLIDE, 2 minutes)


Page 5:
What mistakes do models make
Vowel errors (accent influenced, neighbouring consonant influenced)
Velar Assimilation (fast speech often leads to partial velar assimilation)
Weak syllable detection (weak from the start, so may easily be hidden in speech detection)
Insert Figure 32: Catch rate by pronunciation error type and model, for all speakers (left) and speaker_1 only (right) (no noise, lenient vowels).

Model performance variance across certain phonemes
Super super cool to see the exact phoneme mistakes made by models. The beauty is, it often reflects south african speech pattersns, which is so so awesome.
æ for ɛ: This substitution is known as TRAP raising (Chevalier, 2016), in which front vowels (e.g. ‘trap’) are raised (to sound more like the ‘e’ in ‘dress’). This is particularly prevalent in “middle class white speakers of South African English, as well as coloured speakers in the Cape.”
æ for a: This substitution, known as TRAP lowering, is also documented in South Africa, specifically in Capetonians below 30. (Chevalier, 2016)
t for d: This substitution was seen most frequently in tts_samantha, and tts_daniel, the American and British synthetic voices. This pronouncing of /d/ or /t/ as a quick voiced alveolar flap is common in American and variants of British English. (According to the Wikipedia article, ‘Flapping’)

Not directly related to my project, but super cool:
South African Short Vowel Chain Shift
Lexical set	Original sound (RP)	Traditional South African sound	What changed?
TRAP – cat, bad, trap	/æ/ – 'a'	/ɛ/ – 'eh' (like DRESS)	Raised
DRESS – bed, yes, dress	/ɛ/ – 'eh'	/e/ – tighter 'eh', approaching 'ay' without the glide	Raised
KIT – bit, sit, fish	/ɪ/ – short 'i'	/ɪ̈/ – centralised 'i', moving towards 'uh'	Centralised


Has reversed in recent years

(2 minutes)

Page 9:
Model Performance across various speakers
Super super cool to see variation in performance per speaker
(Insert figure Figure 37: Catch rate and false alarm rate of wav2vec2-lv-60-espeak-cv-ft for each human and synthetic speaker (no noise, lenient vowels).)
Accents have an enormous impact on model accuracy.
Kamper et al., 2012

when using multi-accent models for phone prediction, the phone accuracies were as follows:
Afrikaans English (AE): 66.48%
Black South African English (BE): 56.69%
Cape Flats English (CE): 66.34%
White South African English (EE): 73.79%
Indian South African English (IE):64.66%

(1 minute)

Page 10:
Impact of using dictionaries on model performance
This determines the ground truth of predictions.
Used both CMU dict and Lwazi dict.
Apply CMU strictly or leniently, drop rhotic r's in all cases.
Insert Figure 38: Accuracy by model and dictionary (all speakers, no noise, lenient vowels). Axis: share of syllables judged correctly.

(45 seconds)

Page 11:
The final product, exp-hlr2e-3-lv60-base-full
Figure 60: Catch rate, false alarm rate and overall accuracy of exp-hlr2e-3-lv60-base-full in each of its no-noise conditions: all speakers (top panel) and speaker_1 only (bottom panel).
Can show this (includes probability predictions and confidence thresholds)
Table 5: Coverage, catch rate and false alarm rate at each confidence threshold (predicted phonemes only). Counts are the phonemes behind each rate.
Threshold	Coverage	Catch rate	Child-wrong predicted (n)	False alarm rate	Child-correct predicted (n)
≥ 0.50	96.7%	96.2%	416	24.3%	6,701
≥ 0.70	90.4%	96.8%	374	21.6%	6,285
≥ 0.80	83.7%	97.1%	342	20.0%	5,822
≥ 0.90	72.2%	97.0%	264	18.0%	5,054
≥ 0.95	62.8%	97.1%	210	16.2%	4,414
≥ 0.97	55.7%	97.2%	181	14.3%	3,922
≥ 0.98	50.1%	97.1%	171	12.1%	3,518


(NB to minimise false alarms, as opposed to just improving accuracy)

(1 minute)

Page 12:
Many limitations to the investigation
Limited data
Limited traing

What I would do differently:
Spend more time at the beginning on data collection. Ensure that enough data for both training, test and validation is collected.
Read up more on the models being trained. Verify the methods and logic Claude Code proposes to implement, before allowing it to make changes to a file. (I have learnt the hard way that Claude can make glorious mistakes).
Maintain a bibliography throughout the project, to avoid having to reconstruct much of it.
Use Claude Code tokens sparingly.

(1 min 30 seconds)

Page 13:
Page: Reflection:

I learnt:

Machine Learning Basics:
Neural network, ASR (Automatic Speech Recognition), CNN (Convolutional Neural Network), a Transformer and a CTC (Connectionist Temporal Classification) Head?, pre-training and fine-tuning, phone and a phoneme?

Research skills:
experimental design, evalaution, literature

Everything else:
Matplotlib, Licencing?? Apache 2.0 Licence? What is a Creative Commons Attribution 2.5 South Africa License?, Claude Code?

Most importantly:
What is judo? (Shout-out to Charl)
How to use a proper coffee machine? (Many thanks to Emma, Charl, Tarryn and Cobus for their patience!

(1 minute)

Page 15: Animated Picture of baby Boabab tree (fairly chubby truck, big eyes)
Many thanks to everyone for this awesome internship! I would love to see everyone again.

(20 seconds)
