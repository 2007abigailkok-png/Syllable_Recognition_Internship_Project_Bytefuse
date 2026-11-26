import json, torch
from transformers import AutoFeatureExtractor, Wav2Vec2Model
from src.train_mrrubino_cont_pre import Corpus

BASE = "facebook/wav2vec2-lv-60-espeak-cv-ft"
SSL = "models/experiments/lv60__cpt_full/ssl/step_1000"
names = json.load(open("models/experiments/lv60__cpt_full/metrics.json"))["val_ctc_names"][:20]

fe = AutoFeatureExtractor.from_pretrained(BASE)
base = Wav2Vec2Model.from_pretrained(BASE).eval()
ssl = Wav2Vec2Model.from_pretrained(SSL).eval()
corpus = Corpus()
sums = None
with torch.no_grad():
    for n in names:
        x = fe(corpus.audio(n), sampling_rate=16000, return_tensors="pt").input_values
        hb = base(x, output_hidden_states=True).hidden_states
        hs = ssl(x, output_hidden_states=True).hidden_states
        s = [torch.nn.functional.cosine_similarity(a, b, dim=-1).mean().item() for a, b in zip(hb, hs)]
        sums = s if sums is None else [p + q for p, q in zip(sums, s)]
for i, v in enumerate(sums):
    print(f"layer {i:2d}: cosine {v / len(names):.3f}")
