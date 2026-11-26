import json, sys, torch
from transformers import AutoFeatureExtractor, Wav2Vec2Model
from src.train_mrrubino_cont_pre import Corpus

base_name, ssl_dir, metrics = sys.argv[1:4]
names = json.load(open(metrics))["val_ctc_names"][:20]
fe = AutoFeatureExtractor.from_pretrained(base_name)
a = Wav2Vec2Model.from_pretrained(base_name).eval()
b = Wav2Vec2Model.from_pretrained(ssl_dir).eval()

pa = list(a.feature_extractor.parameters()); pb = list(b.feature_extractor.parameters())
change = sum((p - q).abs().sum() for p, q in zip(pa, pb))
size = sum(p.abs().sum() for p in pa)
print(f"CNN relative change: {(change / size).item():.4f}")

corpus, sums = Corpus(), None
with torch.no_grad():
    for n in names:
        x = fe(corpus.audio(n), sampling_rate=16000, return_tensors="pt").input_values
        ha = a(x, output_hidden_states=True).hidden_states
        hb = b(x, output_hidden_states=True).hidden_states
        s = [torch.nn.functional.cosine_similarity(u, v, dim=-1).mean().item() for u, v in zip(ha, hb)]
        sums = s if sums is None else [p + q for p, q in zip(sums, s)]
for i, v in enumerate(sums):
    print(f"layer {i:2d}: cosine {v / len(names):.3f}")
