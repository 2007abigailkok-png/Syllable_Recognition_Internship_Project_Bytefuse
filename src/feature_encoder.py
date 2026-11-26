import torch
from transformers import Wav2Vec2Model
a = Wav2Vec2Model.from_pretrained("facebook/wav2vec2-lv-60-espeak-cv-ft")
b = Wav2Vec2Model.from_pretrained("models/experiments/lv60__cpt_full/ssl/step_1000")
d = sum((p - q).abs().sum() for p, q in zip(a.feature_extractor.parameters(), b.feature_extractor.parameters()))
print("CNN total abs weight change:", d.item())
