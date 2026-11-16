"""Train the `mrrubino_cont_pre` model: continued self-supervised pretraining on NCHLT,
then phoneme CTC fine-tuning with the same recipe as the baseline mrrubino model.

Stage 1, `ssl`: wav2vec2 contrastive pretraining on UNLABELLED NCHLT audio.
    The transcripts are ignored. Starts from the mrrubino encoder weights.
Stage 2, `ctc`: phoneme CTC fine-tuning. Same character vocabulary as the baseline
    (models/mrrubino/vocab.json) and the same decoding. Labels come from the NCHLT
    transcripts, turned into phonemes with CMUdict, then into the model's IPA characters.

Held out from BOTH stages: every speaker listed in data/nchlt_sample.csv. Those 20
speakers are where the false-alarm test clips come from, so training on them would
make the evaluation optimistic.

Run from the project root:
    uv run python -m src.train_mrrubino_cont_pre --stage all
    uv run python -m src.train_mrrubino_cont_pre --stage all --ssl-steps 2 --ctc-steps 2 --out /tmp/smoke
        (quick end-to-end check; writes somewhere other than models/ so it can't be used by mistake)

Output: models/mrrubino_cont_pre/ (model weights, config and processor).
"""

import os

# CTC loss may not be implemented on Apple's GPU backend yet; fall back to CPU for those ops.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import argparse
import csv
import io
import random
import time
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import numpy as np
import torch
from transformers import Wav2Vec2ForCTC, Wav2Vec2ForPreTraining, Wav2Vec2Processor
from transformers.models.wav2vec2 import modeling_wav2vec2 as w2v
from transformers.models.wav2vec2.modeling_wav2vec2 import _compute_mask_indices, _sample_negative_indices

from src.audio import load_audio
from src.phonemes import pronunciations

BASE = "mrrubino/wav2vec2-large-xlsr-53-l2-arctic-phoneme"
NCHLT_DIR = Path("data/raw/nchlt")
ZIP_PATH = NCHLT_DIR / "nchlt.speech.corpus.eng_1.zip"
TRN_XML = NCHLT_DIR / "nchlt_eng/transcriptions/nchlt_eng.trn.xml"
SAMPLE_CSV = Path("data/nchlt_sample.csv")
DEFAULT_OUT = Path("models/mrrubino_cont_pre")

# ARPAbet (CMUdict) -> the characters the mrrubino model writes. Two conventions matter:
#  - the model never writes schwa "ə": unstressed vowels are "ʌ" (same as the baseline's training labels)
#  - affricates are two characters with a tie bar, "t͡ʃ", and diphthongs are two characters, "aɪ".
ARPA_TO_MRRUBINO = {
    "AA": "ɑ", "AE": "æ", "AH": "ʌ", "AO": "ɔ", "AW": "aʊ", "AY": "aɪ", "EH": "ɛ", "ER": "ɚ",
    "EY": "eɪ", "IH": "ɪ", "IY": "i", "OW": "oʊ", "OY": "ɔɪ", "UH": "ʊ", "UW": "u",
    "B": "b", "CH": "t͡ʃ", "D": "d", "DH": "ð", "F": "f", "G": "ɡ", "HH": "h", "JH": "d͡ʒ",
    "K": "k", "L": "l", "M": "m", "N": "n", "NG": "ŋ", "P": "p", "R": "ɹ", "S": "s", "SH": "ʃ",
    "T": "t", "TH": "θ", "V": "v", "W": "w", "Y": "j", "Z": "z", "ZH": "ʒ",
}

# SSL settings, from the wav2vec2 paper's defaults
MASK_PROB = 0.65
MASK_LENGTH = 10
NUM_NEGATIVES = 100
# Parameters that a continued SSL run does not restore from the checkpoint (see report)
SSL_MISSING_OK = ("quantizer", "project_q", "project_hid")


# ---------- numerical fix for the quantizer's perplexity ----------

def _safe_compute_perplexity(probs: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    """Codevector perplexity with an epsilon inside the log.

    Newer transformers versions use torch.xlogy(p, p). Its backward pass computes p / p, which is
    0 / 0 = NaN as soon as any codevector has a marginal probability of exactly 0 (easy to hit with
    a freshly initialised quantizer sitting on top of a pretrained encoder). The epsilon version
    below is what older transformers releases used and has a finite gradient everywhere.
    """
    if mask is not None:
        mask_extended = mask.flatten()[:, None, None].expand(probs.shape)
        probs = torch.where(mask_extended, probs, torch.zeros_like(probs))
        marginal_probs = probs.sum(dim=0) / mask.sum()
    else:
        marginal_probs = probs.mean(dim=0)
    return torch.exp(-torch.sum(marginal_probs * torch.log(marginal_probs + 1e-7), dim=-1)).sum()


w2v.Wav2Vec2GumbelVectorQuantizer._compute_perplexity = staticmethod(_safe_compute_perplexity)


# ---------- data ----------

def load_items() -> list[tuple[str, str]]:
    """(zip entry name, transcript) for every training-split recording, minus held-out speakers."""
    held_out = {r["speaker_id"] for r in csv.DictReader(SAMPLE_CSV.open(encoding="utf-8"))}
    items, skipped_speakers = [], 0
    for spk in ET.parse(TRN_XML).getroot().iter("speaker"):
        if spk.get("id") in held_out:
            skipped_speakers += 1
            continue
        for rec in spk.iter("recording"):
            items.append((rec.get("audio"), rec.findtext("orth").strip().lower()))
    print(f"Training pool: {len(items)} recordings "
          f"({len(held_out)} held-out speakers excluded, {skipped_speakers} speaker blocks)")
    return items


def transcript_to_ids(text: str, vocab: dict[str, int]) -> list[int] | None:
    """Words -> CMUdict first pronunciation -> model characters -> vocabulary ids.
    Returns None if any word is missing from CMUdict (the whole utterance is skipped)."""
    chars: list[str] = []
    for i, word in enumerate(text.split()):
        try:
            arpa = pronunciations(word)[0]
        except KeyError:
            return None
        if i:
            chars.append(" ")
        for phone in arpa:
            chars.extend(ARPA_TO_MRRUBINO[phone.rstrip("012")])
    unknown = {c for c in chars if c not in vocab}
    if unknown:
        raise ValueError(f"Label characters not in the model vocabulary: {unknown} (in {text!r})")
    return [vocab[c] for c in chars]


class Corpus:
    """Reads clips straight from the NCHLT zip (opened once, never extracted to disk)."""

    def __init__(self):
        self._zip = None

    def audio(self, name: str) -> np.ndarray:
        if self._zip is None:
            self._zip = zipfile.ZipFile(ZIP_PATH)
        with self._zip.open(name) as f:
            return load_audio(io.BytesIO(f.read()), pad_seconds=0.0)


def batch_stream(items: list, batch_size: int, rng: random.Random):
    """Endless shuffled batches, reshuffling each pass over the data."""
    while True:
        order = list(range(len(items)))
        rng.shuffle(order)
        for k in range(0, len(order) - batch_size + 1, batch_size):
            yield [items[i] for i in order[k:k + batch_size]]


def batch_inputs(processor, corpus: Corpus, names: list[str], device: str):
    audio = [corpus.audio(n) for n in names]
    inp = processor.feature_extractor(
        audio, sampling_rate=16_000, padding=True, return_attention_mask=True, return_tensors="pt",
    )
    return inp.input_values.to(device), inp.attention_mask.to(device)


def device_name() -> str:
    return "cpu"


# ---------- stage 1: continued self-supervised pretraining ----------

def run_ssl(args, items: list[str], out_dir: Path) -> Path:
    device = device_name()
    print(f"Using device: {device}")
    model, info = Wav2Vec2ForPreTraining.from_pretrained(BASE, output_loading_info=True)
    missing, unexpected = info["missing_keys"], info["unexpected_keys"]
    not_expected = [k for k in missing if not k.startswith(SSL_MISSING_OK)]
    if not_expected:
        raise RuntimeError(f"Encoder weights did not load: {not_expected[:5]}")
    print(f"SSL: encoder loaded from {BASE}. Randomly initialised (not in checkpoint): "
          f"{len(missing)} tensors, unused from checkpoint: {len(unexpected)} (the CTC head)")

    # The quantizer is new. HF initialises weight_proj with std=1, but its input is the 512-dim CNN
    # output of a pretrained model, so the logits are huge and the softmax saturates (many exact
    # zeros -> collapsed codebook usage). A small std keeps the softmax soft at the start.
    torch.nn.init.normal_(model.quantizer.weight_proj.weight, mean=0.0, std=args.quantizer_init_std)
    torch.nn.init.zeros_(model.quantizer.weight_proj.bias)

    model.to(device).train()
    processor = Wav2Vec2Processor.from_pretrained(BASE)
    corpus = Corpus()

    opt = torch.optim.AdamW(model.parameters(), lr=args.ssl_lr, weight_decay=0.01)
    warmup = max(1, int(0.1 * args.ssl_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min((s + 1) / warmup, max(0.0, (args.ssl_steps - s) / (args.ssl_steps - warmup + 1))),
    )
    stream = batch_stream(items, args.batch_size, random.Random(args.seed))
    opt.zero_grad(set_to_none=True)

    start = time.time()
    for step in range(args.ssl_steps):
        # The quantizer's Gumbel temperature is annealed 2.0 -> 0.5 (as in the wav2vec2 paper)
        model.set_gumbel_temperature(max(0.5, 2.0 - 1.5 * step / max(1, args.ssl_steps)))

        x, att = batch_inputs(processor, corpus, next(stream), device)
        if not torch.isfinite(x).all():
            raise RuntimeError(f"Non-finite audio input at step {step}")

        B, L = x.shape
        T = int(model._get_feat_extract_output_lengths(L))
        feat_len = model._get_feat_extract_output_lengths(att.sum(-1)).cpu()
        feat_attn = (torch.arange(T)[None, :] < feat_len[:, None]).long()
        mask = _compute_mask_indices((B, T), MASK_PROB, MASK_LENGTH, attention_mask=feat_attn, min_masks=2)
        negatives = _sample_negative_indices((B, T), NUM_NEGATIVES, mask_time_indices=mask)

        out = model(
            x,
            attention_mask=att,
            mask_time_indices=torch.tensor(mask, dtype=torch.bool, device=device),
            sampled_negative_indices=torch.tensor(negatives, device=device),
        )
        loss = out.loss
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite SSL loss at step {step}")
        loss.backward()

        # error_if_nonfinite makes this double as the NaN/inf gradient check
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)

        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)

        if step % 20 == 0 or step == args.ssl_steps - 1:
            elapsed = time.time() - start
            print(f"[ssl {step + 1}/{args.ssl_steps}] loss {loss.item():.3f}  "
                  f"grad norm {grad_norm.item():.1f}  "
                  f"codebook perplexity {out.codevector_perplexity.item():.1f}  "
                  f"{elapsed / (step + 1):.2f} s/step")

    ssl_dir = out_dir / "ssl"
    model.save_pretrained(ssl_dir)
    processor.save_pretrained(ssl_dir)
    print(f"SSL done -> {ssl_dir}")
    return ssl_dir


# ---------- stage 2: phoneme CTC fine-tuning (baseline recipe) ----------

def run_ctc(args, items: list[tuple[str, str]], ssl_dir: Path, out_dir: Path) -> Path:
    device = device_name()
    processor = Wav2Vec2Processor.from_pretrained(BASE)
    vocab = processor.tokenizer.get_vocab()
    pad_id = processor.tokenizer.pad_token_id

    # Keep only utterances whose words are all in CMUdict
    examples = []
    for name, text in items:
        ids = transcript_to_ids(text, vocab)
        if ids is not None:
            examples.append((name, ids))
    print(f"CTC: {len(examples)} of {len(items)} utterances have a complete phoneme label")
    if not examples:
        raise RuntimeError("No labelled utterances; check the NCHLT transcripts and CMUdict")

    model = Wav2Vec2ForCTC.from_pretrained(ssl_dir)  # new, randomly initialised CTC head
    # The tokenizer has 42 entries, but the model only has 40 outputs: the tokenizer's <s> and </s>
    # (ids 40, 41) are never output. Labels must stay inside the model's outputs.
    if max(max(ids) for _, ids in examples) >= model.config.vocab_size:
        raise RuntimeError("A label id is outside the model's output size")
    model.config.ctc_loss_reduction = "mean"
    model.config.ctc_zero_infinity = True       # a too-short clip gives 0 loss, not NaN
    model.config.pad_token_id = pad_id          # CTC blank, as in the baseline
    model.freeze_feature_encoder()              # the CNN front end stays fixed, as in the baseline recipe
    model.to(device).train()
    corpus = Corpus()

    encoder = [p for n, p in model.named_parameters() if n.startswith("wav2vec2.") and p.requires_grad]
    head = [p for n, p in model.named_parameters() if n.startswith("lm_head")]
    opt = torch.optim.AdamW([
        {"params": encoder, "lr": args.ctc_lr_encoder},
        {"params": head, "lr": args.ctc_lr_head},
    ], weight_decay=0.0)
    warmup = max(1, int(0.1 * args.ctc_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min((s + 1) / warmup, max(0.0, (args.ctc_steps - s) / (args.ctc_steps - warmup + 1))),
    )
    stream = batch_stream(examples, args.batch_size, random.Random(args.seed + 1))

    start = time.time()
    for step in range(args.ctc_steps):
        batch = next(stream)
        x, att = batch_inputs(processor, corpus, [n for n, _ in batch], device)
        max_len = max(len(ids) for _, ids in batch)
        labels = torch.full((len(batch), max_len), -100, dtype=torch.long)
        for i, (_, ids) in enumerate(batch):
            labels[i, :len(ids)] = torch.tensor(ids)
        loss = model(x, attention_mask=att, labels=labels.to(device)).loss
        if not torch.isfinite(loss):
            raise RuntimeError(f"CTC loss became {loss.item()} at step {step}; lower the learning rates")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step(); opt.zero_grad()

        if step % 20 == 0 or step == args.ctc_steps - 1:
            elapsed = time.time() - start
            print(f"[ctc {step + 1}/{args.ctc_steps}] loss {loss.item():.3f}  "
                  f"{elapsed / (step + 1):.2f} s/step")

    model.save_pretrained(out_dir)
    processor.save_pretrained(out_dir)
    print(f"CTC done -> {out_dir}")
    return out_dir


# ---------- command line ----------

def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", choices=["ssl", "ctc", "all"], default="all")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT, help="where the final model is saved")
    p.add_argument("--ssl-steps", type=int, default=1000)
    p.add_argument("--ctc-steps", type=int, default=1500)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--ssl-lr", type=float, default=5e-5)
    p.add_argument("--quantizer-init-std", type=float, default=0.05,
                   help="std of the new quantizer's weight_proj init (HF default is 1.0, which saturates)")
    p.add_argument("--ctc-lr-encoder", type=float, default=3e-5)
    p.add_argument("--ctc-lr-head", type=float, default=3e-4)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)  # _compute_mask_indices and _sample_negative_indices use numpy's global RNG
    args.out.mkdir(parents=True, exist_ok=True)
    ssl_dir = args.out / "ssl"
    items = load_items()

    if args.stage in ("ssl", "all"):
        run_ssl(args, [name for name, _ in items], args.out)
    if args.stage in ("ctc", "all"):
        if not (ssl_dir / "config.json").exists():
            raise FileNotFoundError(f"Run the ssl stage first: {ssl_dir} is missing")
        run_ctc(args, items, ssl_dir, args.out)


if __name__ == "__main__":
    main()
