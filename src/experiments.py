"""Controlled comparison: 2 starting models x 4 fine-tuning conditions = 8 experiments.

Starting models (BASE_MODELS):
    mrrubino  mrrubino/wav2vec2-large-xlsr-53-l2-arctic-phoneme
    lv60      facebook/wav2vec2-lv-60-espeak-cv-ft

Conditions (CONDITIONS):
    base_head  no continued pre-training; encoder frozen; fresh CTC head
    base_full  no continued pre-training; fresh CTC head; encoder fine-tuned (CNN frozen)
    cpt_head   continued SSL on unlabelled NCHLT train speakers; encoder frozen; fresh head
    cpt_full   continued SSL; fresh head; encoder fine-tuned (CNN frozen)

Every experiment uses the same tokenizer (the mrrubino 40-symbol NCHLT vocabulary, so the
label ids are identical), the same speaker splits (data/experiment_splits.json, created once)
and the same recipe defaults as src/train_mrrubino_cont_pre.py.

Speaker splits:
    test   the 20 speakers in data/nchlt_sample.csv (only used by evaluate.py)
    val    N_VAL_SPEAKERS other speakers from the NCHLT training transcript
    train  everything else in the training transcript
Validation and test speakers are excluded from SSL and CTC training.

Checkpoint selection: SSL validation loss is logged every --eval-every steps, each interval
checkpoint is saved, and the one with the lowest validation loss is used for CTC. CTC keeps the
state with the lowest validation CTC loss in memory and saves only that.

Run one experiment (the reference script is imported, not changed):
    uv run python -m src.experiments --model lv60 --condition cpt_full
    caffeinate -i uv run python -m src.experiments --model mrrubino --condition base_full
Outputs: models/experiments/<model>__<condition>/{ssl/step_N, final/, metrics.json}
Evaluate on the test speakers:  uv run python -m src.evaluate --source nchlt --model exp_lv60_cpt_full
"""

import argparse
import csv
import json
import os

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import random
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import torch
from transformers import AutoConfig, AutoFeatureExtractor, Wav2Vec2ForCTC, Wav2Vec2ForPreTraining, Wav2Vec2Processor
from transformers.models.wav2vec2.modeling_wav2vec2 import _compute_mask_indices, _sample_negative_indices

# Reused from the reference script: NCHLT paths, transcript->label ids, audio streaming, batching
# and the SSL settings. Importing it also applies its numerical fix for the quantizer perplexity.
from src.train_mrrubino_cont_pre import (
    MASK_LENGTH, MASK_PROB, NUM_NEGATIVES, SAMPLE_CSV, SSL_MISSING_OK, TRN_XML,
    Corpus, batch_inputs, batch_stream, transcript_to_ids,
)

BASE_MODELS = {
    "mrrubino": "mrrubino/wav2vec2-large-xlsr-53-l2-arctic-phoneme",
    "lv60": "facebook/wav2vec2-lv-60-espeak-cv-ft",
}
CONDITIONS = {  # condition -> (continued pre-training?, what is trained in the CTC stage)
    "base_head": (False, "head"),
    "base_full": (False, "full"),
    "cpt_head": (True, "head"),
    "cpt_full": (True, "full"),
}
VOCAB_SOURCE = BASE_MODELS["mrrubino"]  # shared NCHLT label vocabulary (40 symbols)
SPLIT_PATH = Path("data/experiment_splits.json")
EXP_ROOT = Path("models/experiments")
N_VAL_SPEAKERS = 10
SPLIT_SEED = 42
EVAL_MASK_SEED = 1234  # SSL validation uses the same masks at every evaluation

# Named recipes from the earlier queue scripts (queue_gentle.sh, queue_final.sh). Each one changes
# only the settings listed, and writes to its own folder so it can't overwrite the original 8.
#   gentle            SSL 300 steps at LR 1e-5, eval every 100, CNN frozen; CTC head LR 2e-3
#   gentle_nofreeze   as gentle, but the CNN is NOT frozen during SSL
#   hlr2e-3           original recipe, CTC head LR 2e-3 only
# Run a whole variant with a shell loop, e.g.
#   for m in lv60 mrrubino; do for c in base_head base_full cpt_head cpt_full; do
#     uv run python -m src.experiments --model $m --condition $c --variant gentle; done; done
VARIANTS = {
    "default": {},
    "gentle": {"ssl_steps": 300, "eval_every": 100, "ssl_lr": 1e-5, "freeze_cnn": True,
               "ctc_lr_head": 2e-3, "out_root": Path("models/experiments_gentle")},
    "gentle_nofreeze": {"ssl_steps": 300, "eval_every": 100, "ssl_lr": 1e-5, "freeze_cnn": False,
                        "ctc_lr_head": 2e-3, "out_root": Path("models/experiments_gentle_nofreeze")},
    "hlr2e-3": {"ctc_lr_head": 2e-3, "out_root": Path("models/experiments_hlr2e-3")},
}


def get_splits() -> dict:
    """Speaker lists, created once and then reused by every experiment."""
    if SPLIT_PATH.exists():
        return json.loads(SPLIT_PATH.read_text(encoding="utf-8"))
    test = sorted({r["speaker_id"] for r in csv.DictReader(SAMPLE_CSV.open(encoding="utf-8"))})
    train_pool = sorted(s.get("id") for s in ET.parse(TRN_XML).getroot().iter("speaker"))
    candidates = [s for s in train_pool if s not in test]
    val = sorted(random.Random(SPLIT_SEED).sample(candidates, N_VAL_SPEAKERS))
    splits = {"test": test, "val": val, "train": [s for s in candidates if s not in val]}
    SPLIT_PATH.write_text(json.dumps(splits, indent=2), encoding="utf-8")
    return splits


def items_by_speaker(speakers: set[str]) -> dict[str, list[tuple[str, str]]]:
    """speaker -> [(zip entry name, transcript)] for the given training-transcript speakers."""
    out: dict[str, list[tuple[str, str]]] = {}
    for spk in ET.parse(TRN_XML).getroot().iter("speaker"):
        if spk.get("id") in speakers:
            out[spk.get("id")] = [(rec.get("audio"), rec.findtext("orth").strip().lower())
                                  for rec in spk.iter("recording")]
    return out


def items_for(speakers: set[str]) -> list[tuple[str, str]]:
    return [item for items in items_by_speaker(speakers).values() for item in items]


def balanced_sample(pools: dict[str, list], n: int) -> list:
    """Deterministic, speaker-balanced selection: round-robin over speakers (sorted by id), taking
    each speaker's items in sorted order, until n items. Every speaker contributes about equally."""
    queues = {s: sorted(v) for s, v in sorted(pools.items())}
    out: list = []
    longest = max((len(v) for v in queues.values()), default=0)
    for i in range(longest):
        for v in queues.values():
            if len(out) < n and i < len(v):
                out.append(v[i])
    return out


def labelled(items, vocab) -> list[tuple[str, list[int]]]:
    """Keep only utterances whose words are all in CMUdict, as the reference script does."""
    out = []
    for name, text in items:
        ids = transcript_to_ids(text, vocab)
        if ids is not None:
            out.append((name, ids))
    return out


def make_labels(batch, device):
    max_len = max(len(ids) for _, ids in batch)
    labels = torch.full((len(batch), max_len), -100, dtype=torch.long)
    for i, (_, ids) in enumerate(batch):
        labels[i, :len(ids)] = torch.tensor(ids)
    return labels.to(device)


def ssl_loss(model, processor, corpus, names, device):
    """One wav2vec2 contrastive forward pass with fresh masks (same recipe as the reference)."""
    x, att = batch_inputs(processor, corpus, names, device)
    B, L = x.shape
    T = int(model._get_feat_extract_output_lengths(L))
    feat_len = model._get_feat_extract_output_lengths(att.sum(-1)).cpu()
    feat_attn = (torch.arange(T)[None, :] < feat_len[:, None]).long()
    mask = _compute_mask_indices((B, T), MASK_PROB, MASK_LENGTH, attention_mask=feat_attn, min_masks=2)
    negatives = _sample_negative_indices((B, T), NUM_NEGATIVES, mask_time_indices=mask)
    return model(
        x, attention_mask=att,
        mask_time_indices=torch.tensor(mask, dtype=torch.bool, device=device),
        sampled_negative_indices=torch.tensor(negatives, device=device),
    )


@torch.no_grad()
def eval_ssl(model, processor, corpus, names, batch_size, device) -> float:
    model.eval()
    model.set_gumbel_temperature(0.5)
    rng_state = np.random.get_state()
    np.random.seed(EVAL_MASK_SEED)  # identical masks at every evaluation, so losses are comparable
    total, n = 0.0, 0
    for k in range(0, len(names), batch_size):
        chunk = names[k:k + batch_size]
        total += ssl_loss(model, processor, corpus, chunk, device).loss.item() * len(chunk)
        n += len(chunk)
    np.random.set_state(rng_state)
    model.train()
    return total / n


def set_train_modes(model, mode: str) -> None:
    """Train mode for the model; in head-only runs the frozen acoustic encoder is put in eval mode
    (dropout off), while the CTC head stays in train mode."""
    model.train()
    if mode == "head":
        model.wav2vec2.eval()


def assert_modes(model, mode: str) -> dict:
    """Check the modes actually in effect. Raises if a head-only encoder is in training mode."""
    enc_training = any(m.training for m in model.wav2vec2.modules())
    head_training = model.lm_head.training
    if head_training is not True or (mode == "head" and enc_training) or (mode == "full" and not enc_training):
        raise RuntimeError(f"Wrong train/eval modes for mode={mode}: encoder training={enc_training}, head training={head_training}")
    return {"encoder_training": enc_training, "head_training": head_training}


@torch.no_grad()
def eval_ctc(model, processor, corpus, examples, batch_size, device, mode: str) -> float:
    model.eval()
    total, n = 0.0, 0
    for k in range(0, len(examples), batch_size):
        batch = examples[k:k + batch_size]
        x, att = batch_inputs(processor, corpus, [name for name, _ in batch], device)
        total += model(x, attention_mask=att, labels=make_labels(batch, device)).loss.item() * len(batch)
        n += len(batch)
    set_train_modes(model, mode)
    return total / n


def load_ssl(base: str, args) -> tuple:
    """Wav2Vec2ForPreTraining from a CTC checkpoint, with every SSL-only component initialised
    explicitly. Returns (model, report) where report lists what came from the checkpoint and what is new."""
    model, info = Wav2Vec2ForPreTraining.from_pretrained(base, output_loading_info=True)
    missing = sorted(info["missing_keys"])
    not_expected = [k for k in missing if not k.startswith(SSL_MISSING_OK)]
    if not_expected:
        raise RuntimeError(f"Encoder weights did not load: {not_expected[:5]}")
    with torch.no_grad():
        # the new SSL components, each initialised on purpose (not left to whatever HF did)
        model.quantizer.weight_proj.weight.normal_(mean=0.0, std=args.quantizer_init_std)  # small: keeps softmax soft
        model.quantizer.weight_proj.bias.zero_()
        model.quantizer.codevectors.uniform_(-1.0, 1.0)  # same range as HF's _init_weights (init.uniform_)
        for lin in (model.project_hid, model.project_q):  # standard Linear init, re-applied explicitly
            lin.reset_parameters()
    encoder_keys = [k for k in model.state_dict() if k.startswith("wav2vec2.")]
    report = {
        "checkpoint": base,
        "retained_from_checkpoint": {"encoder_tensors": len(encoder_keys) - len([k for k in missing if k.startswith("wav2vec2.")]),
                                     "all_loaded_tensors": len(model.state_dict()) - len(missing)},
        "newly_initialised": missing,
        "unused_from_checkpoint": sorted(info["unexpected_keys"]),
    }
    return model, report


def run_ssl(args, processor, train_names, val_names, ssl_dir: Path, log: dict, save) -> Path:
    """Continued self-supervised pre-training from the starting checkpoint. Returns the best step dir."""
    device = "cpu"
    model, report = load_ssl(BASE_MODELS[args.model], args)
    log["ssl_load"] = report
    print(f"SSL init: {len(report['newly_initialised'])} tensors new ({report['newly_initialised']}); "
          f"encoder tensors retained: {report['retained_from_checkpoint']['encoder_tensors']}")
    model.to(device).train()
    if args.freeze_cnn:
        model.freeze_feature_encoder()
        log["ssl_cnn_frozen"] = True
    corpus = Corpus()
    ssl_dir.mkdir(parents=True, exist_ok=True)
    processor.save_pretrained(ssl_dir)

    opt = torch.optim.AdamW(model.parameters(), lr=args.ssl_lr, weight_decay=0.01)
    warmup = max(1, int(0.1 * args.ssl_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min((s + 1) / warmup, max(0.0, (args.ssl_steps - s) / (args.ssl_steps - warmup + 1))))
    stream = batch_stream(train_names, args.batch_size, random.Random(args.seed))
    history = []
    for step in range(args.ssl_steps):
        model.set_gumbel_temperature(max(0.5, 2.0 - 1.5 * step / max(1, args.ssl_steps)))
        loss = ssl_loss(model, processor, corpus, next(stream), device).loss
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite SSL loss at step {step}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step(); sched.step(); opt.zero_grad(set_to_none=True)

        if (step + 1) % args.eval_every == 0 or step == args.ssl_steps - 1:
            val = eval_ssl(model, processor, corpus, val_names, args.batch_size, device)
            model.save_pretrained(ssl_dir / f"step_{step + 1}")
            history.append({"step": step + 1, "train_loss": loss.item(), "val_loss": val})
            print(f"[ssl {step + 1}/{args.ssl_steps}] train {loss.item():.3f}  val {val:.3f}")
            best = min(history, key=lambda h: h["val_loss"])
            log["ssl"] = {"history": history, "best_step": best["step"], "best_val_loss": best["val_loss"]}
            save()

    best = min(history, key=lambda h: h["val_loss"])
    # Storage: keep the best and the latest SSL checkpoint; delete the other interval checkpoints.
    keep = {h["step"] for h in history}
    for h in history:
        if h["step"] not in keep:
            shutil.rmtree(ssl_dir / f"step_{h['step']}", ignore_errors=True)
    log["ssl"] = {"history": history, "best_step": best["step"], "best_val_loss": best["val_loss"],
                  "kept_checkpoints": sorted(keep)}
    print(f"SSL best checkpoint: step {best['step']} (val {best['val_loss']:.3f}); kept steps {sorted(keep)}")
    return ssl_dir / f"step_{best['step']}"


def run_ctc(args, processor, train_ex, val_ex, init: str, mode: str, out_dir: Path, log: dict,
            vocab_size: int, pad_id: int, save) -> None:
    device = "cpu"
    model, info = Wav2Vec2ForCTC.from_pretrained(
        init, vocab_size=vocab_size, pad_token_id=pad_id, ctc_loss_reduction="mean",
        ctc_zero_infinity=True, ignore_mismatched_sizes=True, output_loading_info=True)
    not_expected = [k for k in info["missing_keys"] if not k.startswith("lm_head")]
    if not_expected:
        raise RuntimeError(f"Encoder weights missing from {init}: {not_expected[:5]}")
    # The experiments need a FRESH head. For mrrubino the 40-symbol head matches the checkpoint and
    # would load the original L2-ARCTIC head, so it is re-initialised explicitly here.
    with torch.no_grad():
        model.lm_head.weight.normal_(mean=0.0, std=model.config.initializer_range)
        model.lm_head.bias.zero_()
    log["ctc_load"] = {"randomly_initialised": sorted(info["missing_keys"]) + ["lm_head (re-initialised)"],
                       "discarded_size_mismatch": [k for k, _, _ in info["mismatched_keys"]]}

    model.freeze_feature_encoder()  # CNN always frozen, as in the reference recipe
    if mode == "head":  # head-only: the whole acoustic encoder (projection + Transformer) frozen too
        for n, p in model.named_parameters():
            if n.startswith("wav2vec2."):
                p.requires_grad = False
    model.to(device)
    set_train_modes(model, mode)
    log["modes"] = {"start": assert_modes(model, mode)}
    enc = [p for n, p in model.named_parameters() if n.startswith("wav2vec2.") and p.requires_grad]
    head = [p for n, p in model.named_parameters() if n.startswith("lm_head")]
    groups = [{"params": head, "lr": args.ctc_lr_head}]
    if enc:
        groups.append({"params": enc, "lr": args.ctc_lr_encoder})
    log["trainable_params"] = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log["total_params"] = sum(p.numel() for p in model.parameters())

    opt = torch.optim.AdamW(groups, weight_decay=0.0)
    warmup = max(1, int(0.1 * args.ctc_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min((s + 1) / warmup, max(0.0, (args.ctc_steps - s) / (args.ctc_steps - warmup + 1))))
    stream = batch_stream(train_ex, args.batch_size, random.Random(args.seed + 1))
    corpus = Corpus()
    history, best = [], (float("inf"), None, None)
    for step in range(args.ctc_steps):
        batch = next(stream)
        x, att = batch_inputs(processor, corpus, [n for n, _ in batch], device)
        loss = model(x, attention_mask=att, labels=make_labels(batch, device)).loss
        if not torch.isfinite(loss):
            raise RuntimeError(f"CTC loss became {loss.item()} at step {step}; lower the learning rates")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step(); opt.zero_grad()

        if (step + 1) % args.eval_every == 0 or step == args.ctc_steps - 1:
            val = eval_ctc(model, processor, corpus, val_ex, args.batch_size, device, mode)
            assert_modes(model, mode)
            history.append({"step": step + 1, "train_loss": loss.item(), "val_loss": val})
            print(f"[ctc {step + 1}/{args.ctc_steps}] train {loss.item():.3f}  val {val:.3f}")
            if val < best[0]:
                best = (val, {k: t.detach().cpu().clone() for k, t in model.state_dict().items()}, step + 1)
            log["ctc"] = {"history": history, "best_step": best[2], "best_val_loss": best[0]}
            save()

    model.load_state_dict(best[1])
    model.save_pretrained(out_dir / "final")
    processor.save_pretrained(out_dir / "final")
    log["ctc"] = {"history": history, "best_step": best[2], "best_val_loss": best[0]}


def run(args) -> None:
    if args.model not in BASE_MODELS or args.condition not in CONDITIONS:
        raise ValueError(f"Choose --model from {list(BASE_MODELS)} and --condition from {list(CONDITIONS)}")
    use_cpt, mode = CONDITIONS[args.condition]
    out_dir = args.out_root / f"{args.model}__{args.condition}"
    if out_dir.exists() and any(out_dir.iterdir()):  # any earlier output (even a failed run) is protected
        raise FileExistsError(f"{out_dir} already has output; move it or use --out-root")
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    splits = get_splits()
    train_items = items_for(set(splits["train"]))
    assert not set(splits["train"]) & set(splits["val"]) and not set(splits["test"]) & set(splits["train"] + splits["val"])

    # One label vocabulary for every experiment: the mrrubino tokenizer, with the base's own features
    tokenizer = Wav2Vec2Processor.from_pretrained(VOCAB_SOURCE).tokenizer
    processor = Wav2Vec2Processor(
        feature_extractor=AutoFeatureExtractor.from_pretrained(BASE_MODELS[args.model]), tokenizer=tokenizer)
    vocab_size = AutoConfig.from_pretrained(VOCAB_SOURCE).vocab_size  # 40 model outputs
    pad_id = tokenizer.pad_token_id
    vocab = tokenizer.get_vocab()
    train_ex = labelled(train_items, vocab)
    assert all(i < vocab_size for _, ids in train_ex for i in ids), "label id outside the model outputs"
    # Validation: speaker-balanced, deterministic, identical for every experiment (same splits, same vocab)
    val_by_spk = items_by_speaker(set(splits["val"]))
    val_names = balanced_sample(
        {s: [name for name, _ in items] for s, items in val_by_spk.items()}, args.val_max)
    val_ex = balanced_sample(
        {s: labelled(items, vocab) for s, items in val_by_spk.items()}, args.val_max)
    val_ctc_names = [name for name, _ in val_ex]

    log = {"model": args.model, "condition": args.condition, "args": {k: str(v) for k, v in vars(args).items()},
           "speakers": {k: len(v) for k, v in splits.items()},
           "validation_speakers_recordings": {s: len(v) for s, v in val_by_spk.items()},
           "recordings": {"train_labelled": len(train_ex), "train_unlabelled": len(train_items),
                          "val_ssl": len(val_names), "val_ctc": len(val_ex)},
           "val_ssl_names": val_names, "val_ctc_names": val_ctc_names,
           "vocab": {"outputs": vocab_size, "pad_id": pad_id, "tokenizer_entries": len(vocab)}}
    print(f"{args.model}__{args.condition}: {log['recordings']}")

    def save() -> None:  # metrics are written after every evaluation, so they survive a later failure
        (out_dir / "metrics.json").write_text(json.dumps(log, indent=2, default=str), encoding="utf-8")

    try:
        if use_cpt:
            if args.ssl_init:
                init = str(args.ssl_init)
                log["ssl_reused_from"] = init
            else:
                init = str(run_ssl(args, processor, [n for n, _ in train_items], val_names, out_dir / "ssl", log, save))
        else:
            init = BASE_MODELS[args.model]
        if args.ssl_only:
            log["status"] = "ssl_only complete"
            save()
            return
        run_ctc(args, processor, train_ex, val_ex, init, mode, out_dir, log, vocab_size, pad_id, save)
        log["status"] = "complete"
    except Exception as e:
        log["status"] = f"failed: {type(e).__name__}: {e}"
        save()
        raise
    save()
    print(f"Done -> {out_dir / 'final'}")


def apply_variant(args, parser: argparse.ArgumentParser) -> None:
    """Fill in a named variant's settings. A value typed on the command line always wins, so a
    variant can be tweaked (e.g. --ctc-steps 500 --variant gentle) without editing this file."""
    if args.variant == "default":
        return
    defaults = {a.dest: a.default for a in parser._actions}
    for key, value in VARIANTS[args.variant].items():
        if key == "out_root":
            if args.out_root == defaults["out_root"]:
                args.out_root = value
        elif getattr(args, key) == defaults[key]:
            setattr(args, key, value)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, choices=list(BASE_MODELS))
    p.add_argument("--condition", required=True, choices=list(CONDITIONS))
    p.add_argument("--variant", default="default", choices=list(VARIANTS),
                   help="named recipe from VARIANTS (default: the original 8 experiments)")
    p.add_argument("--out-root", type=Path, default=EXP_ROOT)
    p.add_argument("--ssl-steps", type=int, default=1000)
    p.add_argument("--ctc-steps", type=int, default=1500)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--eval-every", type=int, default=200, help="validation interval in steps (SSL and CTC)")
    p.add_argument("--val-max", type=int, default=64, help="validation recordings used per evaluation")
    p.add_argument("--ssl-lr", type=float, default=5e-5)
    p.add_argument("--quantizer-init-std", type=float, default=0.05)
    p.add_argument("--ctc-lr-encoder", type=float, default=3e-5)
    p.add_argument("--ctc-lr-head", type=float, default=3e-4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--ssl-init", type=Path, default=None,
                   help="reuse this SSL checkpoint instead of running SSL (CPT conditions only)")
    p.add_argument("--freeze-cnn", action="store_true", help="freeze the CNN feature encoder during SSL")
    p.add_argument("--ssl-only", action="store_true", help="stop after the SSL stage (CPT conditions only)")
    return p


def main() -> None:
    p = build_parser()
    args = p.parse_args()
    apply_variant(args, p)
    run(args)


if __name__ == "__main__":
    main()
