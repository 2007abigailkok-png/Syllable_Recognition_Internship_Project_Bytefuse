"""All the phoneme models we evaluate, by short name.

    from src.models import MODELS, load_model
    model = load_model("vitouphy")
    model.transcribe(audio)          # -> list of IPA symbols

Each entry's "name" is used for results file names (results/checks_<name>_...csv),
so don't change a name once you have results for it. Imports happen inside the
loader functions, so using one model doesn't require every library to be installed.
"""

from .base import PhonemeModel


def _lv60():
    from .wav2vec2_lv_60_phoneme import Wav2Vec2Phoneme
    return Wav2Vec2Phoneme()


def _xlsr53():
    from .wav2vec2_xlsr_53_phoneme import Wav2Vec2XLSRPhoneme
    return Wav2Vec2XLSRPhoneme()


def _vitouphy():
    from .vitouphy_phoneme import Vitouphy
    return Vitouphy()


def _mrrubino():
    from .mrrubino_phoneme import MrRubino
    return MrRubino()


def _mrrubino_cont():
    from .mrrubino_cont_pre import MrRubinoContPre
    return MrRubinoContPre()


def _allosaurus():
    from .allosaurus_phoneme import Allosaurus
    return Allosaurus("eng")


def _whisper():
    from .whisper_phoneme import WhisperG2P
    return WhisperG2P("base")


# short name -> (results name, loader)
MODELS = {
    "lv60":       ("wav2vec2-lv-60-espeak-cv-ft", _lv60),
    "xlsr53":     ("wav2vec2-xlsr-53-espeak-cv-ft", _xlsr53),
    "vitouphy":   ("wav2vec2-xls-r-300m-timit-phoneme", _vitouphy),
    "mrrubino":   ("wav2vec2-large-xlsr-53-l2-arctic-phoneme", _mrrubino),
    "mrrubino_cont": ("mrrubino_cont_pre", _mrrubino_cont),
    "allosaurus": ("allosaurus-eng", _allosaurus),
    "whisper":    ("whisper-base", _whisper),
}


# ---------- trained experiment checkpoints ----------
# Every checkpoint trained by src/experiments.py and its variants, registered as
# key -> (results name, checkpoint folder). All keys start with "exp_", so they are only
# evaluated when asked for (--model exp, or one key by name).

def _checkpoint(path: str, name: str):
    def load():
        from .experiment_phoneme import ExperimentPhoneme
        return ExperimentPhoneme(path, name)
    return load


def _register(key: str, name: str, path: str) -> None:
    MODELS[key] = (name, _checkpoint(path, name))


_BASES = ("mrrubino", "lv60")

# 1. The original 8: exp_<model>_<condition>  (models/experiments/)
for _m in _BASES:
    for _c in ("base_head", "base_full", "cpt_head", "cpt_full"):
        _register(f"exp_{_m}_{_c}", f"exp-{_m}-{_c.replace('_', '-')}", f"models/experiments/{_m}__{_c}/final")

# 2. Higher head learning rate (2e-3), base and cpt, head-only and full: exp_hlr_<model>_<condition>
for _m in _BASES:
    for _c in ("base_head", "cpt_head", "base_full", "cpt_full"):
        _register(f"exp_hlr_{_m}_{_c}", f"exp-hlr2e-3-{_m}-{_c.replace('_', '-')}",
                  f"models/experiments_hlr2e-3/{_m}__{_c}/final")

# 3. Gentle SSL (lr 1e-5, 300 steps, CNN frozen), head-only, at each saved SSL step:
#    exp_gentle_<model>_cpt_head_s<step>   (models/gentle_ctc/step_<step>/)
for _m in _BASES:
    for _s in (100, 200, 300):
        _register(f"exp_gentle_{_m}_cpt_head_s{_s}", f"exp-gentle-{_m}-cpt-head-s{_s}",
                  f"models/gentle_ctc/step_{_s}/{_m}__cpt_head/final")

# 4. Gentle SSL with the CNN NOT frozen, head-only: exp_gentle_nofreeze_<model>_cpt_head_s300
for _m in _BASES:
    _register(f"exp_gentle_nofreeze_{_m}_cpt_head_s300", f"exp-gentle-nofreeze-{_m}-cpt-head-s300",
              f"models/gentle_ctc_nofreeze/step_300/{_m}__cpt_head/final")

# 5. Gentle SSL, then full fine-tune (step 300): exp_gentle_<model>_cpt_full_s300
for _m in _BASES:
    _register(f"exp_gentle_{_m}_cpt_full_s300", f"exp-gentle-{_m}-cpt-full-s300",
              f"models/gentle_full/step_300/{_m}__cpt_full/final")

# 6. Gentle SSL with the CNN NOT frozen, then full fine-tune (step 300):
#    exp_gentle_nofreeze_<model>_cpt_full_s300
for _m in _BASES:
    _register(f"exp_gentle_nofreeze_{_m}_cpt_full_s300", f"exp-gentle-nofreeze-{_m}-cpt-full-s300",
              f"models/gentle_full_nofreeze/step_300/{_m}__cpt_full/final")

# Experiment models are only run when asked for explicitly (--model exp or --model <exp key>),
# never as part of --model all.
EXPERIMENT_MODELS = [k for k in MODELS if k.startswith("exp_")]
BASELINE_MODELS = [k for k in MODELS if k not in EXPERIMENT_MODELS]


def load_model(key: str) -> PhonemeModel:
    if key not in MODELS:
        raise KeyError(f"Unknown model {key!r}. Choose from: {', '.join(MODELS)}")
    return MODELS[key][1]()
