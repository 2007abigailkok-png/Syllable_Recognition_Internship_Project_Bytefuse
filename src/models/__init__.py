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


# The 8 controlled experiments from src/experiments.py: key exp_<model>_<condition>
def _experiment(model: str, condition: str):
    def load():
        from .experiment_phoneme import ExperimentPhoneme
        return ExperimentPhoneme(model, condition)
    return load


for _model in ("mrrubino", "lv60"):
    for _cond in ("base_head", "base_full", "cpt_head", "cpt_full"):
        MODELS[f"exp_{_model}_{_cond}"] = (f"exp-{_model}-{_cond.replace('_', '-')}", _experiment(_model, _cond))


def load_model(key: str) -> PhonemeModel:
    if key not in MODELS:
        raise KeyError(f"Unknown model {key!r}. Choose from: {', '.join(MODELS)}")
    return MODELS[key][1]()
