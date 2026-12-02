# coding: utf-8
"""Which languages each stage supports. Codes are the ones the web app uses."""

from .nemotron import LOCALES

# What Nemotron 3.5 recognises (the keys of LOCALES), as a tuple.
SOURCE_LANGS = tuple(LOCALES)

# What Supertonic 3 speaks: our code -> its code. Chinese is not among them.
SUPERTONIC = {
    "eng": "en", "kor": "ko", "jpn": "ja", "arb": "ar", "bul": "bg", "ces": "cs",
    "dan": "da", "deu": "de", "ell": "el", "spa": "es", "est": "et", "fin": "fi",
    "fra": "fr", "hin": "hi", "hrv": "hr", "hun": "hu", "ind": "id", "ita": "it",
    "lit": "lt", "lvs": "lv", "nld": "nl", "pol": "pl", "por": "pt", "ron": "ro",
    "rus": "ru", "slk": "sk", "slv": "sl", "swe": "sv", "tur": "tr", "ukr": "uk",
    "vie": "vi",
}
TARGET_LANGS = tuple(sorted(SUPERTONIC))

# code: NLLB-200 code. Covers every language either side can use.
NLLB = {
    "eng": "eng_Latn", "cmn": "zho_Hans", "fra": "fra_Latn", "deu": "deu_Latn",
    "ita": "ita_Latn", "jpn": "jpn_Jpan", "kor": "kor_Hang", "por": "por_Latn",
    "rus": "rus_Cyrl", "spa": "spa_Latn", "nld": "nld_Latn", "pol": "pol_Latn",
    "arb": "arb_Arab", "bul": "bul_Cyrl", "ces": "ces_Latn", "dan": "dan_Latn",
    "ell": "ell_Grek", "est": "est_Latn", "fin": "fin_Latn", "hin": "hin_Deva",
    "hrv": "hrv_Latn", "hun": "hun_Latn", "ind": "ind_Latn", "lit": "lit_Latn",
    "lvs": "lvs_Latn", "ron": "ron_Latn", "slk": "slk_Latn", "slv": "slv_Latn",
    "swe": "swe_Latn", "tur": "tur_Latn", "ukr": "ukr_Cyrl", "vie": "vie_Latn",
}

_TWO_LETTER = {"zh": "cmn"}
_TWO_LETTER.update({two: three for three, two in SUPERTONIC.items()})


def normalise(code) -> str:
    code = str(code or "").strip().lower()
    return _TWO_LETTER.get(code, code)
