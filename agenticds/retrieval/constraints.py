"""Hard filters applied in code. Missing metadata never excludes a dataset; the Critic
marks it unverified instead."""

from agenticds.contracts import SearchPlan

LANGUAGE_CODES = {
    "arabic": "ar", "bengali": "bn", "chinese": "zh", "mandarin": "zh", "czech": "cs",
    "danish": "da", "dutch": "nl", "english": "en", "finnish": "fi", "french": "fr",
    "german": "de", "greek": "el", "gujarati": "gu", "hebrew": "he", "hindi": "hi",
    "hungarian": "hu", "indonesian": "id", "italian": "it", "japanese": "ja",
    "kannada": "kn", "korean": "ko", "malayalam": "ml", "marathi": "mr", "norwegian": "no",
    "persian": "fa", "polish": "pl", "portuguese": "pt", "punjabi": "pa", "romanian": "ro",
    "russian": "ru", "spanish": "es", "swahili": "sw", "swedish": "sv", "tamil": "ta",
    "telugu": "te", "thai": "th", "turkish": "tr", "ukrainian": "uk", "urdu": "ur",
    "vietnamese": "vi",
}  # fmt: skip


def language_code(language: str) -> str | None:
    """Two or three letter code, or None when the language is not recognized."""
    language = language.strip().lower()
    code = LANGUAGE_CODES.get(language, language.split("-")[0])
    return code if len(code) in (2, 3) else None


def satisfies(dataset: dict, plan: SearchPlan) -> bool:
    if plan.language and dataset["language"]:
        required = language_code(plan.language)
        available = {language_code(tag) or tag.lower() for tag in dataset["language"]}
        if required and required not in available and "multilingual" not in available:
            return False
    if plan.licenses and dataset["license"]:
        allowed = {name.lower() for name in plan.licenses}
        if not allowed & {name.lower() for name in dataset["license"]}:
            return False
    return True
