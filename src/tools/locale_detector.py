"""Detect search country (gl) and language (hl) from query text.

gl — ISO 3166-1 alpha-2 country code  (e.g. "us", "ua", "de")
hl — ISO 639-1 language code           (e.g. "uk", "de", "fr"; omit for English)

Detection is keyword/heuristic-based — no ML or external API needed.
"""

from __future__ import annotations

import re

# ---------------------------------------------------------------------------
# Language detection: keyword → ISO 639-1
# ---------------------------------------------------------------------------

_LANG_MARKERS: list[tuple[str, re.Pattern]] = [
    ("uk", re.compile(r"[а-яіїєґ]", re.IGNORECASE)),           # Ukrainian Cyrillic
    ("ru", re.compile(r"[а-яё](?!.*[іїєґ])", re.IGNORECASE)),  # Russian (no Ukrainian-specific)
    ("de", re.compile(r"\b(?:wie|warum|und|oder|nicht|können|über|für)\b", re.IGNORECASE)),
    ("fr", re.compile(r"\b(?:comment|pourquoi|est-ce que|qu['']est|avec|dans|les|des)\b", re.IGNORECASE)),
    ("es", re.compile(r"\b(?:cómo|por qué|cuál|qué es|los|las|una|para)\b", re.IGNORECASE)),
    ("pt", re.compile(r"\b(?:como|por que|qual|são|uma|para|sobre|quando)\b", re.IGNORECASE)),
    ("it", re.compile(r"\b(?:come|perché|qual è|cosa|sono|della|nella)\b", re.IGNORECASE)),
    ("pl", re.compile(r"\b(?:jak|dlaczego|czy|jest|nie|się|które|gdzie)\b", re.IGNORECASE)),
    ("ja", re.compile(r"[\u3040-\u309f\u30a0-\u30ff]")),       # Japanese Hiragana/Katakana
    ("zh", re.compile(r"[\u4e00-\u9fff]")),                     # Chinese
    ("ko", re.compile(r"[\uac00-\ud7a3]")),                     # Korean
    ("ar", re.compile(r"[\u0600-\u06ff]")),                     # Arabic
    ("hi", re.compile(r"[\u0900-\u097f]")),                     # Hindi (Devanagari)
    ("tr", re.compile(r"\b(?:nasıl|neden|nedir|için|olan|bir|ile)\b", re.IGNORECASE)),
]


def detect_language(query: str) -> str:
    """Return ISO 639-1 language code, or empty string for English / unknown."""
    # Check Ukrainian first (Cyrillic with ії єґ)
    if re.search(r"[іїєґ]", query):
        return "uk"
    # Then Russian (Cyrillic without Ukrainian chars)
    if re.search(r"[а-яё]", query, re.IGNORECASE):
        return "ru"
    # Other languages by keyword/script
    for code, pattern in _LANG_MARKERS[2:]:  # skip uk/ru already handled
        if pattern.search(query):
            return code
    return ""  # English or undetected


# ---------------------------------------------------------------------------
# Country detection: explicit place names → ISO 3166-1 alpha-2
# ---------------------------------------------------------------------------

_COUNTRY_MARKERS: dict[str, list[str]] = {
    "ua": ["ukraine", "україна", "украина", "kyiv", "києв", "київ", "kharkiv", "харків", "харьков", "odesa", "одеса", "одесса", "lviv", "львів", "львов"],
    "us": ["united states", "usa", "u.s.", "america", "washington dc", "new york", "california", "texas", "silicon valley"],
    "gb": ["united kingdom", "uk", "britain", "england", "london", "scotland", "wales"],
    "de": ["germany", "deutschland", "berlin", "münchen", "munich", "hamburg", "frankfurt"],
    "fr": ["france", "paris", "lyon", "marseille"],
    "jp": ["japan", "tokyo", "osaka", "日本"],
    "cn": ["china", "beijing", "shanghai", "中国"],
    "kr": ["south korea", "seoul", "한국"],
    "in": ["india", "mumbai", "delhi", "bangalore"],
    "br": ["brazil", "são paulo", "rio de janeiro"],
    "ca": ["canada", "toronto", "vancouver", "montreal"],
    "au": ["australia", "sydney", "melbourne"],
    "pl": ["poland", "polska", "warsaw", "warszawa", "kraków"],
    "it": ["italy", "italia", "rome", "roma", "milan", "milano"],
    "es": ["spain", "españa", "madrid", "barcelona"],
    "nl": ["netherlands", "holland", "amsterdam"],
    "tr": ["turkey", "türkiye", "istanbul", "ankara"],
    "il": ["israel", "tel aviv", "jerusalem"],
    "ae": ["uae", "dubai", "abu dhabi"],
    "sg": ["singapore"],
    "se": ["sweden", "stockholm"],
    "ch": ["switzerland", "zurich", "zürich", "geneva"],
    "at": ["austria", "wien", "vienna"],
    "cz": ["czech republic", "czechia", "prague", "praha"],
    "ro": ["romania", "bucharest", "bucurești"],
    "mx": ["mexico", "ciudad de méxico"],
    "ar": ["argentina", "buenos aires"],
    "co": ["colombia", "bogotá"],
    "cl": ["chile", "santiago"],
    "ng": ["nigeria", "lagos"],
    "za": ["south africa", "cape town", "johannesburg"],
    "eg": ["egypt", "cairo"],
    "sa": ["saudi arabia", "riyadh"],
    "id": ["indonesia", "jakarta"],
    "th": ["thailand", "bangkok"],
    "vn": ["vietnam", "hanoi", "ho chi minh"],
    "ph": ["philippines", "manila"],
    "my": ["malaysia", "kuala lumpur"],
    "fi": ["finland", "helsinki"],
    "no": ["norway", "oslo"],
    "dk": ["denmark", "copenhagen"],
    "ie": ["ireland", "dublin"],
    "pt": ["portugal", "lisbon", "lisboa"],
    "be": ["belgium", "brussels"],
    "gr": ["greece", "athens"],
    "hu": ["hungary", "budapest"],
    "sk": ["slovakia", "bratislava"],
    "bg": ["bulgaria", "sofia"],
    "hr": ["croatia", "zagreb"],
    "rs": ["serbia", "belgrade"],
    "ee": ["estonia", "tallinn"],
    "lv": ["latvia", "riga"],
    "lt": ["lithuania", "vilnius"],
    "ge": ["georgia", "tbilisi"],
    "kz": ["kazakhstan", "almaty", "astana"],
}


def detect_country(query: str) -> str:
    """Return ISO 3166-1 alpha-2 country code, or empty string if unknown."""
    q_lower = query.lower()
    for code, markers in _COUNTRY_MARKERS.items():
        for marker in markers:
            if marker in q_lower:
                return code
    return ""


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def detect_locale(query: str) -> tuple[str, str]:
    """Detect (country_code, language_code) from query text.

    Returns (gl, hl) where either can be empty string if not detected.
    For English queries, hl is returned as empty (Serper default is English).
    """
    return detect_country(query), detect_language(query)
