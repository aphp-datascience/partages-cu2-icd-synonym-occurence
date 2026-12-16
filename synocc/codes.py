"""Normalisation des codes CIM-10 et des libellés, commune aux trois étapes."""

import re
import unicodedata

CAT_LEN = 3  # la catégorie CIM-10 = les trois premiers caractères (K802 -> K80)


def norm_code(code) -> str:
    """`K80.2`, `k802 ` et `K802` désignent le même code."""
    return re.sub(r"[^A-Z0-9]", "", str(code).upper())


def category(code: str) -> str:
    return code[:CAT_LEN]


def split_codes(value) -> list:
    """Accepte une liste, un tableau, ou une chaîne séparée (`K802|I10`, `K802, I10`)."""
    if value is None:
        return []
    if isinstance(value, str):
        value = re.split(r"[^A-Za-z0-9.]+", value)
    codes = {norm_code(c) for c in value if c is not None}
    return sorted(c for c in codes if c)


def dedup_key(text: str) -> str:
    """Clé de dédoublonnage des libellés (minuscules, sans accents, espaces réduits).

    Ce n'est PAS la normalisation utilisée pour la recherche, qui est celle
    d'edsnlp (`eds.normalizer`) : cette clé sert seulement à ne pas chercher deux
    fois le même terme.
    """
    text = unicodedata.normalize("NFKD", str(text))
    text = "".join(c for c in text if not unicodedata.combining(c)).lower()
    text = re.sub(r"[’`´]", "'", text)
    return re.sub(r"\s+", " ", text).strip()
