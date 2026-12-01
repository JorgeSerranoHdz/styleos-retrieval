"""Detect a single, explicit garment color in planner descriptions."""

import re

_COLORS = (
    (r"azul marino|navy(?: blue)?|dark blue", ("Dark Blue",)),
    (r"verde oscur[oa]s?|dark green", ("Dark Green",)),
    (r"blanco roto|off[- ]white", ("Off White",)),
    (r"red|roj[oa]s?", ("Red", "Dark Red")),
    (r"green|verdes?", ("Green", "Light Green", "Dark Green")),
    (r"beige", ("Beige", "Light Beige", "Dark Beige", "Greyish Beige")),
    (r"black|negr[oa]s?", ("Black",)),
    (r"white|blanc[oa]s?", ("White",)),
    (r"orange|naranjas?", ("Orange", "Light Orange", "Dark Orange")),
    (r"blue|azul(?:es)?", ("Blue", "Light Blue", "Dark Blue")),
    (r"pink|rosas?", ("Pink", "Light Pink", "Dark Pink")),
    (r"yellow|amarill[oa]s?", ("Yellow", "Light Yellow", "Dark Yellow")),
    (r"purple|morad[oa]s?", ("Purple", "Light Purple", "Dark Purple")),
)
_COLOR = "|".join(pattern for pattern, _ in _COLORS)
_ENGLISH_GARMENT = (
    r"hat|cap|beanie|vest|gilet|coat|blazer|jacket|hoodie|shirt|tee|sweater|cardigan|"
    r"trousers|jeans|chinos|shorts|sneakers|trainers|loafers?|boots?|bags?|scarf|tie"
)
_SPANISH_GARMENT = (
    r"gorro|gorra|sombrero|chaleco|abrigo|americana|chaqueta|cazadora|sudadera|"
    r"camiseta|camisa|jers[eé]y|c[aá]rdigan|pantal[oó]n|vaqueros|zapatillas|"
    r"mocasines|mocas[ií]n|botas|bandolera|bolso|bufanda|corbata"
)
_ENGLISH = re.compile(
    rf"^(?P<color>{_COLOR})\b (?:[a-z-]+ ){{0,4}}(?:{_ENGLISH_GARMENT})\b"
)
_SPANISH = re.compile(
    rf"^(?:{_SPANISH_GARMENT}) (?:de (?:punto|b[eé]isbol|lona) )?"
    rf"(?P<color>{_COLOR})\b"
)
_NEGATED_COLOR = re.compile(
    rf"\b(?:no|not|without|except|sin|evita\w*)\b(?: [\w-]+){{0,4}} (?:{_COLOR})\b"
)
_MIXED = re.compile(rf"\b(?:{_COLOR})[- ](?:and|or|y|o|con)[- ](?:{_COLOR})\b")
_COMPONENT = re.compile(
    r"\b(?:soles?|soled|laces?|collars?|buttons?|lining|stripes?|"
    r"suelas?|cordones?|cuellos?|botones?|forros?|rayas?|toes?|sleeves?|panels?)\b"
)
_COMPOUND = re.compile(rf"\b(?:{_COLOR})[-/]")
_PATTERN = re.compile(
    r"\b(?:striped|checked|plaid|printed|polka dots?|color[- ]block\w*|"
    r"colour[- ]block\w*|estampad[oa]s?|bicolor(?:es)?|de rayas|de cuadros)\b"
)


def principal_color(description: str) -> tuple[str, ...]:
    """Accept leading English colors and Spanish garment–color phrases."""
    text = " ".join(description.casefold().replace("off-white", "off white").split())
    text = re.sub(r"^(?:a|an|un|una) ", "", text)
    # Restrict matching to the garment phrase. Descriptions often continue
    # with a different color for footwear trim, pockets or styling advice.
    phrase = re.split(r"[,.;]|\b(?:with|featuring|con|para|que)\b", text, maxsplit=1)[
        0
    ].strip()
    if (
        _NEGATED_COLOR.search(text)
        or _MIXED.search(text)
        or _COMPOUND.search(phrase)
        or _PATTERN.search(phrase)
    ):
        return ()
    match = _SPANISH.match(phrase) or _ENGLISH.match(phrase)
    if match is None or _COMPONENT.search(match[0]):
        return ()
    tail = phrase[match.end("color") :].split()
    if tail and tail[0] in {
        "claro",
        "clara",
        "oscuro",
        "oscura",
        "marino",
        "roto",
        "tostado",
    }:
        return ()
    return next(
        groups for pattern, groups in _COLORS if re.fullmatch(pattern, match["color"])
    )
