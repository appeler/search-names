"""Normalize a CSV column of personal names into explicit components.

Delegates deterministic name hygiene, parsing, and deduplication to
``Nom de Broom`` while preserving ``search-names``'s ``parser_type``
interface for ``parsernaam`` and ``auto`` modes.
"""

import csv
from pathlib import Path
from typing import TYPE_CHECKING

from nom_de_broom import CleanedName, HygieneResult, ParserBackend, clean_csv
from nom_de_broom.parsers.base import ROMAN_NUMERALS, build_cleaned_name

from ..enhanced_name_parser import NameParser, ParsedName, ParserType

if TYPE_CHECKING:
    from collections.abc import Sequence

DEFAULT_OUTPUT = "clean_names.csv"
_GENERATION_WORDS = frozenset({"JR", "SR"}) | ROMAN_NUMERALS
_COURTESY_TITLES = frozenset({"MR", "MS", "MRS"})


def _bare(word: str) -> str:
    return word.rstrip(".").upper()


def _components(
    parsed: ParsedName, parser: NameParser, item: HygieneResult
) -> CleanedName:
    comma_parts = [part.strip() for part in (parsed.suffix or "").split(",")]
    if len(comma_parts) >= 2 and not parsed.last_name:
        parsed = parser.parse_with_nameparser(
            f"{parsed.first_name or ''}, {comma_parts[1]} {comma_parts[0]}"
        )
    elif len(comma_parts) >= 2 and not parsed.first_name:
        parsed = parser.parse_with_nameparser(
            f"{parsed.last_name}, {' '.join(comma_parts[1:])}, {comma_parts[0]}"
        )

    first_name = (parsed.first_name or "").casefold()
    last_name = parsed.last_name or ""
    title = parsed.title or ""
    middle_words = (parsed.middle_name or "").split()
    suffix_text = parsed.suffix or ""

    if middle_words and _bare(last_name) in _COURTESY_TITLES:
        title, last_name = last_name, middle_words.pop()
    elif (
        middle_words
        and _bare(last_name) in _GENERATION_WORDS
        and (last_name.endswith(".") or (len(last_name) > 1 and last_name.isupper()))
    ):
        suffix_text = ", ".join(part for part in (last_name, suffix_text) if part)
        last_name = middle_words.pop()

    roman_numeral = ""
    suffix_parts = []
    for suffix_part in suffix_text.split(","):
        kept_words = []
        for word in suffix_part.split():
            if word.upper() in ROMAN_NUMERALS:
                roman_numeral = word
            else:
                kept_words.append(word)
        if kept_words:
            suffix_parts.append(" ".join(kept_words))

    middle_parts = [word.casefold() for word in middle_words]
    if middle_parts:
        trailing_middle = middle_parts[-1].rstrip(".")
        if len(middle_parts) > 1 and trailing_middle.upper() in ROMAN_NUMERALS:
            roman_numeral = trailing_middle
            middle_parts.pop()
        elif trailing_middle in {"mr", "ms"}:
            title = trailing_middle
            middle_parts.pop()

    if title.upper() in {"POPE", "BARON", "MAHDI"}:
        first_name = f"{title.casefold()} {first_name}".strip()
        title = ""

    return build_cleaned_name(
        first=first_name,
        middle=" ".join(middle_parts),
        last=last_name,
        roman_numeral=roman_numeral,
        title=title,
        suffix=", ".join(suffix_parts),
        hygiene=item,
        parser_used=parsed.parser_used,
        model_score=parsed.model_score,
    )


class _SearchParser:
    """Use search-names' existing model selection within the shared CSV cleaner."""

    def __init__(self, parser_type: ParserType) -> None:
        self.name = parser_type
        self.parser = NameParser(parser_type=parser_type)

    def parse_one(self, hygiene: HygieneResult) -> CleanedName:
        return self.parse_batch([hygiene])[0]

    def parse_batch(self, items: Sequence[HygieneResult]) -> list[CleanedName]:
        parsed = self.parser.parse([item.cleaned for item in items])
        return [
            build_cleaned_name(first="", middle="", last=item.cleaned, hygiene=item)
            if item.last_only
            else _components(result, self.parser, item)
            for result, item in zip(parsed, items, strict=True)
        ]


def clean_names(
    input_file: str | Path,
    output_file: str | Path = DEFAULT_OUTPUT,
    name_column: str = "Name",
    keep_duplicates: bool = False,
    parser_type: ParserType = "nameparser",
) -> list[dict[str, str]]:
    """Parse names, preserve source columns, and write normalized CSV records.

    Args:
        input_file: CSV file with a column of names.
        output_file: Where to write the normalized records.
        name_column: Column that holds the names.
        keep_duplicates: Keep names whose components repeat an earlier row.
        parser_type: Which parser splits a name into first and last name.
            "nameparser" delegates directly to ``nom_de_broom.clean_csv``.
            "parsernaam" asks a model which order each name is written in.
            "auto" asks the model only for names with a common Indian name word.

    Returns:
        The normalized records, in output order.

    Raises:
        ValueError: If the name column is missing or parser_type is unknown.
        KeyError: If the parser encounters a missing field in its own input.
    """
    backend: str | ParserBackend = (
        "nameparser" if parser_type == "nameparser" else _SearchParser(parser_type)
    )
    try:
        clean_csv(
            input_file,
            output_file,
            col=name_column,
            include_all=keep_duplicates,
            parser=backend,
        )
    except KeyError as exc:
        with Path(input_file).open(encoding="utf-8-sig", newline="") as stream:
            if name_column in (csv.DictReader(stream).fieldnames or []):
                raise
        raise ValueError(f"input file is missing name column: {name_column}") from exc

    with Path(output_file).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))
