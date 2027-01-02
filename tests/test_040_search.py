"""Integration tests for corpus search."""

import csv
from typing import TYPE_CHECKING

import pytest

from search_names import search_names
from search_names.pipeline.step4_search import load_names_file

if TYPE_CHECKING:
    from pathlib import Path


def test_fixture_search_emits_one_row_per_input(tmp_path: Path) -> None:
    output = tmp_path / "search_results.csv"
    names = load_names_file("examples/preprocess/deduped_augmented_clean_names.csv")

    stats = search_names(
        "examples/search/text_corpus.csv",
        names=names,
        output_file=output,
        processes=1,
    )

    with output.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert output.exists()
    assert stats["total_rows"] > 0
    assert len(rows) == stats["total_rows"]
    assert sum(int(row["count"]) for row in rows) == stats["total_matches"]


def test_partial_file_cannot_overwrite_corpus(tmp_path: Path) -> None:
    output = tmp_path / "matches.csv"
    corpus = tmp_path / "matches.csv.partial"
    original = "uniqid,text\n1,Jane Doe\n"
    corpus.write_text(original, encoding="utf-8")
    output.write_text("previous results", encoding="utf-8")
    with pytest.raises(FileExistsError):
        search_names(corpus, [("1", "Jane Doe")], output, processes=1)
    assert corpus.read_text(encoding="utf-8") == original
    assert output.read_text(encoding="utf-8") == "previous results"
