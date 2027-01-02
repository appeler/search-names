# Changelog

## Unreleased

## [0.9.0] - 2027-01-02

- Require Python 3.14 or later. Users of earlier Python versions can stay on 0.8.0.
- Require python-Levenshtein 0.27.3, NumPy 2.3.3, pandas 3.1.2 and spaCy 3.8.16 or later.
- Require parsernaam 0.6.0 or later to parse single names on Apple Silicon with PyTorch 2.16.

- Results from `search_names` get ordinary file permissions. They were readable
  only by their owner. A run that fails partway leaves its finished rows in
  `<output>.partial`. Move that file before retrying. The search refuses to
  overwrite an existing partial file, even if it is the input corpus.
  Invalid names or fuzzy rules fail before creating a partial file.

## [0.8.0] - 2026-12-01

- Use Nom de Broom for CSV cleaning across parser modes. The output preserves
  labeled relatives in the `Relation` and `Relative` columns and retains namesakes with different
  named relatives.
- Pass `use_default_nicknames=True` to `augment_names` to use the bundled
  nickname list. An explicit nickname file takes precedence.
- Requires Python 3.13 or later.

## [0.7.0] - 2026-11-13

### Added

- `clean_names` takes `parser_type` (`--parser` on the command line) to choose
  what splits first and last name: `nameparser` (the default), `parsernaam`,
  or `auto`.
- `NameParser`, `ParsedName`, and `parse_names` are importable from
  `search_names`. Importing the package does not load `parsernaam` or torch;
  they load on the first model parse.

### Changed

- Requires Python 3.12 or later.
- Requires `nameparser` 3.0.1 or later and uses its `parse()` API.
  `nameparser` 3.0 removed the `HumanName` class the parser was built on.
- Renamed the rule-based parser from `humanname` to `nameparser`: pass
  `parser_type="nameparser"`, call `NameParser.parse_with_nameparser`, and
  expect `parser_used == "nameparser"` and a `nameparser` key from
  `compare_parsers`.
- Some names parse differently under `nameparser` 3; its migration guide lists
  every change under "Changed in 3.0". The ones most likely to matter here:
  - Given names that are also titles or credentials are read as given names.
    `HUTCHINSON, ASA` gives first name `ASA`, where it was read as a suffix,
    and `Royal Samuel Copeland` gives first name `ROYAL`, where it was a title.
  - Credentials after a name are suffixes. `Jane Doe MSW` gives last name
    `Doe`, where it gave `MSW`.
  - `Delos`, `Sta.`, `Sto.`, and `Graf` join the surname. `Jasper Delos Ward`
    and `WARD, JASPER DELOS` give last name `Delos Ward`, which is wrong when
    the word is a middle name.

### Fixed

- `parser_type="parsernaam"` no longer treats titles, suffixes, and commas as
  name words. `Dr. Juan Q. Xavier de la Vega III` gave first name `III` and
  last name `Dr.`; it now gives `Juan`, `de la Vega`, title `Dr.`, and suffix
  `III`. `parsernaam` is given only the name words and decides their order.
- `parser_type="parsernaam"` raises when the model cannot run. It used to log
  the error and return `nameparser` output. `auto` still falls back.
- `clean_names` places suffixes and titles it used to misplace:
  `John Smith Jr III` gives suffix `JR.` and numeral `III` (was `JR.III` and no
  numeral); `SMITH, JR., JOHN` gives first name `JOHN` (was empty);
  `JOHN SMITH MR` gives last name `SMITH` (was `MR`); `JR., WILLIAM PASCRELL`
  gives last name `PASCRELL` (was `JR.`).
- A fresh install failed on import once `nameparser` 3.0 was released.

## [0.6.0] - 2026-08-18

### Changed

- Consolidated exact, fuzzy, serial, and parallel corpus search behind one
  deterministic API.
- Corrected `parsernaam` result handling and pinned the default Hugging Face
  model revision.
- Removed unused configuration, job-model, alternate-engine, and demo APIs.
- Adopted the shared `py-canon` CI, documentation, and release workflows.

Release notes are generated from merged pull requests and published with each
[GitHub release](https://github.com/appeler/search-names/releases).
