"""Check that make run can build the base from the saved staging of its dump.

Rebuilding a base (after a change of separate_by, say) need not repeat the
filter, the longest step: make run skips every row already in extracted.json
or rejected.json of the dump's staging. That holds only when the staging
belongs to this very file — its directory is named by the file's content hash
— and its rows still point at the same rows of the file. This tool checks
that, plus what the scenario will do with the base, without any model call
and without writing anything.

Usage:
    make check-staging CONFIG=configs/<base>.toml
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
from typing import Any

import config
from kb.utils import batch, excel, living_base, settings, storage
from kb.utils.excel import SourcePair
from kb.utils.settings import TicketsSettings

# How many mismatched rows are printed as examples.
SHOWN_EXAMPLES = 5


def report(title: str) -> None:
    print(f"\n=== {title} ===")


# ----- Staging -------------------------------------------------------------


def find_staging(base: TicketsSettings, file_hash: str) -> Path | None:
    """List the staging directories of the dump's name, return the one to check.

    The one of this file, or else the newest: a resaved file keeps its rows,
    and its staging may be copied over.

    Not storage.staging_dir_for: it creates the directory, and this tool only reads.
    """
    expected = base.staging_dir / f"{base.dump.path.stem}-{file_hash[:8]}"
    candidates = sorted(base.staging_dir.glob(f"{base.dump.path.stem}-*"))
    for directory in candidates:
        files = ", ".join(sorted(path.name for path in directory.iterdir())) or "empty"
        mark = "  <- this file" if directory == expected else ""
        print(f"  {directory.name}: {files}{mark}")
    if not candidates:
        print(f"  none in {base.staging_dir}")
    if expected in candidates:
        return expected
    if not candidates:
        return None
    newest = max(candidates, key=lambda directory: directory.stat().st_mtime)
    print(
        f"  The file's hash is {file_hash[:8]}: it changed since the staging was made, "
        f"and make run will extract it again. Checked below: {newest.name} — if its "
        "rows match the file, copy its extracted.json and rejected.json into "
        f"{expected.name}."
    )
    return newest


def check_rows(
    pairs: dict[int, SourcePair],
    extracted: list[dict[str, Any]],
    rejected: list[dict[str, Any]],
) -> None:
    """Compare every saved row with the same row of the file: a shift breaks the resume."""
    mismatches: list[str] = []
    for entry in extracted:
        for row in entry["source_rows"]:
            pair = pairs.get(row)
            if pair is None:
                mismatches.append(f"row {row}: in extracted.json, not in the file")
            elif len(entry["source_rows"]) == 1 and entry.get(
                "source_columns", {}
            ) != pair.source_columns:
                mismatches.append(
                    f"row {row}: columns {entry.get('source_columns')} "
                    f"in extracted.json, {pair.source_columns} in the file"
                )
    for record in rejected:
        pair = pairs.get(record["source_row"])
        if pair is None:
            mismatches.append(f"row {record['source_row']}: in rejected.json, not in the file")
        elif (record.get("question"), record.get("answer")) != (pair.question, pair.answer):
            mismatches.append(
                f"row {record['source_row']}: question or answer differs from the file"
            )

    print(f"  Rows that differ from the file: {len(mismatches)}")
    for line in mismatches[:SHOWN_EXAMPLES]:
        print(f"    {line}")


def check_scopes(
    base: TicketsSettings,
    pairs: dict[int, SourcePair],
    extracted: list[dict[str, Any]],
) -> None:
    """Show the values of separate_by the saved entries carry, against the file."""
    for column in base.separate_by:
        values = Counter(
            entry.get("source_columns", {}).get(column, "<empty>") for entry in extracted
        )
        lost = sum(
            1
            for entry in extracted
            if column not in entry.get("source_columns", {})
            and any(
                column in pairs[row].source_columns
                for row in entry["source_rows"]
                if row in pairs
            )
        )
        print(f"  «{column}»: {len(values)} values; {values.most_common(10)}")
        print(f"    entries without it while the file has it: {lost}")


# ----- Base ----------------------------------------------------------------


def check_base(base: TicketsSettings, file_hash: str) -> None:
    """Tell what make run starts from: a new base, or the one already there."""
    base_entries = storage.load_json(base.base_json)
    latest = living_base.latest_excel(base)
    merged = living_base.is_merged(base, file_hash)
    print(f"  {base.base_json}: {len(base_entries)} entries")
    print(f"  Newest Excel of the base: {latest or 'none'}")
    print(f"  This dump in {base.processed_dumps_json.name}: {'yes' if merged else 'no'}")
    print(f"  FORCE_REPROCESS: {config.FORCE_REPROCESS}")
    if config.FORCE_REPROCESS:
        print("  -> FORCE_REPROCESS ignores the staging: every row goes through the filter.")
    elif merged:
        print("  -> The dump is already in the base: make run only retries the failed rows.")
    elif base_entries or latest:
        print("  -> The dump is merged into the existing base, not into a new one.")
    else:
        print("  -> make run builds a new base from this dump.")


# ----- Entry point ---------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="Check the saved staging of a dump.")
    parser.add_argument("config", type=Path, help="TOML config of the base")
    base = settings.load(settings.TicketsSettings, parser.parse_args().config)
    dump = base.dump

    report("Config")
    print(f"  Base: {base.name}")
    print(f"  separate_by: {list(base.separate_by)}")
    print(f"  Dump: {dump.path}")
    if not dump.path.exists():
        raise SystemExit(f"Dump not found: {dump.path}")
    file_hash = storage.hash_file(dump.path)
    print(f"  SHA-256: {file_hash}")

    report("Staging")
    staging = find_staging(base, file_hash)

    report("Base")
    check_base(base, file_hash)

    if staging is None:
        return
    pairs = {
        pair.row_number: pair
        for pair in excel.read_pairs(
            dump.path,
            dump.question_columns,
            dump.answer_columns,
            dump.extra_columns,
            base.separate_by,
        )
        if pair.question and pair.answer
    }
    extracted = storage.load_json(staging / "extracted.json")
    rejected = storage.load_json(staging / "rejected.json")
    failed = [record for record in rejected if batch.is_failure(record["reason"])]
    done = {row for entry in extracted for row in entry["source_rows"]}
    done |= {
        record["source_row"]
        for record in rejected
        if not batch.is_failure(record["reason"])
    }

    report("Saved rows")
    print(f"  Rows with a question and an answer in the file: {len(pairs)}")
    print(f"  Entries in extracted.json: {len(extracted)}")
    print(f"  Rejected: {len(rejected) - len(failed)}, failed (tried again): {len(failed)}")
    print(f"  Rows the filter will run on: {len(set(pairs) - done)}")
    check_rows(pairs, extracted, rejected)

    report("separate_by in the saved entries")
    check_scopes(base, pairs, extracted)


if __name__ == "__main__":
    main()
