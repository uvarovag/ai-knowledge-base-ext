"""Resumable parallel processing of source rows into entries and rejections.

Both scenarios turn every row of a sheet into an entry or a rejection with one
or two model calls per row. This module owns what that takes besides the call
itself: running rows in parallel, saving progress so an interrupted run skips
the rows it already processed, and the final breakdown of rejection reasons.

A row may take two models: the worker, on the main model, hands the rest of
the row over (Handoff) to the rewriting model, which has a pool of its own.
The main model, one call at a time, then goes on to the next row instead of
waiting for the rewrite.

A row that failed (the model never gave a usable reply) is not a verdict: it
is written to the rejections for the reviewer, but processed again on resume.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from concurrent.futures import FIRST_COMPLETED, Future, wait
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import config
from kb.utils import gigachat, parallel, storage
from kb.utils.excel import SourcePair
from kb.utils.logs import ModelCall, ProgressBar, logger, recording_calls, render_item


@dataclass(slots=True)
class Outcome:
    """Result of one row: an entry, or the reason it was left out."""

    entry: dict[str, Any] | None = None
    reason: str | None = None
    topic: str | None = None
    had_private_data: bool = False
    # What the model wrote, for a row the code validation rejected: the
    # reviewer sees why, not only the reason code.
    model_fields: dict[str, Any] | None = None


@dataclass(frozen=True, slots=True)
class Handoff:
    """A row the main model is done with: the rest runs on the rewriting model."""

    # Gets the client of the rewriting model and the row, returns its outcome.
    worker: Callable[[Any, SourcePair], Outcome]


Worker = Callable[[Any, SourcePair], Outcome | Handoff]

BLOCKED_REASON = "blacklist: GigaChat's content filter refused the text"


def run_worker(
    worker: Worker, llm: Any, pair: SourcePair
) -> tuple[Outcome | Handoff, list[ModelCall]]:
    """Run the worker on one row, with the model calls it made."""
    with recording_calls() as calls:
        try:
            outcome = worker(llm, pair)
        except Exception:
            logger.exception("Row %d: unhandled error", pair.row_number)
            outcome = Outcome(reason="unhandled_error")
    # A row GigaChat's content filter refused is a verdict, not a failure:
    # trying it again on the next run would get the same refusal.
    if (
        isinstance(outcome, Outcome)
        and outcome.reason
        and is_failure(outcome.reason)
        and any(call.result == "blacklist" for call in calls)
    ):
        outcome.reason = BLOCKED_REASON
    return outcome, calls


def is_failure(reason: str) -> bool:
    """Tell a row the model could not process from one it rejected."""
    return reason.endswith("_failed") or reason == "unhandled_error"


def log_summary(
    accepted: list[dict[str, Any]], rejected: list[dict[str, Any]], total: int
) -> None:
    """Print the counters and the breakdown of rejection reasons."""
    failed = sum(is_failure(record["reason"]) for record in rejected)
    doubtful = sum(bool(entry.get("doubtful")) for entry in accepted)
    logger.info(
        "Processed: %d accepted (%d of them doubtful), %d rejected, %d failed, "
        "out of %d rows",
        len(accepted),
        doubtful,
        len(rejected) - failed,
        failed,
        total,
    )
    reasons: dict[str, int] = {}
    for record in rejected:
        reasons[record["reason"]] = reasons.get(record["reason"], 0) + 1
    for reason, count in sorted(reasons.items(), key=lambda item: -item[1]):
        logger.info("  %-40s %d", reason, count)


def finished(rows: dict[Future[Any], Any]) -> Iterator[Future[Any]]:
    """Yield the futures of rows as they finish, until none is left.

    Unlike as_completed it sees a future added to rows while it waits: a row
    handed off to the rewriting model.
    """
    while rows:
        done, _ = wait(rows, return_when=FIRST_COMPLETED)
        yield from done


def process_rows(
    pairs: list[SourcePair],
    worker: Worker,
    accepted_path: Path,
    rejected_path: Path,
    label: str,
    max_tokens: int = config.MAX_TOKENS,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Run the worker over every row not processed yet; return entries and rejections.

    The worker gets a shared chat client of the main model, with max_tokens
    of output, and one row. A row it hands off is finished by the worker of
    the Handoff on the rewriting model, in that model's own pool. Results are
    saved every config.SAVE_EVERY rows and at the end, an interrupted end too,
    sorted by source row. A row left out is printed above the progress bar
    with its model calls.
    """
    if config.FORCE_REPROCESS:
        entries: list[dict[str, Any]] = []
        rejected: list[dict[str, Any]] = []
    else:
        entries = storage.load_json(accepted_path)
        rejected = [
            record
            for record in storage.load_json(rejected_path)
            if not is_failure(record.get("reason", "unknown"))
        ]
    processed_rows = {row for entry in entries for row in entry.get("source_rows", [])}
    processed_rows |= {record["source_row"] for record in rejected}

    pending = [pair for pair in pairs if pair.row_number not in processed_rows]
    if processed_rows:
        logger.info(
            "Resuming: %d rows already processed, %d left", len(processed_rows), len(pending)
        )

    def save() -> None:
        entries.sort(key=lambda entry: entry["source_rows"])
        rejected.sort(key=lambda record: record["source_row"])
        storage.save_json(accepted_path, entries)
        storage.save_json(rejected_path, rejected)

    private_data_seen = 0
    try:
        if pending:
            llm = gigachat.build_llm(max_tokens=max_tokens)
            bar = ProgressBar(len(pending), label)
            completed = 0
            rewrite_llm: Any = None
            # Only the workers run in parallel; every result is folded in here,
            # on the main thread, so the lists need no lock.
            with (
                parallel.workers() as executor,
                parallel.workers(config.REWRITE_WORKER_COUNT) as rewriters,
            ):
                # A row in flight: its future -> the row and the model calls
                # of its part on the main model, once that is done.
                rows: dict[Future[Any], tuple[SourcePair, list[ModelCall]]] = {
                    executor.submit(run_worker, worker, llm, pair): (pair, [])
                    for pair in pending
                }
                for future in finished(rows):
                    pair, earlier_calls = rows.pop(future)
                    outcome, calls = future.result()
                    calls = earlier_calls + calls

                    if isinstance(outcome, Handoff):
                        if rewrite_llm is None:
                            rewrite_llm = gigachat.build_rewrite_llm()
                        handed = rewriters.submit(
                            run_worker, outcome.worker, rewrite_llm, pair
                        )
                        rows[handed] = (pair, calls)
                        continue

                    if outcome.entry is not None:
                        entries.append(outcome.entry)
                        private_data_seen += outcome.had_private_data
                        doubtful = bool(outcome.entry.get("doubtful"))
                        bar.advance(**{"doubtful" if doubtful else "accepted": 1})
                    else:
                        record = {
                            "source_row": pair.row_number,
                            "reason": outcome.reason or "unknown",
                            "topic": outcome.topic,
                            "question": pair.question,
                            "answer": pair.answer,
                        }
                        if outcome.model_fields is not None:
                            fields = outcome.model_fields
                            record["model_question"] = fields.get("question")
                            record["model_answer"] = fields.get("answer")
                        rejected.append(record)
                        failed = is_failure(record["reason"])
                        title = f"row {pair.row_number}"
                        bar.print(render_item(title, record["reason"], calls, failed))
                        bar.advance(**{"failed" if failed else "rejected": 1})

                    completed += 1
                    if completed % config.SAVE_EVERY == 0:
                        save()
            bar.finish()
    finally:
        # Saved on the way out of an interrupted run too: every row finished
        # since the last periodic save is kept.
        save()

    log_summary(entries, rejected, len(pairs))
    if private_data_seen:
        logger.info(
            "  %d accepted answers contained private data before rewriting",
            private_data_seen,
        )
    return entries, rejected
