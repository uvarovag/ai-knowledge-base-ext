"""Merge one deduplicated batch into the living knowledge base.

For every new entry the step looks for the same question in the current base.
What happens to a match depends on the merge strategy of the base (its TOML
config) and on how the two answers relate:

- answers say the same thing        -> the fresh entry replaces the old one;
- answers contradict each other     -> the fresh entry replaces the old one,
                                       the fresh dump reflects the current state;
- answers name different causes     -> "accumulate": both causes are kept in one
                                       entry listing the possible causes;
                                       "replace": the fresh entry wins.

Only an entry of the same scope is a match (separate_by of the config, see
matching): a new entry with another value in those columns is appended, the
same question has its own answer there.

Matching is one to one: a new entry updates at most one entry of the base, and
an entry of the base is updated by at most one new entry. Entries with no match
are appended, and so is a new entry the model failed to fold into its match:
the old cause stays, the new one lands next to it, and dedupe-base can merge
them later.

Verdicts are cached in the staging directory of the dump, so an interrupted
merge does not ask the model about the same pairs again. The judging model
gives the verdicts, the merging model folds the matched entries together.
"""

from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

import config
from kb.steps import dedup, matching
from kb.utils import gigachat, logs, parallel, prompts
from kb.utils.entries import merged_entry
from kb.utils.logs import logger
from kb.utils.settings import Domain, MergeStrategy

# ----- Prompt --------------------------------------------------------------

MATCH_SYSTEM_PROMPT_TEMPLATE = """Ты — ревизор базы знаний службы поддержки <<DOMAIN>>.
Ты сопоставляешь новую запись из свежей выгрузки со старой записью базы и
решаешь, обновляет ли новая старую.
Каждая запись — вопрос пользователя и ответ на него.
Определи два поля.

ПОЛЕ 1. same_question — строго true или false.
Обе записи отвечают на один и тот же вопрос пользователя.
Ставь true, даже если:
- формулировки вопросов разные;
- ответы разной длины и подробности;
- ответы говорят разное — это нормально, новая запись свежее.

ВАЖНО: одна и та же проблема часто описывается через разные документы и
разделы. Если причина и решение одинаковые, это один вопрос, даже когда в
записях названы разные документы.

Ставь false, если выполнено хотя бы одно:
- разные действия: «создать» и «отменить», «загрузить» и «скачать»;
- разные объекты И разные решения;
- разные этапы процесса: «как отправить» и «что делать после отклонения»;
- разные роли пользователей;
- вопросы про соседние, но не совпадающие темы.
Похожие слова сами по себе не делают записи одинаковыми.
Если сомневаешься — ставь false: лишняя запись в базе безопаснее, чем
затёртая нужная.

ПОЛЕ 2. answers_relation — ровно одно значение из трёх: "same",
"alternatives", "contradiction". Если same_question = false, ставь "same".

"same" — ответы говорят одно и то же, отличаются только словами или
подробностью.

"alternatives" — ответы называют РАЗНЫЕ причины одной проблемы или разные
случаи, и оба могут быть верны одновременно. Признаки: причины не исключают
друг друга; каждая относится к своей ситуации; в одном ответе есть условие
«если …», которого нет в другом.

"contradiction" — ответы несовместимы, верным может быть только один:
разные значения одного и того же параметра; разные названия одного и того же
раздела или кнопки; взаимоисключающие указания.

Если сомневаешься между "alternatives" и "contradiction" — ставь
"contradiction".

ФОРМАТ ОТВЕТА — вызов функции с такими аргументами:
{"same_question": true, "answers_relation": "same", "reason": "до 10 слов"}

ПРИМЕР 1
Старая. Вопрос: Какой максимальный размер вложения? Ответ: До 20 МБ.
Новая. Вопрос: Какое ограничение по размеру файла? Ответ: Не более 50 МБ.
{"same_question": true, "answers_relation": "contradiction", "reason": "лимит изменился"}

ПРИМЕР 2
Старая. Вопрос: Почему не прикрепляется файл? Ответ: Размер файла не должен превышать 20 МБ.
Новая. Вопрос: Почему не загружается документ? Ответ: Поддерживается только формат PDF.
{"same_question": true, "answers_relation": "alternatives", "reason": "разные причины одной проблемы"}

ПРИМЕР 3
Старая. Вопрос: Как создать заявку? Ответ: Нажмите «Создать заявку».
Новая. Вопрос: Как согласовать заявку? Ответ: Откройте заявку и нажмите «Согласовать».
{"same_question": false, "answers_relation": "same", "reason": "разные действия"}

ПРИМЕР 4
Старая. Вопрос: Как узнать сервисного менеджера здания? Ответ: Список закрепления сервисных менеджеров лежит в АС СберДруг, сообщество «Роли МОЛ/ КИМ/ СпецКИМ», раздел «Файлы».
Новая. Вопрос: Кто сервис-менеджер по моему адресу? Ответ: Скачайте в АС СберДруг из сообщества «Роли МОЛ/ КИМ/ СпецКИМ» файл «Закрепление СМ за этажами» и отфильтруйте по городу, улице и дому.
{"same_question": true, "answers_relation": "same", "reason": "один способ, новая запись подробнее"}

ПРИМЕР 5
Старая. Вопрос: По какой статье оплатить приобретение POS-терминалов? Ответ: Статья 205.16.
Новая. Вопрос: По какой статье оплатить лицензии для POS-терминалов? Ответ: Статья 190.7.
{"same_question": false, "answers_relation": "same", "reason": "разные предметы оплаты"}

ПРИМЕР 6
Старая. Вопрос: Как заказать мебель в офис? Ответ: Создайте обращение по шаблону «Заказ мебели».
Новая. Вопрос: Как заказать новый стул? Ответ: Обратитесь к сервис-менеджеру вашего подразделения, шаблон больше не используется.
{"same_question": true, "answers_relation": "contradiction", "reason": "порядок заказа изменился"}
"""

MATCH_USER_PROMPT = """Старая запись.
Вопрос: {base_question}
Ответ: {base_answer}

Новая запись.
Вопрос: {new_question}
Ответ: {new_answer}
"""


def match_system_prompt(domain: Domain) -> str:
    return prompts.render_prompt(MATCH_SYSTEM_PROMPT_TEMPLATE, domain=domain.name)



class MatchVerdict(BaseModel):
    """Решение, отвечает ли новая запись на тот же вопрос, что и старая."""

    same_question: bool = Field(description="Обе записи отвечают на один и тот же вопрос")
    answers_relation: dedup.AnswersRelation = Field(
        description="Как соотносятся ответы; при same_question = false — same"
    )
    reason: str = Field(description="Причина решения, до 10 слов")


# ----- Matching ------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Match:
    """A new entry that answers the same question as an entry of the base."""

    new_index: int
    base_index: int
    relation: str


def check_match(
    llm: Any,
    domain: Domain,
    new_entries: list[dict[str, Any]],
    base_entries: list[dict[str, Any]],
    pair: tuple[int, int],
) -> tuple[tuple[int, int], str | None]:
    """Ask the model whether a new entry answers the same question as a base one.

    Returns the pair with the relation of the answers, VerdictCache.UNIQUE when
    the questions differ, or None when the model gave no usable verdict.
    """
    new_index, base_index = pair
    label = f"match new {new_index} / base {base_index}"
    verdict = gigachat.invoke_structured(
        llm,
        match_system_prompt(domain),
        MATCH_USER_PROMPT.format(
            base_question=base_entries[base_index]["question"],
            base_answer=base_entries[base_index]["answer"],
            new_question=new_entries[new_index]["question"],
            new_answer=new_entries[new_index]["answer"],
        ),
        schema=MatchVerdict,
        label=label,
        caller="match with base",
    )
    if verdict is None:
        logger.warning("%s: no verdict, treating the new entry as new", label)
        return pair, None
    if verdict.get("same_question") is not True:
        return pair, dedup.VerdictCache.UNIQUE
    return pair, verdict["answers_relation"]


def judge_matches(
    domain: Domain,
    new_entries: list[dict[str, Any]],
    base_entries: list[dict[str, Any]],
    candidates: list[tuple[int, int]],
    cache: dedup.VerdictCache,
) -> list[Match]:
    """Ask the model about every candidate pair, reusing cached verdicts."""
    confirmed: list[Match] = []

    def register(pair: tuple[int, int], relation: str) -> None:
        if relation != dedup.VerdictCache.UNIQUE:
            confirmed.append(Match(pair[0], pair[1], relation))

    pending: list[tuple[int, int]] = []
    for pair in candidates:
        cached = cache.get(pair)
        if cached is None:
            pending.append(pair)
        else:
            register(pair, cached)

    if len(pending) < len(candidates):
        logger.info(
            "Merge: %d of %d pairs taken from cache",
            len(candidates) - len(pending),
            len(candidates),
        )
    if not pending:
        return confirmed

    llm = gigachat.build_judge_llm()
    completed = 0
    bar = logs.ProgressBar(len(pending), "Merge: matching against base")
    # The cache is saved on the way out too, so an interrupted run keeps every
    # verdict received.
    try:
        with parallel.workers(config.JUDGE_WORKER_COUNT) as executor:
            futures = [
                executor.submit(
                    check_match, llm, domain, new_entries, base_entries, pair
                )
                for pair in pending
            ]
            for future in as_completed(futures):
                pair, relation = future.result()
                if relation is None:
                    title = logs.describe_pair(
                        new_entries[pair[0]], base_entries[pair[1]]
                    )
                    bar.print(
                        logs.render_item(title, "no verdict, added as new", [], True)
                    )
                    bar.advance(failed=1)
                    continue
                cache.add(pair, relation)
                register(pair, relation)
                if relation == dedup.VerdictCache.UNIQUE:
                    bar.advance(new=1)
                else:
                    bar.advance(matched=1)
                completed += 1
                if completed % config.SAVE_EVERY == 0:
                    cache.save()
    finally:
        cache.save()
    bar.finish()
    return confirmed


def select_matches(confirmed: list[Match]) -> dict[int, Match]:
    """Reduce the confirmed matches to a one to one mapping, keyed by base index.

    A new entry similar to two base entries would otherwise overwrite both with
    the same text, and two new entries pointing at one base entry would let the
    thread that happens to finish last decide. Sorting first makes the choice
    deterministic instead of dependent on completion order.
    """
    selected: dict[int, Match] = {}
    taken_new_indices: set[int] = set()

    for match in sorted(confirmed, key=lambda item: (item.new_index, item.base_index)):
        if match.base_index in selected or match.new_index in taken_new_indices:
            logger.warning(
                "Skipping extra match new %d / base %d",
                match.new_index,
                match.base_index,
            )
            continue
        selected[match.base_index] = match
        taken_new_indices.add(match.new_index)

    return selected


# ----- Update --------------------------------------------------------------


def should_accumulate(match: Match, strategy: MergeStrategy) -> bool:
    """Tell whether the matched entries are folded into a list of causes."""
    return strategy == "accumulate" and match.relation == dedup.RELATION_ALTERNATIVES


def build_updated_entry(
    llm: Any,
    domain: Domain,
    strategy: MergeStrategy,
    match: Match,
    new_entries: list[dict[str, Any]],
    base_entries: list[dict[str, Any]],
) -> dict[str, Any] | None:
    """Produce the entry that replaces a matched entry of the base.

    Under the accumulate strategy an entry whose answer names another cause is
    folded together with the old one; otherwise the fresh entry simply wins.
    Returns None when that folding fails: neither cause may be lost, so both
    entries are kept.
    """
    new_entry = new_entries[match.new_index]
    if not should_accumulate(match, strategy):
        # The same answer from another ticket confirms it: the fresh entry is
        # not in doubt when the one it replaces was not.
        if match.relation == dedup.RELATION_SAME and not base_entries[
            match.base_index
        ].get("doubtful"):
            return {key: value for key, value in new_entry.items() if key != "doubtful"}
        return new_entry

    base_entry = base_entries[match.base_index]
    group_entries = [base_entry, new_entry]
    label = f"accumulate base {match.base_index} / new {match.new_index}"

    merged = dedup.merge_entries(
        llm, domain, group_entries, as_variants=True, label=label
    )
    if merged is None:
        logger.warning("%s: keeping both entries apart", label)
        return None
    return merged_entry(merged, group_entries)


# ----- Merging into the base ----------------------------------------------


def merge_into_base(
    domain: Domain,
    strategy: MergeStrategy,
    base_entries: list[dict[str, Any]],
    new_entries: list[dict[str, Any]],
    staging_dir: Path,
    separate_by: Sequence[str],
) -> tuple[list[dict[str, Any]], int, int]:
    """Merge a batch into the entries of a base.

    A new entry updates only an entry holding the same values in the columns
    of separate_by. Match verdicts are cached in staging_dir. Returns the
    merged entries, the number of updated and the number of added ones.
    """
    if not new_entries:
        logger.info("Nothing to merge into the base")
        return base_entries, 0, 0

    logger.info(
        "Merging %d new entries into a base of %d, strategy: %s",
        len(new_entries),
        len(base_entries),
        strategy,
    )

    confirmed: list[Match] = []
    if base_entries:
        candidates = matching.find_candidate_matches(
            new_entries, base_entries, separate_by
        )
        cache_path = staging_dir / "match_verdicts.json"
        if config.FORCE_REPROCESS and cache_path.exists():
            cache_path.unlink()
        cache = dedup.VerdictCache(cache_path, new_entries, base_entries)
        confirmed = judge_matches(domain, new_entries, base_entries, candidates, cache)

    matches = select_matches(confirmed)
    accumulated_count = sum(
        should_accumulate(match, strategy) for match in matches.values()
    )
    logger.info(
        "Confirmed %d matches, %d of them merged as lists of possible causes",
        len(matches),
        accumulated_count,
    )

    updated_by_base_index: dict[int, dict[str, Any]] = {}
    if matches:
        llm = gigachat.build_merge_llm()
        bar = logs.ProgressBar(
            len(matches), "Merge: updating entries", count_calls=True
        )
        with parallel.workers(config.MERGE_WORKER_COUNT) as executor:
            futures = {
                executor.submit(
                    build_updated_entry,
                    llm,
                    domain,
                    strategy,
                    match,
                    new_entries,
                    base_entries,
                ): match.base_index
                for match in matches.values()
            }
            for future in as_completed(futures):
                updated = future.result()
                if updated is None:
                    bar.advance(kept_apart=1)
                else:
                    updated_by_base_index[futures[future]] = updated
                    bar.advance(updated=1)
        bar.finish()

    result = [
        updated_by_base_index.get(base_index, entry)
        for base_index, entry in enumerate(base_entries)
    ]
    # A new entry whose match failed to fold in is added next to the old one.
    folded_new_indices = {
        match.new_index
        for base_index, match in matches.items()
        if base_index in updated_by_base_index
    }
    added = [
        entry
        for index, entry in enumerate(new_entries)
        if index not in folded_new_indices
    ]
    result.extend(added)
    logger.info(
        "Base updated: %d updated, %d added, %d entries total",
        len(updated_by_base_index),
        len(added),
        len(result),
    )
    return result, len(updated_by_base_index), len(added)
