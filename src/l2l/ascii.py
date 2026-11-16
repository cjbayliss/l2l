# SPDX-License-Identifier: CC0-1.0

from __future__ import annotations

from functools import reduce
lazy from collections.abc import Mapping

from l2l.cache import cached_translation
from l2l.effects import now
from l2l.errors import TranslationError, fail_ascii, fail_ascii_collapse
from l2l.http import RepairOutcome, RepairPolicy, repaired_call
from l2l.languages import normalized_language_name
from l2l.messages import (
    ascii_cache_hit_message,
    ascii_llm_message,
    ascii_mechanical_message,
    ascii_retry_message,
    stage_done_line,
)
from l2l.monads import (
    IO,
    NOTHING,
    Err,
    Just,
    Maybe,
    Ok,
    Result,
    io_and_then,
    io_bind,
    io_map,
    io_pure,
    io_result,
    io_result_map,
    io_traverse,
)
from l2l.plans import (
    ascii_drop_warning,
    build_ascii_fix_user,
    build_ascii_retry_user,
    verbose_log,
)
from l2l.settings import (
    PassDefinition,
    effective_target_language,
    resolve_call_settings,
    salt,
)
from l2l.text import (
    CACHE_SALT_VERSION,
    Translated,
    Usage,
    cache_key,
    drop_non_ascii,
    separator_at,
    split_paragraphs,
    to_ascii_mechanical,
    usage_add,
    usage_delta,
)
lazy from l2l.context import Context


def ascii_fix_llm(
    run_context: Context,
    pass_definition: PassDefinition,
    source_paragraph: str,
    output_paragraph: str,
    usage: Usage,
) -> IO[Result[Translated, TranslationError]]:
    model, parameters = resolve_call_settings(run_context.config, pass_definition)
    key = cache_key(
        source_paragraph,
        model,
        salt(
            CACHE_SALT_VERSION,
            "ascii-fix",
            pass_definition.name,
            normalized_language_name(
                effective_target_language(
                    run_context.target_language, pass_definition.target_language
                )
            ),
            run_context.settings.ascii_fix_instruction,
        ),
        output_paragraph,
        overrides=parameters,
    )

    def validate(result: str) -> Maybe[str]:
        return NOTHING if result.isascii() else Just("reply was not pure ASCII")

    def on_repair(failed: int, _problem: str) -> IO[None]:
        return verbose_log(
            run_context,
            ascii_retry_message(failed, run_context.settings.ascii_fix_attempts),
        )

    def build_retry_user(bad_output: str, _problem: str) -> str:
        return build_ascii_retry_user(source_paragraph, output_paragraph, bad_output)

    def to_translated(repaired: RepairOutcome) -> Translated:
        return Translated(repaired.text, repaired.usage)

    def start() -> IO[Result[Translated, TranslationError]]:
        call = repaired_call(
            run_context,
            model,
            parameters,
            run_context.settings.ascii_fix_instruction,
            build_ascii_fix_user(source_paragraph, output_paragraph),
            RepairPolicy(
                validate=validate,
                build_retry_user=build_retry_user,
                maximum_repairs=run_context.settings.ascii_fix_attempts - 1,
                on_repair=on_repair,
            ),
        )
        return io_result_map(call(usage), to_translated)

    return cached_translation(
        run_context,
        key,
        usage,
        compute=start,
        hit_log=verbose_log(run_context, ascii_cache_hit_message()),
        acceptable=str.isascii,
    )


def repair_paragraph(
    run_context: Context,
    pass_definition: PassDefinition,
    paragraph: str,
    separator: str,
    index: int,
    total: int,
    source_paragraphs: tuple[str, ...],
    usage: Usage,
) -> IO[Result[Translated, TranslationError]]:
    mechanical = to_ascii_mechanical(
        paragraph, run_context.settings.ascii_character_map
    )
    if mechanical.isascii():
        return io_and_then(
            verbose_log(run_context, ascii_mechanical_message(index, total)),
            io_pure(Ok(Translated(mechanical + separator, usage))),
        )

    def repaired(
        result: Result[Translated, TranslationError],
    ) -> IO[Result[Translated, TranslationError]]:
        if isinstance(result, Err):
            return io_result(result)

        final, drop = drop_non_ascii(
            result.value.text,
            run_context.settings.ascii_character_map,
            run_context.settings.ascii_fix_attempts,
            index,
        )

        def emit(_: None) -> Result[Translated, TranslationError]:
            return Ok(Translated(final + separator, result.value.usage))

        return (
            io_map(run_context.console.log(ascii_drop_warning(drop.value)), emit)
            if isinstance(drop, Just)
            else io_result(emit(None))
        )

    return io_and_then(
        verbose_log(run_context, ascii_llm_message(index, total)),
        io_bind(
            ascii_fix_llm(
                run_context,
                pass_definition,
                (
                    source_paragraphs[index]
                    if index < len(source_paragraphs)
                    else "(unavailable)"
                ),
                paragraph,
                usage,
            ),
            repaired,
        ),
    )


def stubborn_paragraphs(
    paragraphs: tuple[str, ...], character_map: Mapping[str, str]
) -> tuple[str, ...]:
    return tuple(
        paragraph
        for paragraph in paragraphs
        if not to_ascii_mechanical(paragraph, character_map).isascii()
    )


def ascii_collapse(stubborn: int, total: int, floor: int) -> bool:
    return stubborn * 2 > total and stubborn >= floor


def ensure_ascii_output(
    run_context: Context,
    pass_definition: PassDefinition,
    text: str,
    source_paragraphs: tuple[str, ...],
    usage: Usage,
) -> IO[Result[Translated, TranslationError]]:
    paragraphs, separators = split_paragraphs(text)
    stubborn = stubborn_paragraphs(paragraphs, run_context.settings.ascii_character_map)
    if ascii_collapse(
        len(stubborn), len(paragraphs), run_context.settings.ascii_collapse_floor
    ):
        return io_result(
            fail_ascii_collapse(pass_definition.name, len(stubborn), len(paragraphs))
        )

    def paragraph_part(
        indexed: tuple[int, str],
    ) -> IO[Result[tuple[str, Usage], TranslationError]]:
        index, paragraph = indexed
        separator = separator_at(separators, index)
        if paragraph.isascii():
            return io_result(Ok((paragraph + separator, Usage())))

        def measured(translated: Translated) -> tuple[str, Usage]:
            return translated.text, Usage(*usage_delta(usage, translated.usage))

        return io_result_map(
            repair_paragraph(
                run_context,
                pass_definition,
                paragraph,
                separator,
                index,
                len(paragraphs),
                source_paragraphs,
                usage,
            ),
            measured,
        )

    def collect(parts: tuple[tuple[str, Usage], ...]) -> Translated:
        return Translated(
            "".join(text for text, _ in parts),
            reduce(usage_add, (delta for _, delta in parts), usage),
        )

    return io_result_map(io_traverse(enumerate(paragraphs), paragraph_part), collect)


def enforce_pass_ascii(
    run_context: Context,
    pass_definition: PassDefinition,
    text: str,
    source_paragraphs: tuple[str, ...],
    usage: Usage,
    started_at: float,
) -> IO[Result[Translated, TranslationError]]:
    def conclude(
        result: Result[Translated, TranslationError],
    ) -> IO[Result[Translated, TranslationError]]:
        if isinstance(result, Err):
            return io_and_then(
                run_context.console.interrupt(),
                io_pure(fail_ascii(pass_definition.name, result.error)),
            )

        prompt, completion, cost = usage_delta(usage, result.value.usage)

        def report(ended_at: float) -> IO[Result[Translated, TranslationError]]:
            return io_and_then(
                run_context.console.finish(
                    stage_done_line(ended_at - started_at, prompt, completion, cost)
                ),
                io_pure(result),
            )

        return io_bind(now(run_context.clock), report)

    return io_and_then(
        run_context.console.write_partial("Enforcing ASCII... "),
        io_bind(
            ensure_ascii_output(
                run_context, pass_definition, text, source_paragraphs, usage
            ),
            conclude,
        ),
    )
