# SPDX-License-Identifier: CC0-1.0

from __future__ import annotations

from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from functools import partial, reduce
from itertools import accumulate
from typing import Final, TextIO, assert_never, final

from l2l.ascii import enforce_pass_ascii
from l2l.cache import (
    cache_lookup,
    cached_translation,
    parse_non_empty_text,
    parse_raw_text,
    parse_validated_translation,
    storable_translated_text,
    store_result,
)
from l2l.effects import CacheMiss, now, write_glossary_file, write_stdout
from l2l.errors import (
    TranslationError,
    describe,
    fail_budget,
    fail_invalid_output,
    fail_pass,
    fail_unit,
    fail_untranslated,
)
from l2l.glossary import (
    GlossaryEntry,
    entries_to_json_text,
    extraction_user_message,
    glossary_extraction_parameters,
    glossary_response_format,
    instruction_with_glossary,
    integrate_glossary_reply,
    parse_model_glossary_reply,
    select_glossary_entries_for_texts,
    substitute_glossary_terms,
)
from l2l.http import RepairOutcome, RepairPolicy, chat, repaired_call
from l2l.languages import (
    script_description,
    scripts_description,
    target_language_scripts,
)
from l2l.messages import (
    analysis_information_message,
    done_in_message,
    glossary_update_information_message,
    paragraph_mismatch_message,
    paragraph_still_differs_message,
    pass_cache_hit_message,
    pass_started_message,
    retranslate_information_message,
    retranslate_majority_message,
    retranslate_skipped_message,
    retranslate_unit_message,
    retranslation_check_message,
    retranslation_target_script_message,
    stage_done_line,
    unit_cache_hit_message,
    unit_done_message,
    unit_failed_validation_attempt,
    unit_failed_validation_final,
    unit_no_source_message,
    unit_passed_through_message,
    untranslated_kept_message,
    untranslated_problem,
    usage_line,
)
from l2l.monads import (
    IO,
    Err,
    Ok,
    Reference,
    Result,
    fold_io,
    io_and_then,
    io_bind,
    io_map,
    io_pure,
    io_result,
    io_result_bind,
    io_result_map,
    io_traverse,
    modify_reference,
    new_reference,
    result_bind,
    result_map,
    result_sequence,
)
from l2l.plans import (
    EMPTY_PASS_MODE_SET,
    AlignedWorkGroups,
    Draft,
    DraftText,
    MissingSource,
    NoDraft,
    OutsideTolerance,
    PassModeSet,
    PassPlan,
    PassthroughParagraph,
    RegroupedWorkGroups,
    TranslatableChunk,
    UnitCall,
    WithinTolerance,
    build_pass_user,
    build_unit_retry_user,
    glossary_term_problem,
    paragraph_count_verdict,
    pass_chunk_plans,
    plan_information_message,
    plan_retranslation_calls,
    plan_unit_calls,
    preceding_modes,
    resolve_work_groups,
    script_mismatch_problem,
    target_script_problem,
    unit_output_problem,
    verbose_log,
)
from l2l.prompts import (
    ParagraphToleranceDisabled,
    ParagraphToleranceWithin,
    glossary_extraction_instruction_with,
    instruction_with_parsed_languages,
)
from l2l.settings import (
    AnalysisOperation,
    ParagraphsPerCall,
    PassDefinition,
    ReviewOperation,
    TokenBudgetGrouping,
    TranslateOperation,
    UpdateGlossaryOperation,
    pass_salt,
    resolve_call_settings,
)
from l2l.text import (
    VALIDATED_OUTPUT,
    KnownScript,
    OutputVerdict,
    Translated,
    UnknownScript,
    UnvalidatedOutput,
    Usage,
    ValidatedOutput,
    cache_key,
    count_paragraphs,
    ensure_blank_line_separators,
    estimate_tokens,
    excerpt,
    make_chunks,
    paragraph_groups,
    paragraph_is_in_target_script,
    separator_at,
    source_script,
    split_paragraphs,
    split_units_to_budget,
    unit_separators,
    untranslated_paragraph,
    usage_add,
    usage_delta,
)
lazy from l2l.console import Console
lazy from l2l.context import Context
lazy from l2l.exit_state import ExitKind, ExitMessage, ExitState
lazy from l2l.json_values import JsonValue


@final
@dataclass(frozen=True, kw_only=True, slots=True)
class State:
    text: str
    analysis: str
    usage: Usage
    verdict: OutputVerdict
    glossary: tuple[GlossaryEntry, ...]


@final
@dataclass(frozen=True, slots=True)
class TranslatedReply:
    text: str


@final
@dataclass(frozen=True, slots=True)
class KeptInTargetScript:
    text: str


@final
@dataclass(frozen=True, slots=True)
class UnresolvedReply:
    pass


type RetranslationVerdict = TranslatedReply | KeptInTargetScript | UnresolvedReply


UNRESOLVED_REPLY: Final[UnresolvedReply] = UnresolvedReply()


@final
@dataclass(frozen=True, kw_only=True, slots=True)
class UnitResult:
    text: str
    verdict: OutputVerdict
    usage: Usage
    retranslation: RetranslationVerdict = UNRESOLVED_REPLY


@final
@dataclass(frozen=True, kw_only=True, slots=True)
class PassExecution:
    run_context: Context
    pass_definition: PassDefinition
    earlier_pass_modes: PassModeSet
    source_paragraphs: tuple[str, ...]
    separators: tuple[str, ...]
    chunk_plan: PassPlan


@final
@dataclass(frozen=True, kw_only=True, slots=True)
class CallEnvironment:
    run_context: Context
    pass_definition: PassDefinition
    glossary: tuple[GlossaryEntry, ...]


StateResult = Result[State, TranslationError]

PassRetry = Callable[[Usage, float], IO[StateResult]]


def same_mode_retry(
    execution: PassExecution, state: State, next_attempt: int
) -> PassRetry:
    def retry(accumulated: Usage, retry_started: float) -> IO[StateResult]:
        return run_pass_attempt(
            execution,
            replace(state, usage=accumulated),
            retry_started,
            retry_attempt=next_attempt,
        )

    return retry


def combined_output_verdict(
    current: OutputVerdict, latest: OutputVerdict
) -> OutputVerdict:
    match latest:
        case UnvalidatedOutput():
            return latest

        case ValidatedOutput():
            return current


def state_with_output(
    state: State,
    text: str,
    usage: Usage,
    verdict: OutputVerdict,
) -> State:
    return replace(
        state,
        text=text,
        usage=usage,
        verdict=combined_output_verdict(state.verdict, verdict),
    )


def untranslated_majority(flagged: int, total: int) -> bool:
    return flagged * 2 > total


def translation_with_stripped_text(translated: Translated) -> Translated:
    return Translated(translated.text.strip(), translated.usage)


def run_analysis(
    run_context: Context,
    pass_definition: PassDefinition,
    glossary: tuple[GlossaryEntry, ...],
    text: str,
    usage: Usage,
) -> IO[Result[Translated, TranslationError]]:
    model, parameters = resolve_call_settings(run_context.config, pass_definition)
    instruction = instruction_with_parsed_languages(
        pass_definition.instruction,
        run_context.source,
        pass_definition.target,
    )
    return io_result_map(
        chat(
            run_context,
            instruction_with_glossary(instruction, glossary),
            text,
            model,
            parameters,
            usage,
        ),
        translation_with_stripped_text,
    )


def analyze_document(
    run_context: Context,
    pass_definition: PassDefinition,
    glossary: tuple[GlossaryEntry, ...],
    full_text: str,
    usage: Usage,
) -> IO[Result[Translated, TranslationError]]:
    instruction = instruction_with_parsed_languages(
        pass_definition.instruction,
        run_context.source,
        pass_definition.target,
    )
    budget = max(
        run_context.config.maximum_tokens
        - estimate_tokens(instruction_with_glossary(instruction, glossary))
        - run_context.settings.analysis_reserve_tokens,
        1,
    )
    chunks = make_chunks(
        split_units_to_budget(
            split_paragraphs(full_text)[0],
            budget,
            run_context.settings.sentence_boundary_characters,
        ),
        budget,
    )
    if len(chunks) > 1:
        return io_result(
            fail_budget(
                estimate_tokens(full_text),
                run_context.config.maximum_tokens,
                len(chunks),
            )
        )

    return run_analysis(run_context, pass_definition, glossary, full_text, usage)


def pass_cache_key(
    run_context: Context,
    pass_definition: PassDefinition,
    text: str,
    glossary: tuple[GlossaryEntry, ...] = (),
) -> tuple[str, str, Mapping[str, JsonValue]]:
    model, parameters = resolve_call_settings(run_context.config, pass_definition)
    effective_target = pass_definition.target
    return (
        cache_key(
            text,
            model,
            pass_salt(
                pass_definition,
                glossary,
                effective_language=effective_target,
                source_language=run_context.source,
            ),
            overrides=parameters,
        ),
        model,
        parameters,
    )


def run_analysis_once(
    run_context: Context,
    pass_definition: PassDefinition,
    glossary: tuple[GlossaryEntry, ...],
    full_text: str,
    usage: Usage,
) -> IO[Result[Translated, TranslationError]]:
    key, _, _ = pass_cache_key(run_context, pass_definition, full_text, glossary)
    return cached_translation(
        run_context,
        key,
        usage,
        compute=partial(
            analyze_document, run_context, pass_definition, glossary, full_text, usage
        ),
        hit_log=verbose_log(run_context, pass_cache_hit_message(pass_definition.name)),
        parse=parse_validated_translation(usage),
    )


def log_stage(
    console: Console,
    label: str,
    started_at: float,
    ended_at: float,
    start_usage: Usage,
    end_usage: Usage,
) -> IO[None]:
    prompt, completion, cost = usage_delta(start_usage, end_usage)
    return console.log(
        usage_line(label, ended_at - started_at, prompt, completion, cost)
    )


def finish_pass_stage(
    run_context: Context,
    pass_definition: PassDefinition,
    previous_usage: Usage,
    next_state: State,
    started_at: float,
    source_paragraphs: tuple[str, ...],
    retry_same_mode: PassRetry,
    retry_attempt: int,
) -> IO[StateResult]:
    def after_stage(ended_at: float) -> IO[StateResult]:
        def concluded(_: None) -> IO[StateResult]:
            return conclude_state(
                run_context,
                pass_definition,
                next_state,
                source_paragraphs,
                retry_same_mode,
                retry_attempt,
            )

        return io_bind(
            log_stage(
                run_context.console,
                "Done",
                started_at,
                ended_at,
                previous_usage,
                next_state.usage,
            ),
            concluded,
        )

    return io_bind(now(run_context.clock), after_stage)


def enforce_ascii_state(
    run_context: Context,
    pass_definition: PassDefinition,
    state: State,
    source_paragraphs: tuple[str, ...],
) -> IO[StateResult]:
    if not pass_definition.ascii:
        return io_result(Ok(state))

    def state_with_translated(translated: Translated) -> State:
        return replace(
            state,
            text=translated.text,
            usage=translated.usage,
        )

    def enforce(ascii_started: float) -> IO[StateResult]:
        return io_result_map(
            enforce_pass_ascii(
                run_context,
                pass_definition,
                state.text,
                source_paragraphs,
                state.usage,
                ascii_started,
            ),
            state_with_translated,
        )

    return io_bind(now(run_context.clock), enforce)


def retranslate_state(
    run_context: Context,
    pass_definition: PassDefinition,
    state: State,
    source_paragraphs: tuple[str, ...],
    retry_same_mode: PassRetry,
    retry_attempt: int,
) -> IO[StateResult]:
    def after_retranslation(
        result: Result[Translated, TranslationError],
    ) -> IO[StateResult]:
        if isinstance(result, Err):
            return io_result(Err(result.error))

        return enforce_ascii_state(
            run_context,
            pass_definition,
            state_with_output(
                state,
                result.value.text,
                result.value.usage,
                result.value.verdict,
            ),
            source_paragraphs,
        )

    def retranslation_stage(retranslation_started: float) -> IO[StateResult]:
        return io_bind(
            retranslate_untranslated(
                run_context,
                pass_definition,
                state,
                source_paragraphs,
                retranslation_started,
                retry_same_mode,
                retry_attempt,
            ),
            after_retranslation,
        )

    return io_bind(now(run_context.clock), retranslation_stage)


def conclude_state(
    run_context: Context,
    pass_definition: PassDefinition,
    state: State,
    source_paragraphs: tuple[str, ...],
    retry_same_mode: PassRetry,
    retry_attempt: int,
) -> IO[StateResult]:
    match pass_definition.mode:
        case "analysis" | "update_glossary":
            return io_result(Ok(state))

        case "translate" | "review":
            if pass_definition.retranslate_untranslated:
                return retranslate_state(
                    run_context,
                    pass_definition,
                    state,
                    source_paragraphs,
                    retry_same_mode,
                    retry_attempt,
                )

            return enforce_ascii_state(
                run_context, pass_definition, state, source_paragraphs
            )


@final
@dataclass(frozen=True, slots=True)
class ParagraphCountsMatch:
    flagged: tuple[int, ...]


@final
@dataclass(frozen=True, slots=True)
class ParagraphCountsMismatch:
    pass


type ParagraphCounts = ParagraphCountsMatch | ParagraphCountsMismatch


@final
@dataclass(frozen=True, kw_only=True, slots=True)
class RetranslationCheck:
    counts: ParagraphCounts
    work_paragraphs: tuple[str, ...]
    separators: tuple[str, ...]
    target_language: str
    target_scripts: tuple[str, ...]
    source_script_display: str
    target_scripts_display: str


@final
@dataclass(frozen=True, kw_only=True, slots=True)
class RetranslationRun:
    environment: CallEnvironment
    check: RetranslationCheck
    flagged: tuple[int, ...]
    source_paragraphs: tuple[str, ...]
    calls: tuple[UnitCall, ...]
    usage: Usage
    started_at: float


@final
@dataclass(frozen=True, kw_only=True, slots=True)
class MissingUnitCall:
    index: int


def unit_call_at(
    calls_by_index: Mapping[int, UnitCall], index: int
) -> Result[UnitCall, MissingUnitCall]:
    if index in calls_by_index:
        return Ok(calls_by_index[index])

    return Err(MissingUnitCall(index=index))


@final
@dataclass(frozen=True, slots=True)
class NoBestEffortRetention:
    pass


@final
@dataclass(frozen=True, slots=True)
class BestEffortRetention:
    index: int
    body: str


type BestEffortRetentionState = NoBestEffortRetention | BestEffortRetention


@final
@dataclass(frozen=True, kw_only=True, slots=True)
class RetranslationEvaluation:
    outcome: Result[Translated, TranslationError]
    target_script_kept: tuple[tuple[int, str], ...]
    best_effort_kept: BestEffortRetentionState


def untranslated_paragraph_indices(
    source_paragraphs: tuple[str, ...],
    work_paragraphs: tuple[str, ...],
    target_scripts: tuple[str, ...],
    character_map: Mapping[str, str],
) -> tuple[int, ...]:
    return tuple(
        index
        for index, (source, output) in enumerate(
            zip(source_paragraphs, work_paragraphs, strict=True)
        )
        if untranslated_paragraph(source, output, target_scripts, character_map)
    )


def retranslation_check(
    run_context: Context,
    pass_definition: PassDefinition,
    text: str,
    source_paragraphs: tuple[str, ...],
) -> RetranslationCheck:
    work_paragraphs, separators = split_paragraphs(text)
    target_language = pass_definition.target
    target_scripts = target_language_scripts(target_language)
    detected_source_script = source_script(source_paragraphs)
    source_script_display: str
    match detected_source_script:
        case KnownScript(code=source_script_code):
            source_script_display = script_description(source_script_code)

        case UnknownScript():
            source_script_display = "unknown"

        case _:
            assert_never(detected_source_script)

    return RetranslationCheck(
        counts=(
            ParagraphCountsMatch(
                flagged=untranslated_paragraph_indices(
                    source_paragraphs,
                    work_paragraphs,
                    target_scripts,
                    run_context.settings.ascii_character_map,
                )
            )
            if len(work_paragraphs) == len(source_paragraphs)
            else ParagraphCountsMismatch()
        ),
        work_paragraphs=work_paragraphs,
        separators=separators,
        target_language=target_language.text,
        target_scripts=target_scripts,
        source_script_display=source_script_display,
        target_scripts_display=(
            scripts_description(target_scripts) if target_scripts else ""
        ),
    )


def classify_retranslation_reply(
    source_paragraph: str,
    reply: str,
    target_scripts: tuple[str, ...],
    character_map: Mapping[str, str],
) -> RetranslationVerdict:
    if not untranslated_paragraph(
        source_paragraph, reply, target_scripts, character_map
    ):
        return TranslatedReply(reply)

    if paragraph_is_in_target_script(reply, target_scripts):
        return KeptInTargetScript(reply)

    return UnresolvedReply()


def retranslation_reply_text(verdict: RetranslationVerdict) -> str:
    match verdict:
        case TranslatedReply(text=text) | KeptInTargetScript(text=text):
            return text

        case UnresolvedReply():
            return ""


def retranslation_from_cache_result(
    cache_result: Result[RetranslationVerdict, CacheMiss],
) -> RetranslationVerdict:
    match cache_result:
        case Ok(verdict):
            return verdict

        case _:
            return UNRESOLVED_REPLY


def retranslation_cacheable(
    check: RetranslationCheck,
    source_paragraphs: tuple[str, ...],
    character_map: Mapping[str, str],
    index: int,
) -> Callable[[str], Result[RetranslationVerdict, CacheMiss]]:
    def cacheable(text: str) -> Result[RetranslationVerdict, CacheMiss]:
        match classify_retranslation_reply(
            source_paragraphs[index], text, check.target_scripts, character_map
        ):
            case TranslatedReply() | KeptInTargetScript() as verdict:
                return Ok(verdict)

            case UnresolvedReply():
                return Err(CacheMiss())

    return cacheable


def evaluate_retranslation(
    run_context: Context,
    pass_definition: PassDefinition,
    check: RetranslationCheck,
    flagged: tuple[int, ...],
    units: tuple[UnitResult, ...],
    usage: Usage,
) -> RetranslationEvaluation:
    texts = tuple(unit.text for unit in units)

    def body_without_separator(index: int) -> tuple[int, str]:
        return index, texts[index].removesuffix(separator_at(check.separators, index))

    def target_script_body(index: int) -> tuple[tuple[int, str], ...]:
        match units[index].retranslation:
            case KeptInTargetScript(text=text):
                return ((index, text),)

            case _:
                return ()

    target_script_kept = tuple(
        body for index in flagged for body in target_script_body(index)
    )
    unresolved = tuple(
        body_without_separator(index)
        for index in flagged
        if isinstance(units[index].retranslation, UnresolvedReply)
    )
    total_usage = reduce(usage_add, (unit.usage for unit in units), usage)
    joined_text = "".join(texts)

    if unresolved and not run_context.best_effort:
        index, body = unresolved[0]
        return RetranslationEvaluation(
            outcome=fail_untranslated(pass_definition.name, index, excerpt(body)),
            target_script_kept=target_script_kept,
            best_effort_kept=NoBestEffortRetention(),
        )

    if not unresolved:
        return RetranslationEvaluation(
            outcome=Ok(Translated(joined_text, total_usage)),
            target_script_kept=target_script_kept,
            best_effort_kept=NoBestEffortRetention(),
        )

    index, body = unresolved[0]
    return RetranslationEvaluation(
        outcome=Ok(
            Translated(
                joined_text,
                total_usage,
                UnvalidatedOutput(untranslated_problem(index, excerpt(body))),
            )
        ),
        target_script_kept=target_script_kept,
        best_effort_kept=BestEffortRetention(index, body),
    )


def announce_retranslation_evaluation(
    run_context: Context,
    pass_definition: PassDefinition,
    total_paragraphs: int,
    evaluation: RetranslationEvaluation,
) -> IO[None]:
    verify_kept = reduce(
        io_and_then,
        (
            verbose_log(
                run_context,
                retranslation_target_script_message(
                    pass_definition.name,
                    index,
                    total_paragraphs,
                    excerpt(body),
                ),
            )
            for index, body in evaluation.target_script_kept
        ),
        io_pure(None),
    )

    def announce_kept(_: None) -> IO[None]:
        match evaluation.best_effort_kept:
            case NoBestEffortRetention():
                return io_pure(None)

            case BestEffortRetention(index=index, body=body):
                return run_context.console.log(
                    untranslated_kept_message(
                        pass_definition.name,
                        index,
                        total_paragraphs,
                        excerpt(body),
                    )
                )

    return io_bind(verify_kept, announce_kept)


def combine_retranslated_units(
    run_context: Context,
    pass_definition: PassDefinition,
    check: RetranslationCheck,
    flagged: tuple[int, ...],
    units: tuple[UnitResult, ...],
    usage: Usage,
) -> IO[Result[Translated, TranslationError]]:
    evaluation = evaluate_retranslation(
        run_context, pass_definition, check, flagged, units, usage
    )
    return io_and_then(
        announce_retranslation_evaluation(
            run_context,
            pass_definition,
            len(check.work_paragraphs),
            evaluation,
        ),
        io_pure(evaluation.outcome),
    )


def retranslate_indexed_paragraph(
    run: RetranslationRun,
    calls_by_index: Mapping[int, UnitCall],
    indexed: tuple[int, str],
) -> IO[Result[UnitResult, TranslationError]]:
    index, paragraph = indexed
    check = run.check
    match unit_call_at(calls_by_index, index):
        case Ok(call):
            return io_and_then(
                verbose_log(
                    run.environment.run_context,
                    retranslate_unit_message(
                        run.environment.pass_definition.name,
                        call.index + 1,
                        call.total,
                    ),
                ),
                run_single_call(
                    run.environment,
                    call,
                    run.usage,
                    retranslation_cacheable(
                        check,
                        run.source_paragraphs,
                        run.environment.run_context.settings.ascii_character_map,
                        index,
                    ),
                ),
            )

        case Err(_):
            return io_result(
                Ok(
                    UnitResult(
                        text=paragraph + separator_at(check.separators, index),
                        verdict=VALIDATED_OUTPUT,
                        usage=Usage(),
                        retranslation=classify_retranslation_reply(
                            run.source_paragraphs[index],
                            paragraph,
                            check.target_scripts,
                            run.environment.run_context.settings.ascii_character_map,
                        ),
                    )
                )
            )


def conclude_retranslation(
    run_context: Context,
    result: Result[Translated, TranslationError],
    usage: Usage,
    started_at: float,
) -> IO[Result[Translated, TranslationError]]:
    if isinstance(result, Err):
        return io_and_then(run_context.console.interrupt(), io_result(result))

    prompt, completion, cost = usage_delta(usage, result.value.usage)

    def report(ended_at: float) -> IO[Result[Translated, TranslationError]]:
        return io_and_then(
            run_context.console.finish(
                stage_done_line(ended_at - started_at, prompt, completion, cost)
            ),
            io_result(result),
        )

    return io_bind(now(run_context.clock), report)


def run_retranslation(
    run: RetranslationRun,
) -> IO[Result[Translated, TranslationError]]:
    run_context = run.environment.run_context
    pass_definition = run.environment.pass_definition

    def units_result(
        units: tuple[UnitResult, ...],
    ) -> IO[Result[Translated, TranslationError]]:
        return combine_retranslated_units(
            run_context,
            pass_definition,
            run.check,
            run.flagged,
            units,
            run.usage,
        )

    calls_by_index = dict(zip(run.flagged, run.calls, strict=True))

    def concluded(
        result: Result[Translated, TranslationError],
    ) -> IO[Result[Translated, TranslationError]]:
        return conclude_retranslation(run_context, result, run.usage, run.started_at)

    return io_bind(
        io_result_bind(
            io_traverse(
                enumerate(run.check.work_paragraphs),
                partial(retranslate_indexed_paragraph, run, calls_by_index),
            ),
            units_result,
        ),
        concluded,
    )


def retranslation_majority_retry(
    run_context: Context,
    pass_definition: PassDefinition,
    check: RetranslationCheck,
    flagged: tuple[int, ...],
    usage: Usage,
    retry_same_mode: PassRetry,
) -> IO[Result[Translated, TranslationError]]:
    def escalate(
        retry_started: float,
    ) -> IO[Result[Translated, TranslationError]]:
        def lifted(outcome: StateResult) -> Result[Translated, TranslationError]:
            if isinstance(outcome, Err):
                return Err(outcome.error)

            return Ok(
                Translated(
                    outcome.value.text,
                    outcome.value.usage,
                    outcome.value.verdict,
                )
            )

        return io_map(retry_same_mode(usage, retry_started), lifted)

    return io_and_then(
        run_context.console.log(
            retranslate_majority_message(
                pass_definition.name,
                len(flagged),
                len(check.work_paragraphs),
            )
        ),
        io_bind(now(run_context.clock), escalate),
    )


def retranslate_untranslated(
    run_context: Context,
    pass_definition: PassDefinition,
    state: State,
    source_paragraphs: tuple[str, ...],
    started_at: float,
    retry_same_mode: PassRetry,
    retry_attempt: int,
) -> IO[Result[Translated, TranslationError]]:
    text = state.text
    analysis = state.analysis
    usage = state.usage
    glossary = state.glossary
    check = retranslation_check(run_context, pass_definition, text, source_paragraphs)

    def retranslate_flagged(
        flagged: tuple[int, ...],
    ) -> IO[Result[Translated, TranslationError]]:
        if not flagged:
            return io_result(Ok(Translated(text, usage)))

        if retry_attempt == 0 and untranslated_majority(
            len(flagged), len(check.work_paragraphs)
        ):
            return retranslation_majority_retry(
                run_context, pass_definition, check, flagged, usage, retry_same_mode
            )

        run = RetranslationRun(
            environment=CallEnvironment(
                run_context=run_context,
                pass_definition=pass_definition,
                glossary=glossary,
            ),
            check=check,
            flagged=flagged,
            source_paragraphs=source_paragraphs,
            calls=plan_retranslation_calls(
                run_context,
                pass_definition,
                source_paragraphs,
                check.work_paragraphs,
                flagged,
                check.separators,
                analysis,
                glossary,
            ),
            usage=usage,
            started_at=started_at,
        )
        return io_and_then(
            run_context.console.log(
                retranslate_information_message(
                    pass_definition.name,
                    len(flagged),
                    len(check.work_paragraphs),
                )
            ),
            io_and_then(
                run_context.console.log(
                    retranslation_check_message(
                        check.target_language,
                        check.source_script_display,
                        check.target_scripts_display,
                    )
                ),
                run_retranslation(run),
            ),
        )

    match check.counts:
        case ParagraphCountsMismatch():
            return io_and_then(
                verbose_log(
                    run_context,
                    retranslate_skipped_message(
                        pass_definition.name,
                        len(check.work_paragraphs),
                        len(source_paragraphs),
                    ),
                ),
                io_result(Ok(Translated(text, usage))),
            )

        case ParagraphCountsMatch(flagged=flagged):
            return retranslate_flagged(flagged)


def run_analysis_pass(
    execution: PassExecution,
    state: State,
    started_at: float,
) -> IO[StateResult]:
    run_context = execution.run_context
    pass_definition = execution.pass_definition

    def after_analysis(
        analysis_result: Result[Translated, TranslationError],
    ) -> IO[StateResult]:
        if isinstance(analysis_result, Err):
            return io_result(fail_pass(pass_definition.name, analysis_result.error))

        outcome = analysis_result.value
        return finish_pass_stage(
            run_context,
            pass_definition,
            state.usage,
            replace(
                state,
                analysis=outcome.text,
                usage=outcome.usage,
            ),
            started_at,
            execution.source_paragraphs,
            same_mode_retry(execution, state, 1),
            0,
        )

    return io_and_then(
        verbose_log(
            run_context,
            analysis_information_message(
                pass_definition.name, len(state.text), estimate_tokens(state.text)
            ),
        ),
        io_bind(
            run_analysis_once(
                run_context, pass_definition, state.glossary, state.text, state.usage
            ),
            after_analysis,
        ),
    )


@final
@dataclass(frozen=True, kw_only=True, slots=True)
class ParsedGlossaryReply:
    text: str
    entries: tuple[GlossaryEntry, ...]
    usage: Usage


def translated_to_glossary_reply(
    update_path: str,
    translated: Translated,
) -> Result[ParsedGlossaryReply, TranslationError]:
    match parse_model_glossary_reply(translated.text, update_path):
        case Ok(entries):
            return Ok(
                ParsedGlossaryReply(
                    text=translated.text,
                    entries=entries,
                    usage=translated.usage,
                )
            )

        case Err(error):
            return Err(error)


def run_update_glossary_once(
    run_context: Context,
    pass_definition: PassDefinition,
    target_language: str,
    state: State,
    update_path: str,
) -> IO[Result[ParsedGlossaryReply, TranslationError]]:
    key, model, resolved_parameters = pass_cache_key(
        run_context, pass_definition, state.text
    )
    # The defaults are program constants, so the cache key over the
    # resolved settings stays stable.
    parameters = glossary_extraction_parameters(resolved_parameters)

    def storable_reply_text(reply: ParsedGlossaryReply) -> Result[str, CacheMiss]:
        return Ok(reply.text)

    def compute() -> IO[Result[ParsedGlossaryReply, TranslationError]]:
        return io_map(
            chat(
                run_context,
                glossary_extraction_instruction_with(
                    pass_definition.instruction, state.text, pass_definition.target
                ),
                extraction_user_message(target_language, state.text),
                model,
                parameters,
                state.usage,
                response_format=glossary_response_format(
                    run_context.no_structured_output
                ),
            ),
            lambda reply: result_bind(
                reply, partial(translated_to_glossary_reply, update_path)
            ),
        )

    def compute_and_store() -> IO[Result[ParsedGlossaryReply, TranslationError]]:
        return io_bind(
            compute(),
            partial(store_result, run_context, key, storable_text=storable_reply_text),
        )

    def use_cached_text(
        cached: Result[str, CacheMiss],
    ) -> IO[Result[ParsedGlossaryReply, TranslationError]]:
        match cached:
            case Err(_):
                return compute_and_store()

            case Ok(text):
                match translated_to_glossary_reply(
                    update_path, Translated(text, state.usage)
                ):
                    case Ok(reply):
                        return io_and_then(
                            verbose_log(
                                run_context,
                                pass_cache_hit_message(pass_definition.name),
                            ),
                            io_result(Ok(reply)),
                        )

                    case Err(error):
                        # A corrupt cached reply is not a clean cache miss: say
                        # so in the verbose log, then recompute as a miss would.
                        return io_and_then(
                            verbose_log(
                                run_context,
                                f"l2l: cached glossary reply for pass "
                                f"[{pass_definition.name}] did not parse, "
                                f"recomputing: {describe(error)}",
                            ),
                            compute_and_store(),
                        )

    return io_bind(cache_lookup(run_context, key, parse_raw_text), use_cached_text)


def apply_glossary_update(
    execution: PassExecution,
    state: State,
    started_at: float,
    update_path: str,
    reply_result: Result[ParsedGlossaryReply, TranslationError],
) -> IO[StateResult]:
    run_context = execution.run_context
    pass_definition = execution.pass_definition
    if isinstance(reply_result, Err):
        return io_result(fail_pass(pass_definition.name, reply_result.error))

    reply = reply_result.value
    merged = integrate_glossary_reply(
        state.glossary, reply.entries, pass_definition.include_types
    )

    def after_write(written: Result[None, TranslationError]) -> IO[StateResult]:
        if isinstance(written, Err):
            return io_result(fail_pass(pass_definition.name, written.error))

        return finish_pass_stage(
            run_context,
            pass_definition,
            state.usage,
            replace(
                state,
                usage=reply.usage,
                glossary=merged,
            ),
            started_at,
            execution.source_paragraphs,
            same_mode_retry(execution, state, 1),
            0,
        )

    return io_bind(
        write_glossary_file(update_path, entries_to_json_text(merged)),
        after_write,
    )


def run_update_glossary_pass(
    execution: PassExecution,
    state: State,
    started_at: float,
    update_path: str,
) -> IO[StateResult]:
    run_context = execution.run_context
    pass_definition = execution.pass_definition
    target_language = pass_definition.target.text

    def updated(
        reply: Result[ParsedGlossaryReply, TranslationError],
    ) -> IO[StateResult]:
        return apply_glossary_update(execution, state, started_at, update_path, reply)

    return io_and_then(
        verbose_log(
            run_context,
            glossary_update_information_message(
                pass_definition.name,
                target_language,
                len(state.text),
                estimate_tokens(state.text),
            ),
        ),
        io_bind(
            run_update_glossary_once(
                run_context, pass_definition, target_language, state, update_path
            ),
            updated,
        ),
    )


def unit_result_from_repair(
    outcome: Result[RepairOutcome, TranslationError],
) -> Result[UnitResult, TranslationError]:
    def unit_result(repaired: RepairOutcome) -> UnitResult:
        return UnitResult(
            text=repaired.text,
            verdict=repaired.verdict,
            usage=repaired.usage,
        )

    return result_map(outcome, unit_result)


def run_unit(
    environment: CallEnvironment,
    call: UnitCall,
    usage: Usage,
) -> IO[Result[UnitResult, TranslationError]]:
    run_context = environment.run_context
    pass_definition = environment.pass_definition
    target_language = pass_definition.target
    target_scripts = target_language_scripts(target_language)
    unit_texts: tuple[str, ...]
    match call.draft:
        case DraftText(text=work_text):
            unit_texts = (call.source_chunk, work_text)

        case NoDraft():
            unit_texts = (call.source_chunk,)

        case _:
            assert_never(call.draft)

    unit_glossary_entries = select_glossary_entries_for_texts(
        environment.glossary,
        unit_texts,
    )

    def substituted(text: str) -> str:
        if not pass_definition.substitute_glossary_terms:
            return text

        return substitute_glossary_terms(unit_glossary_entries, text)

    substituted_source_chunk = substituted(call.source_chunk)
    substituted_draft: Draft
    match call.draft:
        case DraftText(text=work_text):
            substituted_draft = DraftText(substituted(work_text))

        case NoDraft():
            substituted_draft = NoDraft()

        case _:
            assert_never(call.draft)

    substituted_context = tuple(substituted(paragraph) for paragraph in call.context)

    def validate(output: str) -> OutputVerdict:
        return next(
            (
                verdict
                for verdict in (
                    unit_output_problem(
                        call.source_chunk,
                        output,
                        run_context.settings,
                        pass_definition.paragraph_tolerance,
                        pass_definition.output.maximum_characters,
                    ),
                    glossary_term_problem(output, unit_glossary_entries),
                    target_script_problem(output, target_language.text, target_scripts),
                    script_mismatch_problem(
                        call.source_chunk,
                        call.draft,
                        output,
                        run_context.source,
                    ),
                )
                if isinstance(verdict, UnvalidatedOutput)
            ),
            VALIDATED_OUTPUT,
        )

    def build_retry_user(bad_output: str, problem: str) -> str:
        return build_unit_retry_user(
            substituted_source_chunk,
            substituted_draft,
            substituted_context,
            bad_output,
            problem,
            call.translated_context,
        )

    def on_repair(failed: int, problem: str) -> IO[None]:
        return verbose_log(
            run_context,
            unit_failed_validation_attempt(
                pass_definition.name,
                call.index + 1,
                call.total,
                problem,
                failed,
                run_context.settings.unit_fix_attempts,
            ),
        )

    def on_exhausted(bad_output: str, problem: str) -> IO[None]:
        return run_context.console.log(
            unit_failed_validation_final(
                pass_definition.name,
                call.index + 1,
                call.total,
                run_context.settings.unit_fix_attempts,
                problem,
                run_context.best_effort,
            )
        )

    return io_map(
        repaired_call(
            run_context,
            call.model,
            call.parameters,
            instruction_with_glossary(
                instruction_with_parsed_languages(
                    pass_definition.instruction,
                    run_context.source,
                    target_language,
                ),
                unit_glossary_entries,
            ),
            build_pass_user(
                substituted_source_chunk,
                substituted_draft,
                call.analysis,
                substituted_context,
            ),
            RepairPolicy(
                validate=validate,
                build_retry_user=build_retry_user,
                maximum_repairs=run_context.settings.unit_fix_attempts,
                on_repair=on_repair,
                on_exhausted=on_exhausted,
            ),
        )(usage),
        unit_result_from_repair,
    )


def translated_reply(text: str) -> Result[RetranslationVerdict, CacheMiss]:
    return Ok(TranslatedReply(text))


def stored_verdict_translated(verdict: RetranslationVerdict) -> Translated:
    # only the text is consumed downstream; usage and verdict live on the
    # UnitResult that carries the stored verdict
    return Translated(retranslation_reply_text(verdict), Usage(), VALIDATED_OUTPUT)


def unit_storable_text(
    parse_cached: Callable[[str], Result[RetranslationVerdict, CacheMiss]],
) -> Callable[[UnitResult], Result[str, CacheMiss]]:
    def cached_translated(text: str) -> Result[Translated, CacheMiss]:
        return result_map(parse_cached(text), stored_verdict_translated)

    def storable_text(unit: UnitResult) -> Result[str, CacheMiss]:
        return storable_translated_text(cached_translated)(
            Translated(unit.text, unit.usage, unit.verdict)
        )

    return storable_text


def run_single_call(
    environment: CallEnvironment,
    call: UnitCall,
    usage: Usage,
    parse_cached: Callable[
        [str], Result[RetranslationVerdict, CacheMiss]
    ] = translated_reply,
) -> IO[Result[UnitResult, TranslationError]]:
    run_context = environment.run_context
    pass_definition = environment.pass_definition

    def store_unit_result(
        result: Result[UnitResult, TranslationError],
    ) -> IO[Result[UnitResult, TranslationError]]:
        if isinstance(result, Err):
            return io_result(fail_unit(pass_definition.name, call.index, result.error))

        outcome = result.value
        stored_verdict = retranslation_from_cache_result(parse_cached(outcome.text))
        stored = io_and_then(
            store_result(
                run_context,
                call.key,
                result,
                unit_storable_text(parse_cached),
            ),
            verbose_log(
                run_context,
                unit_done_message(pass_definition.name, call.index + 1, call.total),
            ),
        )
        return io_and_then(
            stored,
            io_result(
                Ok(
                    UnitResult(
                        text=outcome.text + call.trailing_separator,
                        verdict=outcome.verdict,
                        usage=Usage(*usage_delta(usage, outcome.usage)),
                        retranslation=stored_verdict,
                    )
                )
            ),
        )

    def parsed_cached_text(text: str) -> Result[RetranslationVerdict, CacheMiss]:
        return result_bind(parse_non_empty_text(text), parse_cached)

    def continue_after_cache_lookup(
        cached: Result[RetranslationVerdict, CacheMiss],
    ) -> IO[Result[UnitResult, TranslationError]]:
        match cached:
            case Ok(verdict):
                return io_and_then(
                    verbose_log(
                        run_context,
                        unit_cache_hit_message(
                            pass_definition.name, call.index + 1, call.total
                        ),
                    ),
                    io_result(
                        Ok(
                            UnitResult(
                                text=retranslation_reply_text(verdict)
                                + call.trailing_separator,
                                verdict=VALIDATED_OUTPUT,
                                usage=Usage(),
                                retranslation=verdict,
                            )
                        )
                    ),
                )

            case _:
                return io_bind(run_unit(environment, call, usage), store_unit_result)

    return io_bind(
        cache_lookup(run_context, call.key, parse=parsed_cached_text),
        continue_after_cache_lookup,
    )


def state_after_units(state: State, units: tuple[UnitResult, ...]) -> State:
    first_unvalidated = next(
        (unit.verdict for unit in units if isinstance(unit.verdict, UnvalidatedOutput)),
        VALIDATED_OUTPUT,
    )
    return state_with_output(
        state,
        ensure_blank_line_separators("".join(unit.text for unit in units)),
        reduce(usage_add, (unit.usage for unit in units), state.usage),
        first_unvalidated,
    )


def dispatch_calls(
    calls: tuple[IO[Result[UnitResult, TranslationError]], ...],
    paragraph_counts: tuple[int, ...],
    progress: Callable[[int], IO[None]],
    maximum_concurrent_calls: int,
) -> IO[Result[tuple[UnitResult, ...], TranslationError]]:
    if maximum_concurrent_calls == 1:
        done_by_call = tuple(accumulate(paragraph_counts))

        def counted_call(
            indexed: tuple[IO[Result[UnitResult, TranslationError]], int],
        ) -> IO[Result[UnitResult, TranslationError]]:
            call, done = indexed

            def counted(
                outcome: Result[UnitResult, TranslationError],
            ) -> IO[Result[UnitResult, TranslationError]]:
                return io_and_then(progress(done), io_result(outcome))

            return io_bind(call, counted)

        return io_traverse(tuple(zip(calls, done_by_call, strict=True)), counted_call)

    def run_one(
        completed: Reference[int],
        call: IO[Result[UnitResult, TranslationError]],
        paragraph_count: int,
    ) -> Result[UnitResult, TranslationError]:
        outcome = call.run()
        done = modify_reference(
            completed, lambda counted: counted + paragraph_count
        ).run()
        progress(done).run()
        return outcome

    def dispatch(
        completed: Reference[int],
    ) -> IO[Result[tuple[UnitResult, ...], TranslationError]]:
        with ThreadPoolExecutor(max_workers=maximum_concurrent_calls) as executor:
            futures = tuple(
                executor.submit(partial(run_one, completed), call, paragraph_count)
                for call, paragraph_count in zip(calls, paragraph_counts, strict=True)
            )
            outcomes = tuple(future.result() for future in futures)

        # Completion order is nondeterministic, so the last emitted progress
        # count can be lower than the total; re-emit the final count.
        return io_and_then(
            progress(sum(paragraph_counts)), io_result(result_sequence(outcomes))
        )

    return io_bind(new_reference(0), dispatch)


def run_units(
    environment: CallEnvironment,
    work_groups: tuple[tuple[str, ...], ...],
    plan: tuple[tuple[str, ...], ...],
    trailing_separators: tuple[str, ...],
    analysis: str,
    usage: Usage,
    retry_attempt: int = 0,
    earlier_pass_modes: PassModeSet = EMPTY_PASS_MODE_SET,
) -> IO[Result[tuple[UnitResult, ...], TranslationError]]:
    run_context = environment.run_context
    pass_definition = environment.pass_definition
    calls = plan_unit_calls(
        run_context,
        pass_definition,
        plan,
        work_groups,
        trailing_separators,
        analysis,
        retry_attempt,
        environment.glossary,
        earlier_pass_modes,
    )
    total_paragraphs = sum(len(group) for group in work_groups)
    match pass_definition.paragraph_grouping:
        case ParagraphsPerCall():
            shown_paragraph_total = total_paragraphs

        case TokenBudgetGrouping():
            shown_paragraph_total = 0

    def note_paragraphs_done(done: int) -> IO[None]:
        return run_context.console.paragraph_progress(done, shown_paragraph_total)

    def run_call(call: UnitCall) -> IO[Result[UnitResult, TranslationError]]:
        match call.source:
            case MissingSource(passthrough=text):
                return io_and_then(
                    verbose_log(
                        run_context,
                        unit_no_source_message(
                            pass_definition.name, call.index + 1, call.total
                        ),
                    ),
                    io_result(
                        Ok(
                            UnitResult(
                                text=text + call.trailing_separator,
                                verdict=VALIDATED_OUTPUT,
                                usage=Usage(),
                            )
                        )
                    ),
                )

            case PassthroughParagraph(passthrough=text):
                return io_and_then(
                    verbose_log(
                        run_context,
                        unit_passed_through_message(
                            pass_definition.name, call.index + 1, call.total
                        ),
                    ),
                    io_result(
                        Ok(
                            UnitResult(
                                text=text + call.trailing_separator,
                                verdict=VALIDATED_OUTPUT,
                                usage=Usage(),
                            )
                        )
                    ),
                )

            case TranslatableChunk():
                return run_single_call(environment, call, usage)

    return io_and_then(
        note_paragraphs_done(0),
        dispatch_calls(
            tuple(run_call(call) for call in calls),
            tuple(len(group) for group in work_groups),
            note_paragraphs_done,
            pass_definition.concurrent_calls,
        ),
    )


def unit_plan_for_pass(
    pass_definition: PassDefinition,
    chunk_plan: PassPlan,
    source_paragraphs: tuple[str, ...],
) -> tuple[tuple[str, ...], ...]:
    return paragraph_groups(
        source_paragraphs,
        pass_definition.paragraph_grouping,
        chunk_plan.chunk_budget,
    )


def run_text_pass_once(
    execution: PassExecution,
    state: State,
    started_at: float,
    retry_attempt: int,
    retry_same_mode: PassRetry,
) -> IO[StateResult]:
    run_context = execution.run_context
    pass_definition = execution.pass_definition
    plan = unit_plan_for_pass(
        pass_definition, execution.chunk_plan, execution.source_paragraphs
    )

    work_paragraphs, _ = split_paragraphs(state.text)
    work_group_resolution = resolve_work_groups(
        pass_definition.paragraph_grouping,
        work_paragraphs,
        plan,
        pass_definition.name,
        execution.chunk_plan.chunk_budget,
    )
    work_groups: tuple[tuple[str, ...], ...]
    reported_warning: IO[None]
    match work_group_resolution:
        case AlignedWorkGroups(groups=groups):
            work_groups = groups
            reported_warning = io_pure(None)

        case RegroupedWorkGroups(groups=groups, warning=warning):
            work_groups = groups
            reported_warning = run_context.console.log(warning)

        case _:
            assert_never(work_group_resolution)

    def run_units_after_warning(_: None) -> IO[StateResult]:
        def after_units(
            units_result: Result[tuple[UnitResult, ...], TranslationError],
        ) -> IO[StateResult]:
            if isinstance(units_result, Err):
                return io_result(units_result)

            return finish_pass_stage(
                run_context,
                pass_definition,
                state.usage,
                state_after_units(state, units_result.value),
                started_at,
                execution.source_paragraphs,
                retry_same_mode,
                retry_attempt,
            )

        environment = CallEnvironment(
            run_context=run_context,
            pass_definition=pass_definition,
            glossary=state.glossary,
        )
        return io_and_then(
            verbose_log(
                run_context,
                plan_information_message(pass_definition, work_paragraphs, work_groups),
            ),
            io_bind(
                run_units(
                    environment,
                    work_groups,
                    plan,
                    unit_separators(plan, execution.separators),
                    state.analysis,
                    state.usage,
                    retry_attempt,
                    execution.earlier_pass_modes,
                ),
                after_units,
            ),
        )

    return io_bind(reported_warning, run_units_after_warning)


def run_pass_attempt(
    execution: PassExecution,
    state: State,
    started_at: float,
    retry_attempt: int = 0,
) -> IO[StateResult]:
    return run_text_pass_once(
        execution,
        state,
        started_at,
        retry_attempt,
        same_mode_retry(execution, state, retry_attempt + 1),
    )


def after_paragraph_retry(
    run_context: Context,
    pass_definition: PassDefinition,
    source_count: int,
    tolerance: int,
    result: StateResult,
) -> IO[StateResult]:
    if isinstance(result, Err):
        return io_result(result)

    match paragraph_count_verdict(
        count_paragraphs(result.value.text), source_count, tolerance
    ):
        case WithinTolerance():
            return io_result(result)

        case OutsideTolerance(count=count):
            return io_and_then(
                run_context.console.log(
                    paragraph_still_differs_message(
                        pass_definition.name, count, source_count
                    )
                ),
                io_result(result),
            )


def verify_paragraph_count(
    execution: PassExecution,
    state: State,
    tolerance: int,
    result: StateResult,
) -> IO[StateResult]:
    run_context = execution.run_context
    pass_definition = execution.pass_definition
    source_count = len(execution.source_paragraphs)

    def mismatch_message(count: int, action: str) -> str:
        return paragraph_mismatch_message(
            pass_definition.name, count, source_count, tolerance, action
        )

    if isinstance(result, Err):
        return io_result(result)

    match paragraph_count_verdict(
        count_paragraphs(result.value.text), source_count, tolerance
    ):
        case WithinTolerance():
            return io_result(result)

        case OutsideTolerance(count=count):
            match pass_definition.paragraph_grouping:
                case ParagraphsPerCall(1):
                    return io_and_then(
                        run_context.console.log(mismatch_message(count, "continuing")),
                        io_result(result),
                    )

                case TokenBudgetGrouping() | ParagraphsPerCall():
                    pass

            def retry_at(retry_started: float) -> IO[StateResult]:
                def after_retried_attempt(retried: StateResult) -> IO[StateResult]:
                    return after_paragraph_retry(
                        run_context, pass_definition, source_count, tolerance, retried
                    )

                unit_execution = replace(
                    execution,
                    pass_definition=replace(
                        pass_definition,
                        paragraph_grouping=ParagraphsPerCall(1),
                    ),
                )
                return io_bind(
                    run_pass_attempt(
                        unit_execution,
                        replace(state, usage=result.value.usage),
                        retry_started,
                    ),
                    after_retried_attempt,
                )

            return io_and_then(
                run_context.console.log(
                    mismatch_message(
                        count, "re-running the pass with one call per paragraph"
                    )
                ),
                io_bind(now(run_context.clock), retry_at),
            )


def run_text_pass(
    execution: PassExecution,
    state: State,
    started_at: float,
) -> IO[StateResult]:
    match execution.pass_definition.paragraph_tolerance:
        case ParagraphToleranceDisabled():
            return run_pass_attempt(execution, state, started_at)

        case ParagraphToleranceWithin(tolerance):

            def verified(result: StateResult) -> IO[StateResult]:
                return verify_paragraph_count(execution, state, tolerance, result)

            return io_bind(run_pass_attempt(execution, state, started_at), verified)


def run_pass(
    execution: PassExecution,
    state: State,
    started_at: float,
) -> IO[StateResult]:
    pass_definition = execution.pass_definition
    match pass_definition.operation:
        case AnalysisOperation():
            return run_analysis_pass(execution, state, started_at)

        case UpdateGlossaryOperation(output_path):
            return run_update_glossary_pass(
                execution,
                state,
                started_at,
                output_path,
            )

        case TranslateOperation() | ReviewOperation():
            return run_text_pass(execution, state, started_at)


def conclude_pass_result(
    run_context: Context,
    pass_definition: PassDefinition,
    result: StateResult,
) -> StateResult:
    if isinstance(result, Err):
        return result

    match result.value.verdict:
        case ValidatedOutput():
            return result

        case UnvalidatedOutput(problem):
            if run_context.best_effort:
                return result

            return fail_invalid_output(
                pass_definition.name,
                run_context.settings.unit_fix_attempts,
                problem,
            )


def run_passes(
    executions: tuple[PassExecution, ...],
    state: State,
) -> IO[StateResult]:
    def step(
        current_state: State, indexed: tuple[int, PassExecution]
    ) -> IO[StateResult]:
        number, execution = indexed

        def begin_pass_at(stage_started: float) -> IO[StateResult]:
            def concluded(result: StateResult) -> StateResult:
                return conclude_pass_result(
                    execution.run_context, execution.pass_definition, result
                )

            return io_and_then(
                execution.run_context.console.log(
                    pass_started_message(
                        number,
                        len(executions),
                        execution.pass_definition.name,
                    )
                ),
                io_map(
                    run_pass(execution, current_state, stage_started),
                    concluded,
                ),
            )

        return io_bind(now(execution.run_context.clock), begin_pass_at)

    return fold_io(enumerate(executions, 1), step, Ok(state))


def build_pass_executions(
    run_context: Context,
    pass_definitions: tuple[PassDefinition, ...],
    source_paragraphs: tuple[str, ...],
    separators: tuple[str, ...],
    chunk_plans: tuple[PassPlan, ...],
) -> tuple[PassExecution, ...]:
    earlier_pass_modes = preceding_modes(pass_definitions)
    return tuple(
        PassExecution(
            run_context=run_context,
            pass_definition=pass_definition,
            earlier_pass_modes=earlier_pass_modes[index],
            source_paragraphs=source_paragraphs,
            separators=separators,
            chunk_plan=chunk_plan,
        )
        for index, (pass_definition, chunk_plan) in enumerate(
            zip(pass_definitions, chunk_plans, strict=True)
        )
    )


def run_pipeline(
    run_context: Context,
    pass_definitions: tuple[PassDefinition, ...],
    text: str,
    started: float,
    stdout: TextIO,
) -> IO[ExitState]:
    source_paragraphs, separators = split_paragraphs(text)

    def conclude(result: StateResult) -> IO[ExitState]:
        if isinstance(result, Err):
            return io_pure(
                ExitState(ExitKind.RUNTIME_ERROR, ExitMessage(describe(result.error)))
            )

        return finish_output(run_context, result.value, started, stdout)

    def run_all_passes(chunk_plans: tuple[PassPlan, ...]) -> IO[StateResult]:
        return run_passes(
            build_pass_executions(
                run_context,
                pass_definitions,
                source_paragraphs,
                separators,
                chunk_plans,
            ),
            State(
                text=text,
                analysis="",
                usage=Usage(),
                verdict=VALIDATED_OUTPUT,
                glossary=run_context.glossary_entries,
            ),
        )

    return io_bind(
        io_result_bind(
            io_result(
                pass_chunk_plans(run_context, pass_definitions, source_paragraphs)
            ),
            run_all_passes,
        ),
        conclude,
    )


def finish_output(
    run_context: Context,
    state: State,
    started: float,
    stdout: TextIO,
) -> IO[ExitState]:
    def after_write(_: None) -> IO[ExitState]:
        def report_total(ended_at: float) -> IO[ExitState]:
            elapsed = ended_at - started

            def after_done(_: None) -> IO[ExitState]:
                return io_pure(
                    ExitState(
                        ExitKind.SUCCESS,
                        ExitMessage(
                            usage_line(
                                "TOTAL",
                                elapsed,
                                state.usage.prompt_tokens,
                                state.usage.completion_tokens,
                                state.usage.cost,
                            )
                        ),
                    )
                )

            return io_bind(
                verbose_log(run_context, done_in_message(elapsed)),
                after_done,
            )

        return io_bind(now(run_context.clock), report_total)

    return io_bind(write_stdout(stdout, state.text), after_write)
