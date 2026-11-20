# SPDX-License-Identifier: CC0-1.0

from __future__ import annotations

import json
from typing import assert_never
lazy from collections.abc import Mapping

from l2l.glossary import GlossaryEntry, MissingGlossaryText, SuppliedGlossaryText
from l2l.languages import (
    TargetLanguage,
    TargetLanguageVerdict,
    UnknownTargetLanguage,
    instruction_uses_target_language,
    scripts_description,
    source_language_text,
    target_language_scripts,
)
from l2l.messages import chunk_budget_violation_message
from l2l.pipeline import unit_plan_for_pass
from l2l.plans import (
    AlignedWorkGroups,
    RegroupedWorkGroups,
    UnitCall,
    oversized_paragraph_sizes,
    plan_pass_chunks,
    plan_unit_calls,
    preceding_modes,
    resolve_work_groups,
)
from l2l.text import (
    KnownScript,
    UnknownScript,
    dominant_script,
    estimate_tokens,
    split_paragraphs,
    unit_separators,
)
lazy from l2l.context import Context
lazy from l2l.json_values import JsonValue
lazy from l2l.prompts import (
    CUSTOM_PROMPT_SELECTION,
    CharacterLimit,
    MaximumCharacters,
    ParagraphTolerance,
    ParagraphToleranceDisabled,
    ParagraphToleranceWithin,
    UnlimitedCharacters,
)
lazy from l2l.settings import (
    Config,
    ParagraphSetting,
    ParagraphsPerCall,
    PassDefinition,
    PassMode,
    Setup,
    TokenBudgetGrouping,
)


def paragraph_tolerance_text(tolerance: ParagraphTolerance) -> str:
    match tolerance:
        case ParagraphToleranceDisabled():
            return "disabled"

        case ParagraphToleranceWithin(count):
            return str(count)


def maximum_characters_text(maximum_characters: MaximumCharacters) -> str:
    match maximum_characters:
        case UnlimitedCharacters():
            return "unlimited"

        case CharacterLimit(count):
            return str(count)


def source_report_line(text: str, source_paragraphs: tuple[str, ...]) -> str:
    return (
        f"source: {len(text)} character(s), {len(source_paragraphs)} paragraph(s), "
        f"~{estimate_tokens(text)} tokens"
    )


def target_language_report_note(
    run_context: Context, pass_definition: PassDefinition
) -> str:
    language = pass_definition.target
    return (
        f"target language {language.text} "
        f"(scripts: {scripts_description(target_language_scripts(language))})"
    )


def pass_report_header(number: int, total: int, pass_definition: PassDefinition) -> str:
    return f"pass {number}/{total} [{pass_definition.name}]"


def whole_document_pass_lines(
    header: str,
    language_note: str,
    pass_definition: PassDefinition,
) -> tuple[str, ...]:
    return (
        f"{header}: {language_note}, mode={pass_definition.mode}, "
        "1 call with the whole document",
    )


def unit_call_report_lines(calls: tuple[UnitCall, ...]) -> tuple[str, ...]:
    return tuple(
        f"  unit {call.index + 1}/{call.total}: "
        f"~{estimate_tokens(call.source_chunk)} source tokens, "
        f"cache key {call.key[:12]}..."
        for call in calls
    )


def work_group_warning_lines(warning: str) -> tuple[str, ...]:
    return (f"  warning: {warning}",) if warning else ()


def budget_violation_lines(
    pass_definition: PassDefinition,
    violations: tuple[tuple[int, int], ...],
    source_budget: int,
) -> tuple[str, ...]:
    return tuple(
        "  warning: {}".format(
            chunk_budget_violation_message(
                pass_definition.name,
                paragraph_index,
                paragraph_tokens,
                source_budget,
            )
        )
        for paragraph_index, paragraph_tokens in violations
    )


def grouping_report_details(
    pass_definition: PassDefinition,
    source_paragraphs: tuple[str, ...],
    source_budget: int,
    chunk_budget: int,
) -> tuple[str, tuple[tuple[int, int], ...]]:
    match pass_definition.paragraph_grouping:
        case TokenBudgetGrouping():
            return (
                f", source budget ~{chunk_budget} tokens",
                oversized_paragraph_sizes(source_paragraphs, source_budget),
            )

        case ParagraphsPerCall():
            return "", ()


def text_pass_report_lines(
    run_context: Context,
    pass_definition: PassDefinition,
    earlier_pass_modes: frozenset[PassMode],
    source_paragraphs: tuple[str, ...],
    separators: tuple[str, ...],
    unit_plan: tuple[tuple[str, ...], ...],
    header: str,
    language_note: str,
) -> tuple[str, ...]:
    pass_plan = plan_pass_chunks(
        run_context, pass_definition, earlier_pass_modes, source_paragraphs
    )
    work_group_resolution = resolve_work_groups(
        pass_definition.paragraph_grouping,
        source_paragraphs,
        unit_plan,
        pass_definition.name,
        pass_plan.chunk_budget,
    )
    work_groups: tuple[tuple[str, ...], ...]
    warning_lines: tuple[str, ...]
    match work_group_resolution:
        case AlignedWorkGroups(groups=groups):
            work_groups = groups
            warning_lines = ()

        case RegroupedWorkGroups(groups=groups, warning=warning):
            work_groups = groups
            warning_lines = work_group_warning_lines(warning)

        case _:
            assert_never(work_group_resolution)

    calls = plan_unit_calls(
        run_context,
        pass_definition,
        unit_plan,
        work_groups,
        unit_separators(unit_plan, separators),
        "",
        glossary=run_context.glossary_entries,
        earlier_pass_modes=earlier_pass_modes,
    )
    budget_note, violations = grouping_report_details(
        pass_definition,
        source_paragraphs,
        pass_plan.source_budget,
        pass_plan.chunk_budget,
    )
    return (
        f"{header}: {language_note}, mode={pass_definition.mode}, "
        f"{len(work_groups)} unit(s){budget_note}",
        *unit_call_report_lines(calls),
        *warning_lines,
        *budget_violation_lines(pass_definition, violations, pass_plan.source_budget),
    )


def report_pass(
    run_context: Context,
    pass_definitions: tuple[PassDefinition, ...],
    source_paragraphs: tuple[str, ...],
    separators: tuple[str, ...],
    earlier_pass_modes: frozenset[PassMode],
    indexed: tuple[int, PassDefinition],
) -> tuple[str, ...]:
    number, pass_definition = indexed
    language_note = target_language_report_note(run_context, pass_definition)
    header = pass_report_header(number, len(pass_definitions), pass_definition)
    match pass_definition.mode:
        case "analysis" | "update_glossary":
            return whole_document_pass_lines(header, language_note, pass_definition)

        case _:
            pass_plan = plan_pass_chunks(
                run_context, pass_definition, earlier_pass_modes, source_paragraphs
            )
            unit_plan = unit_plan_for_pass(
                pass_definition, pass_plan, source_paragraphs
            )
            return text_pass_report_lines(
                run_context,
                pass_definition,
                earlier_pass_modes,
                source_paragraphs,
                separators,
                unit_plan,
                header,
                language_note,
            )


def plan_report(
    run_context: Context,
    pass_definitions: tuple[PassDefinition, ...],
    text: str,
) -> str:
    source_paragraphs, separators = split_paragraphs(text)
    earlier_pass_modes = preceding_modes(pass_definitions)
    return "\n".join(
        (
            source_report_line(text, source_paragraphs),
            *(
                line
                for earlier_modes, indexed in zip(
                    earlier_pass_modes, enumerate(pass_definitions, 1), strict=True
                )
                for line in report_pass(
                    run_context,
                    pass_definitions,
                    source_paragraphs,
                    separators,
                    earlier_modes,
                    indexed,
                )
            ),
        )
    )


def mask_api_key(api_key: str) -> str:
    if len(api_key) <= 8:
        return "***"

    return api_key[:4] + "..." + api_key[-2:]


def parameters_text(parameters: Mapping[str, JsonValue]) -> str:
    return json.dumps(dict(parameters), sort_keys=True, ensure_ascii=False, default=str)


def effective_pass_target(pass_definition: PassDefinition) -> TargetLanguageVerdict:
    return pass_definition.target


def glossary_script_warnings(
    entry: GlossaryEntry, target_scripts: tuple[str, ...]
) -> tuple[str, ...]:
    match entry.translated:
        case MissingGlossaryText():
            return ()

        case SuppliedGlossaryText(text=rendering):
            if not rendering.strip() or not target_scripts:
                return ()

            match dominant_script(rendering):
                case UnknownScript():
                    return ()

                case KnownScript(code=code) if code in target_scripts:
                    return ()

                case KnownScript():
                    return (
                        f"glossary entry {entry.original!r} renders as {rendering!r}, "
                        "which is not in the target script(s) "
                        f"{scripts_description(target_scripts)}; "
                        "the glossary may come from another target language",
                    )


def setup_warnings(setup: Setup) -> tuple[str, ...]:
    target_scripts = target_language_scripts(setup.target)
    unknown_language_warnings: tuple[str, ...]
    match setup.target:
        case UnknownTargetLanguage(text=text):
            unknown_language_warnings = (
                f"target language {text} is not recognized; "
                "script checks fall back to the ASCII-letter heuristic",
            )

        case TargetLanguage():
            unknown_language_warnings = ()
    instruction_warnings = tuple(
        f"pass {number} [{pass_definition.name}]: instruction does not mention "
        f"the target language {target.text}; add {{target_language}} to the instruction"
        for number, pass_definition in enumerate(setup.passes, 1)
        for target in (effective_pass_target(pass_definition),)
        if pass_definition.mode != "update_glossary"
        and pass_definition.instruction.strip()
        and not instruction_uses_target_language(pass_definition.instruction, target)
    )
    glossary_warnings = tuple(
        warning
        for entry in setup.glossary_entries
        for warning in glossary_script_warnings(entry, target_scripts)
    )
    return setup.config_warnings + (
        unknown_language_warnings + instruction_warnings + glossary_warnings
    )


def api_setup_lines(config: Config) -> tuple[str, ...]:
    return (
        f"api.base_url: {config.base_url}",
        f"api.model: {config.model}",
        f"api.timeout: {config.timeout:g}",
        f"api.max_tokens: {config.maximum_tokens}",
        f"api.api_key: {mask_api_key(config.api_key)}",
        *(
            (f"api.params: {parameters_text(config.parameters)}",)
            if config.parameters
            else ()
        ),
    )


def prompt_label(pass_definition: PassDefinition) -> str:
    match pass_definition.prompt_role:
        case "custom":
            return "custom instruction"

        case prompt_role:
            return f"built-in role={prompt_role}"


def prompt_metadata_lines(pass_definition: PassDefinition) -> tuple[str, ...]:
    if pass_definition.prompt_role == CUSTOM_PROMPT_SELECTION:
        return ()

    included = ", ".join(
        "{}={}".format(
            name, pass_definition.prompt_section_origins.get(name, "built-in")
        )
        for name in pass_definition.prompt_sections
    )
    omitted = (
        ", ".join(pass_definition.prompt_omitted_sections)
        if pass_definition.prompt_omitted_sections
        else "none"
    )
    return (
        f"  prompt sections: {included}",
        f"  prompt omitted sections: {omitted}",
        "  instruction text:",
        *(f"    {line}" for line in pass_definition.instruction.splitlines()),
    )


def pass_setup_lines(
    setup: Setup, number: int, pass_definition: PassDefinition
) -> tuple[str, ...]:
    target = effective_pass_target(pass_definition)
    uses_placeholder = "{target_language}" in pass_definition.instruction
    summary = (
        f"pass {number}/{len(setup.passes)} [{pass_definition.name}]: "
        f"mode={pass_definition.mode} ascii={pass_definition.ascii} "
        f"retranslate_untranslated={pass_definition.retranslate_untranslated} "
        f"model={pass_definition.model} "
        f"instruction={len(pass_definition.instruction)} chars "
        f"target_language={target.text} "
        f"scripts={scripts_description(target_language_scripts(target))} "
        f"uses_target_language_placeholder={uses_placeholder} "
        f"style=formality:{pass_definition.style.formality} "
        f"honorifics:{pass_definition.style.honorifics} "
        f"register_fidelity:{pass_definition.style.register_fidelity} "
        f"prompt={prompt_label(pass_definition)}"
    )
    parameters = (
        (f"  params: {parameters_text(pass_definition.parameters)}",)
        if pass_definition.parameters
        else ()
    )
    output_values = (
        ("paragraphs", pass_definition.output.paragraphs),
        (
            "maximum_characters",
            maximum_characters_text(pass_definition.output.maximum_characters),
        ),
        (
            "paragraph_tolerance",
            paragraph_tolerance_text(pass_definition.paragraph_tolerance),
        ),
    )
    output_line = "  output: {}".format(
        " ".join(f"{label}={value}" for label, value in output_values)
    )
    return (summary, *parameters, output_line, *prompt_metadata_lines(pass_definition))


def glossary_setup_lines(setup: Setup) -> tuple[str, ...]:
    if not setup.glossary_paths:
        return ()

    return (
        f"glossary: {len(setup.glossary_paths)} file(s), "
        f"{len(setup.glossary_entries)} entries",
        *((f"  - {path}") for path in setup.glossary_paths),
    )


def setup_report(setup: Setup, effective_ensure_paragraphs: ParagraphSetting) -> str:
    global_scripts = target_language_scripts(setup.target)
    return "\n".join(
        (
            *api_setup_lines(setup.config),
            f"target_language: {setup.target.text} "
            f"(scripts: {scripts_description(global_scripts)})",
            f"source_language: {source_language_text(setup.source)}",
            *tuple(
                line
                for number, pass_definition in enumerate(setup.passes, 1)
                for line in pass_setup_lines(setup, number, pass_definition)
            ),
            *glossary_setup_lines(setup),
            f"options.ensure_paragraphs: {effective_ensure_paragraphs}",
        )
    )
