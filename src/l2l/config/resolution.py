# SPDX-License-Identifier: CC0-1.0

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from types import MappingProxyType
from typing import final
lazy from collections.abc import Callable, Mapping

from l2l.config.models import (
    ConfigDocument,
    DocumentResult,
    ResolvedPasses,
)
from l2l.config.parsing import (
    document_output_policy,
    document_passes,
    document_prompt_overrides,
    document_style_policy,
    parse_options_table,
    renders_built_in_prompt,
)
from l2l.errors import TranslationError, fail_config
from l2l.languages import (
    SourceLanguage,
    TargetLanguage,
    TargetLanguageVerdict,
    scripts_description,
    source_language_text,
    target_language_scripts,
)
from l2l.monads import (
    IO,
    Ok,
    Result,
    io_map,
    io_pair,
    result_bind,
    result_bind_io,
    result_map,
    result_sequence,
)
from l2l.prompts import (
    CUSTOM_PROMPT_SELECTION,
    GLOSSARY_EXTRACTION_INSTRUCTION_TEXT,
    JAPANESE_KOREAN_SOURCE_BASES,
    OutputPolicy,
    ParagraphTolerance,
    ParagraphToleranceDisabled,
    ParagraphToleranceWithin,
    PassPromptRequest,
    PromptRole,
    PromptSectionName,
    PromptSectionOrigin,
    PromptSectionOverride,
    PromptSelection,
    StylePolicy,
    paragraphs_for_tolerance,
    render_pass_prompt,
    role_sections,
)
from l2l.settings import (
    APPROXIMATE_PARAGRAPH_TOLERANCE,
    AnalysisOperation,
    BuiltInInstruction,
    Config,
    CustomInstruction,
    ExplicitModel,
    ExplicitParagraphCount,
    ExplicitParagraphs,
    InheritedModel,
    OptionDefaults,
    ParagraphOption,
    ParagraphSetting,
    PassDefinition,
    PassDraft,
    PassMode,
    PassOperation,
    ReviewOperation,
    TranslateOperation,
    UpdateGlossaryOperation,
)


def resolved_passes_from_results(
    drafts_result: Result[tuple[PassDraft, ...], TranslationError],
    prompts_result: Result[
        Mapping[PromptSectionName, PromptSectionOverride], TranslationError
    ],
    options: OptionDefaults,
    global_style: StylePolicy,
    global_output: OutputPolicy,
) -> Result[ResolvedPasses, TranslationError]:
    def with_prompts(
        drafts: tuple[PassDraft, ...],
    ) -> Result[ResolvedPasses, TranslationError]:
        def build(
            prompts: Mapping[PromptSectionName, PromptSectionOverride],
        ) -> ResolvedPasses:
            return ResolvedPasses(
                option_defaults=options,
                global_prompts=prompts,
                global_style=global_style,
                global_output=global_output,
                pass_drafts=drafts,
            )

        return result_map(prompts_result, build)

    return result_bind(drafts_result, with_prompts)


def resolve_passes(
    path: str,
    document_result: DocumentResult,
) -> IO[Result[ResolvedPasses, TranslationError]]:
    def resolve(
        document: ConfigDocument,
    ) -> IO[Result[ResolvedPasses, TranslationError]]:
        options_result = parse_options_table(path, document.options_table)
        style_result = document_style_policy(path, document.style_table)
        output_result = document_output_policy(path, document.output_table)

        def loaded_passes(
            options: OptionDefaults, style: StylePolicy, output: OutputPolicy
        ) -> IO[Result[ResolvedPasses, TranslationError]]:
            def combine(
                loaded: tuple[
                    Result[tuple[PassDraft, ...], TranslationError],
                    Result[
                        Mapping[PromptSectionName, PromptSectionOverride],
                        TranslationError,
                    ],
                ],
            ) -> Result[ResolvedPasses, TranslationError]:
                drafts_result, prompts_result = loaded
                return resolved_passes_from_results(
                    drafts_result,
                    prompts_result,
                    options,
                    style,
                    output,
                )

            return io_map(
                io_pair(
                    document_passes(
                        path,
                        document.pass_tables,
                        options,
                        document.target_language,
                        style,
                        output,
                    ),
                    document_prompt_overrides(path, document.prompts_table),
                ),
                combine,
            )

        def with_output(
            options: OptionDefaults, style: StylePolicy
        ) -> Callable[[OutputPolicy], IO[Result[ResolvedPasses, TranslationError]]]:
            return partial(loaded_passes, options, style)

        def with_style(
            options: OptionDefaults,
        ) -> Callable[[StylePolicy], IO[Result[ResolvedPasses, TranslationError]]]:
            def bind_style(
                style: StylePolicy,
            ) -> IO[Result[ResolvedPasses, TranslationError]]:
                return result_bind_io(output_result, with_output(options, style))

            return bind_style

        def with_options(
            options: OptionDefaults,
        ) -> IO[Result[ResolvedPasses, TranslationError]]:
            return result_bind_io(style_result, with_style(options))

        return result_bind_io(options_result, with_options)

    return result_bind_io(document_result, resolve)


def selected_pass_role(pass_draft: PassDraft) -> PromptSelection:
    match pass_draft.mode:
        case "translate":
            return "translator"

        case "review":
            return "reviewer"

        case "analysis":
            return "analyser"

        case "update_glossary":
            return CUSTOM_PROMPT_SELECTION


def selected_pass_roles(
    pass_drafts: tuple[PassDraft, ...],
) -> tuple[PromptSelection, ...]:
    return tuple(selected_pass_role(pass_draft) for pass_draft in pass_drafts)


def finalized_pass_operation(
    mode: PassMode,
    command_line_glossary_paths: tuple[str, ...],
) -> Result[PassOperation, TranslationError]:
    match mode:
        case "analysis":
            return Ok(AnalysisOperation())

        case "translate":
            return Ok(TranslateOperation())

        case "review":
            return Ok(ReviewOperation())

        case "update_glossary":
            match command_line_glossary_paths:
                case (output_path, *_):
                    return Ok(UpdateGlossaryOperation(output_path))

                case _:
                    return fail_config(
                        "an update_glossary pass requires at least one --glossary "
                        "file on the command line"
                    )


def finalized_pass_definition(
    pass_draft: PassDraft,
    instruction: str,
    model: str,
    target: TargetLanguageVerdict,
    prompt_role: PromptSelection,
    prompt_sections: tuple[PromptSectionName, ...],
    prompt_omitted_sections: tuple[PromptSectionName, ...],
    prompt_section_origins: Mapping[PromptSectionName, PromptSectionOrigin],
    style_policy: StylePolicy,
    output_policy: OutputPolicy,
    paragraph_tolerance: ParagraphTolerance,
    command_line_glossary_paths: tuple[str, ...],
) -> Result[PassDefinition, TranslationError]:
    def build(operation: PassOperation) -> PassDefinition:
        return PassDefinition(
            name=pass_draft.name,
            instruction=instruction,
            operation=operation,
            parameters=pass_draft.parameters,
            model=model,
            ascii=pass_draft.ascii,
            target=target,
            retranslate_untranslated=pass_draft.retranslate_untranslated,
            substitute_glossary_terms=pass_draft.substitute_glossary_terms,
            include_types=pass_draft.include_types,
            style=style_policy,
            output=output_policy,
            paragraph_tolerance=paragraph_tolerance,
            paragraph_grouping=pass_draft.paragraph_grouping,
            concurrent_calls=pass_draft.concurrent_calls,
            prompt_role=prompt_role,
            prompt_sections=prompt_sections,
            prompt_omitted_sections=prompt_omitted_sections,
            prompt_section_origins=prompt_section_origins,
        )

    return result_map(
        finalized_pass_operation(pass_draft.mode, command_line_glossary_paths),
        build,
    )


@final
@dataclass(frozen=True, slots=True)
class FinalizedPasses:
    passes: tuple[PassDefinition, ...]
    warnings: tuple[str, ...]


def explicit_paragraph_tolerance(
    setting: ParagraphSetting,
) -> ParagraphTolerance:
    match setting:
        case False:
            return ParagraphToleranceDisabled()

        case True:
            return ParagraphToleranceWithin(0)

        case ExplicitParagraphCount(count):
            return ParagraphToleranceWithin(count)


def output_paragraph_tolerance(output_policy: OutputPolicy) -> ParagraphTolerance:
    match output_policy.paragraphs:
        case "approximate":
            return APPROXIMATE_PARAGRAPH_TOLERANCE

        case "exact":
            return ParagraphToleranceDisabled()


def resolved_paragraph_tolerance(
    pass_option: ParagraphOption,
    global_option: ParagraphOption,
    output_policy: OutputPolicy,
) -> ParagraphTolerance:
    match (pass_option, global_option):
        case (ExplicitParagraphs(setting), _):
            return explicit_paragraph_tolerance(setting)

        case (_, ExplicitParagraphs(setting)):
            return explicit_paragraph_tolerance(setting)

        case _:
            return output_paragraph_tolerance(output_policy)


def ascii_target_language_error(
    position: int, pass_draft: PassDraft
) -> Result[TargetLanguageVerdict, TranslationError]:
    target = pass_draft.target
    if not pass_draft.ascii:
        return Ok(target)

    scripts = target_language_scripts(target)
    if not scripts or "Latn" in scripts:
        return Ok(target)

    return fail_config(
        f"pass {position} [{pass_draft.name}]: ascii = true but target "
        f"language {target.text} uses the "
        f"{scripts_description(scripts)} script; "
        "set ascii = false or choose a Latin-script target"
    )


def finalize_pass_draft(
    pass_draft: PassDraft,
    config: Config,
    global_source: SourceLanguage,
    global_prompts: Mapping[PromptSectionName, PromptSectionOverride],
    global_style: StylePolicy,
    global_output: OutputPolicy,
    global_ensure_paragraphs: ParagraphOption,
    command_line_glossary_paths: tuple[str, ...] = (),
    position: int = 1,
) -> Result[tuple[PassDefinition, tuple[str, ...]], TranslationError]:
    def custom_pass_definition(
        target: TargetLanguageVerdict,
    ) -> Result[tuple[PassDefinition, tuple[str, ...]], TranslationError]:
        # pass_prompt_overrides, pass_style_patch, and pass_output_patch
        # reject per-pass prompts, style, and output on legacy and
        # update_glossary passes, so no draft reaching this branch can
        # carry them
        instruction: str
        base_warnings: tuple[str, ...]
        match pass_draft.instruction:
            case CustomInstruction(text):
                instruction = text
                base_warnings = (
                    (
                        "global prompt section override(s) {} do not apply to the "
                        "legacy pass [{}]".format(
                            ", ".join(sorted(global_prompts)), pass_draft.name
                        ),
                    )
                    if global_prompts
                    else ()
                )

            case BuiltInInstruction():
                instruction = GLOSSARY_EXTRACTION_INSTRUCTION_TEXT
                base_warnings = ()
        style_warning = (
            (f"global style settings do not apply to the pass [{pass_draft.name}]",)
            if global_style != StylePolicy()
            else ()
        )
        output_warning = (
            (f"global output settings do not apply to the pass [{pass_draft.name}]",)
            if global_output != OutputPolicy()
            else ()
        )
        warnings = (*base_warnings, *style_warning, *output_warning)
        return result_map(
            finalized_pass_definition(
                pass_draft,
                instruction,
                effective_model(config, pass_draft),
                target,
                CUSTOM_PROMPT_SELECTION,
                (),
                (),
                MappingProxyType({}),
                StylePolicy(),
                OutputPolicy(),
                resolved_paragraph_tolerance(
                    pass_draft.ensure_paragraphs,
                    global_ensure_paragraphs,
                    OutputPolicy(),
                ),
                command_line_glossary_paths,
            ),
            lambda pass_definition: (pass_definition, warnings),
        )

    def rendered_pass_definition(
        target: TargetLanguageVerdict,
        prompt_role: PromptRole,
    ) -> Result[tuple[PassDefinition, tuple[str, ...]], TranslationError]:
        merged_prompts: Mapping[PromptSectionName, PromptSectionOverride] = {
            **global_prompts,
            **pass_draft.prompts,
        }
        override_texts: dict[PromptSectionName, str] = {
            name: override.text for name, override in merged_prompts.items()
        }
        override_origins: dict[PromptSectionName, PromptSectionOrigin] = {
            name: override.origin for name, override in merged_prompts.items()
        }
        overrides = MappingProxyType(override_texts)
        origins = MappingProxyType(override_origins)
        style_policy = pass_draft.style
        output_policy = pass_draft.output
        paragraph_tolerance: ParagraphTolerance
        if pass_draft.mode == "analysis":
            paragraph_tolerance = ParagraphToleranceDisabled()
            effective_output_policy = OutputPolicy()
        else:
            paragraph_tolerance = resolved_paragraph_tolerance(
                pass_draft.ensure_paragraphs,
                global_ensure_paragraphs,
                output_policy,
            )
            effective_output_policy = OutputPolicy(
                paragraphs=paragraphs_for_tolerance(paragraph_tolerance),
                maximum_characters=output_policy.maximum_characters,
            )
        rendered = render_pass_prompt(
            PassPromptRequest(
                role=prompt_role,
                source_language=global_source,
                target_language=target,
                output_policy=effective_output_policy,
                style_policy=style_policy,
                overrides=overrides,
                override_origins=origins,
            )
        )
        honorifics_warnings: tuple[str, ...] = (
            (
                f"pass [{pass_draft.name}]: honorifics = {style_policy.honorifics} "
                f"applies only to Japanese or Korean sources; the resolved source "
                f"language is {source_language_text(global_source)}",
            )
            if style_policy.honorifics != "keep"
            and not uses_japanese_or_korean_honorifics(global_source)
            else ()
        )
        no_op_warnings = tuple(
            f"pass [{pass_draft.name}]: the empty prompt override for section {name} "
            f"removes nothing: the built-in {name} section has no static text"
            for name, override in merged_prompts.items()
            if override.text == "" and not role_sections(rendered.role)[name].strip()
        )
        return result_map(
            finalized_pass_definition(
                pass_draft,
                rendered.instruction,
                effective_model(config, pass_draft),
                target,
                rendered.role,
                rendered.included_sections,
                rendered.omitted_sections,
                rendered.section_origins,
                style_policy,
                effective_output_policy,
                paragraph_tolerance,
                command_line_glossary_paths,
            ),
            lambda pass_definition: (
                pass_definition,
                no_op_warnings + honorifics_warnings,
            ),
        )

    def with_target(
        target: TargetLanguageVerdict,
    ) -> Result[tuple[PassDefinition, tuple[str, ...]], TranslationError]:
        if renders_custom_instruction(pass_draft):
            return custom_pass_definition(target)

        match selected_pass_role(pass_draft):
            case "translator" | "reviewer" | "analyser" as prompt_role:
                return rendered_pass_definition(target, prompt_role)

            # update_glossary is the only custom-selected mode and always
            # renders a custom instruction, so this arm cannot be reached
            case "custom":
                return fail_config(
                    f"pass {position} [{pass_draft.name}]: update_glossary "
                    "passes cannot render the built-in prompt"
                )

    return result_bind(ascii_target_language_error(position, pass_draft), with_target)


def renders_custom_instruction(pass_draft: PassDraft) -> bool:
    return not renders_built_in_prompt(pass_draft.instruction, pass_draft.mode)


def effective_model(config: Config, pass_draft: PassDraft) -> str:
    match pass_draft.model:
        case ExplicitModel(model):
            return model

        case InheritedModel():
            return config.model


def uses_japanese_or_korean_honorifics(source_language: SourceLanguage) -> bool:
    match source_language:
        case TargetLanguage(base=base):
            return base in JAPANESE_KOREAN_SOURCE_BASES

        case _:
            return False


def finalized_passes_from_finalization_pairs(
    finalization_pairs: tuple[
        tuple[PassDefinition, tuple[str, ...]],
        ...,
    ],
) -> FinalizedPasses:
    return FinalizedPasses(
        passes=tuple(pass_definition for pass_definition, _ in finalization_pairs),
        warnings=tuple(
            warning for _, warnings in finalization_pairs for warning in warnings
        ),
    )


def finalize_passes(
    pass_drafts: tuple[PassDraft, ...],
    config: Config,
    global_source: SourceLanguage,
    global_prompts: Mapping[PromptSectionName, PromptSectionOverride],
    global_style: StylePolicy,
    global_output: OutputPolicy,
    global_ensure_paragraphs: ParagraphOption,
    command_line_glossary_paths: tuple[str, ...] = (),
) -> Result[FinalizedPasses, TranslationError]:
    per_pass = result_sequence(
        tuple(
            finalize_pass_draft(
                pass_draft,
                config,
                global_source,
                global_prompts,
                global_style,
                global_output,
                global_ensure_paragraphs,
                command_line_glossary_paths,
                position=position,
            )
            for position, pass_draft in enumerate(pass_drafts, 1)
        )
    )
    return result_map(per_pass, finalized_passes_from_finalization_pairs)
