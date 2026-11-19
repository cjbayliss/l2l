# SPDX-License-Identifier: CC0-1.0

from __future__ import annotations

from functools import partial
lazy from collections.abc import Mapping

from l2l.config.api import merged_api_settings
from l2l.config.documents import read_setup_document, resolve_config_path
from l2l.config.glossaries import resolve_glossaries, setup_with_glossary
from l2l.config.models import (
    ConfigDocument,
    DocumentResult,
    Glossaries,
    ResolvedPasses,
    SetupResult,
)
from l2l.config.resolution import (
    FinalizedPasses,
    finalize_passes,
    resolve_passes,
)
from l2l.monads import (
    IO,
    Ok,
    Result,
    io_bind,
    io_map,
    io_pair,
    io_result,
    result_bind,
)
from l2l.settings import Config, ParagraphSetting, Setup, effective_paragraphs
lazy from l2l.cli import Arguments
lazy from l2l.errors import TranslationError
lazy from l2l.languages import SourceLanguage, TargetLanguageVerdict


def setup_from_finalized_passes(
    config: Config,
    ensure_paragraphs: ParagraphSetting,
    target: TargetLanguageVerdict,
    source: SourceLanguage,
    document: ConfigDocument,
    finalized: FinalizedPasses,
) -> Result[Setup, TranslationError]:
    return Ok(
        Setup(
            config=config,
            passes=finalized.passes,
            ensure_paragraphs=ensure_paragraphs,
            target=target,
            source=source,
            filter=document.filter,
            config_warnings=finalized.warnings,
        )
    )


def build_setup(
    config: Config,
    pair: Result[ResolvedPasses, TranslationError],
    document: ConfigDocument,
    command_line_glossary_paths: tuple[str, ...] = (),
) -> Result[Setup, TranslationError]:
    def with_options(resolved: ResolvedPasses) -> Result[Setup, TranslationError]:
        option_defaults = resolved.option_defaults
        return result_bind(
            finalize_passes(
                resolved.pass_drafts,
                config,
                document.source_language,
                resolved.global_prompts,
                resolved.global_style,
                resolved.global_output,
                option_defaults.ensure_paragraphs,
                command_line_glossary_paths,
            ),
            partial(
                setup_from_finalized_passes,
                config,
                effective_paragraphs(option_defaults.ensure_paragraphs),
                document.target_language,
                document.source_language,
                document,
            ),
        )

    return result_bind(pair, with_options)


def assemble_setup(
    arguments: Arguments,
    environment: Mapping[str, str],
    path: str,
    document_result: DocumentResult,
    resolve_pipeline_passes: bool,
) -> IO[SetupResult]:
    def setup_with(
        pair: tuple[
            Result[ResolvedPasses, TranslationError],
            Result[Glossaries, TranslationError],
        ],
    ) -> SetupResult:
        resolved, glossaries = pair

        def with_config(config: Config) -> SetupResult:
            return result_bind(document_result, partial(with_document, config))

        def with_document(config: Config, document: ConfigDocument) -> SetupResult:
            return result_bind(
                build_setup(config, resolved, document, arguments.glossary),
                with_built_setup,
            )

        def with_built_setup(setup: Setup) -> SetupResult:
            return result_bind(glossaries, partial(with_resolved_glossaries, setup))

        def with_resolved_glossaries(
            setup: Setup, resolved_glossaries: Glossaries
        ) -> SetupResult:
            return Ok(setup_with_glossary(setup, resolved_glossaries))

        return result_bind(
            merged_api_settings(environment, path, document_result),
            with_config,
        )

    return io_map(
        io_pair(
            resolve_passes(path, document_result)
            if resolve_pipeline_passes
            else io_result(Ok(ResolvedPasses.empty())),
            resolve_glossaries(
                document_result,
                arguments.glossary,
                arguments.default_glossary,
            ),
        ),
        setup_with,
    )


def load_setup(
    arguments: Arguments,
    environment: Mapping[str, str],
    resolve_pipeline_passes: bool = True,
) -> IO[SetupResult]:
    def with_path(path: str) -> IO[SetupResult]:
        def with_document_result(
            document_result: DocumentResult,
        ) -> IO[SetupResult]:
            return assemble_setup(
                arguments,
                environment,
                path,
                document_result,
                resolve_pipeline_passes,
            )

        return io_bind(
            read_setup_document(path, arguments.config), with_document_result
        )

    return io_bind(resolve_config_path(arguments.config, environment), with_path)
