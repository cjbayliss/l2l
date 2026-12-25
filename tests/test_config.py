# SPDX-License-Identifier: CC0-1.0

from dataclasses import replace
from types import MappingProxyType
from typing import Final
lazy from collections.abc import Mapping
lazy from pathlib import Path

from l2l.cli import Arguments, TranslateCommand
from l2l.config import load_setup
from l2l.config.api import (
    apply_api_document,
    apply_api_environment,
    build_config,
    maximum_tokens_api_setting,
    merged_api_settings,
    missing_api_settings,
    string_api_setting,
    timeout_api_setting,
)
from l2l.config.documents import (
    DefaultConfigPath,
    ExplicitConfigPath,
    parse_document,
    parse_document_source_language,
    parse_document_target_language,
    parse_glossary_paths,
    read_document,
    resolve_config_path,
)
from l2l.config.models import (
    ConfigDocument,
    DocumentResult,
    ResolvedPasses,
)
from l2l.config.parsing import (
    document_passes,
    document_prompt_overrides,
    document_style_policy,
    load_instruction_text,
    parse_options_table,
    parse_output_table,
    parse_pass_table,
    parse_style_table,
    pass_draft_from,
    pass_output_patch,
    pass_style_patch,
)
from l2l.config.resolution import (
    explicit_paragraph_tolerance,
    finalize_pass_draft,
    resolve_passes,
    resolved_paragraph_tolerance,
)
from l2l.config.setup import build_setup
from l2l.errors import ConfigError, FileError, TranslationError, describe
from l2l.filtering import FilterSettings
from l2l.glossary import (
    AllGlossaryTypes,
    GlossaryEntry,
    MissingGlossaryText,
    SelectedGlossaryTypes,
    SuppliedGlossaryText,
    parse_glossary_entry_type,
)
from l2l.languages import (
    AUTO_SOURCE,
    MIXED_SOURCE,
    TargetLanguageVerdict,
    parse_source_language,
    parse_target_language,
    source_language_text,
)
from l2l.monads import IO, Err, Ok, Result
from l2l.prompts import (
    ACCURACY_SECTION_TEXT,
    APPROXIMATE_PARAGRAPH_RULE_TEXT,
    CONTEXT_HANDLING_SECTION_TEXT,
    EXACT_PARAGRAPH_RULE_TEXT,
    REGISTER_FIDELITY_GUIDANCE_TEXTS,
    CharacterLimit,
    OutputPolicy,
    ParagraphToleranceDisabled,
    ParagraphToleranceWithin,
    PromptSectionName,
    PromptSectionOverride,
    StylePolicy,
)
from l2l.report import mask_api_key, setup_report, setup_warnings
from l2l.settings import (
    DEFAULT_API_SETTINGS,
    DEFAULT_CONCURRENT_CALLS,
    AnalysisOperation,
    ApiSettings,
    BuiltInInstruction,
    Config,
    CustomInstruction,
    ExplicitModel,
    ExplicitParagraphCount,
    ExplicitParagraphs,
    InheritedModel,
    InheritedParagraphs,
    MissingApiSetting,
    OptionDefaults,
    ParagraphsPerCall,
    PassDefinition,
    PassDraft,
    PassMode,
    Setup,
    SuppliedApiSetting,
    TokenBudgetGrouping,
    TranslateOperation,
    UpdateGlossaryOperation,
    output_policy_salt_component,
    pass_salt,
    resolve_call_settings,
    retranslation_salt,
)
from l2l.text import CACHE_SALT_VERSION, cache_key
lazy from l2l.json_values import JsonObject


def ok_document(document: JsonObject) -> DocumentResult:
    return parse_document("f", document)


DEFAULT_TABLE_OPTIONS: Final = OptionDefaults()

INHERITED: Final = InheritedParagraphs()

DEFAULT_TABLE_STYLE: Final = StylePolicy()

DEFAULT_TABLE_OUTPUT: Final = OutputPolicy()

DEFAULT_TABLE_TARGET: Final = parse_target_language("English")


def parsed_pass_table(
    table: object,
    name: str = "p",
    options: OptionDefaults = DEFAULT_TABLE_OPTIONS,
    global_target: TargetLanguageVerdict = DEFAULT_TABLE_TARGET,
    global_style: StylePolicy = DEFAULT_TABLE_STYLE,
    global_output: OutputPolicy = DEFAULT_TABLE_OUTPUT,
) -> IO[Result[PassDraft, TranslationError]]:
    return parse_pass_table(
        "f",
        name,
        table,
        ".",
        options,
        global_target,
        global_style,
        global_output,
    )


def test_api_setting_parsers() -> None:
    base = ApiSettings()
    invalid_model = string_api_setting(
        "f", base, {"base_url": " http://x ", "model": 3}
    )
    assert isinstance(invalid_model, Err)
    assert "[api] model" in describe(invalid_model.error)

    parsed = string_api_setting("f", base, {"base_url": " http://x ", "api_key": "k"})
    assert isinstance(parsed, Ok)
    assert parsed.value.base_url == SuppliedApiSetting("http://x")
    assert parsed.value.api_key == SuppliedApiSetting("k")

    for invalid_timeout in (0, True, "5", -3):
        assert isinstance(
            timeout_api_setting("f", base, {"timeout": invalid_timeout}), Err
        )
    parsed_timeout = timeout_api_setting("f", base, {"timeout": 5})
    assert isinstance(parsed_timeout, Ok)
    assert parsed_timeout.value.timeout == 5.0

    for invalid_maximum in (-1, 1.5, 2.5):
        assert isinstance(
            maximum_tokens_api_setting("f", base, {"max_tokens": invalid_maximum}),
            Err,
        )
    parsed_maximum = maximum_tokens_api_setting("f", base, {"max_tokens": 7})
    assert isinstance(parsed_maximum, Ok)
    assert parsed_maximum.value.maximum_tokens == 7


def test_api_document_layer_without_keys_is_the_defaults() -> None:
    result = apply_api_document("f", DEFAULT_API_SETTINGS, {})
    assert result == Ok(DEFAULT_API_SETTINGS)


def test_api_document_layer_rejects_invalid_tables() -> None:
    outcomes: tuple[tuple[dict[str, object], str], ...] = (
        ({"nope": 1}, "unknown key(s): nope"),
        ({"params": ["x"]}, "[api] params must be a table"),
    )
    for table, fragment in outcomes:
        result = apply_api_document("f", DEFAULT_API_SETTINGS, table)
        assert isinstance(result, Err)
        assert fragment in describe(result.error)


def test_parse_document_rejects_non_table_sections() -> None:
    for key, fragment in (
        ("api", "[api] must be a table"),
        ("options", "[options] must be a table"),
        ("filter", "[filter] must be a table"),
        ("prompts", "[prompts] must be a table"),
        ("style", "[style] must be a table"),
        ("output", "[output] must be a table"),
        ("pass", "[pass] must be a table"),
    ):
        result = parse_document("f", {"target_language": "English", key: 3})
        assert isinstance(result, Err), key
        assert fragment in describe(result.error)


def test_api_layers_apply_in_order_without_dropping_values() -> None:
    documented = apply_api_document(
        "f",
        DEFAULT_API_SETTINGS,
        {"model": "doc-model", "params": {"x": 1, "y": 1}},
    )
    assert isinstance(documented, Ok)
    layered = apply_api_environment(
        documented.value,
        {
            "TRANSLATE_BASE_URL": "http://env",
            "TRANSLATE_TIMEOUT": "5",
            "TRANSLATE_MAX_TOKENS": "9",
        },
    )
    assert isinstance(layered, Ok)
    assert layered.value.model == SuppliedApiSetting("doc-model")
    assert layered.value.base_url == SuppliedApiSetting("http://env")
    assert layered.value.timeout == 5.0
    assert layered.value.maximum_tokens == 9
    assert layered.value.parameters == {"x": 1, "y": 1}


def test_api_settings_from_environment() -> None:
    invalid_environment = (
        ({"TRANSLATE_MODEL": " m ", "TRANSLATE_TIMEOUT": "bogus"}, "TRANSLATE_TIMEOUT"),
        ({"TRANSLATE_MAX_TOKENS": "bogus"}, "TRANSLATE_MAX_TOKENS"),
        ({"TRANSLATE_TIMEOUT": "-1"}, "TRANSLATE_TIMEOUT must be positive"),
    )
    for environment, fragment in invalid_environment:
        result = apply_api_environment(DEFAULT_API_SETTINGS, environment)
        assert isinstance(result, Err)
        assert fragment in describe(result.error)

    parsed_environment = apply_api_environment(
        DEFAULT_API_SETTINGS,
        {"TRANSLATE_BASE_URL": "http://e", "TRANSLATE_MAX_TOKENS": "9"},
    )
    assert isinstance(parsed_environment, Ok)
    assert parsed_environment.value.base_url == SuppliedApiSetting("http://e")
    assert parsed_environment.value.maximum_tokens == 9


def test_merged_api_settings_precedence() -> None:
    environment = {
        "TRANSLATE_BASE_URL": "http://env",
        "TRANSLATE_TIMEOUT": "5",
        "TRANSLATE_API_KEY": "env-key",
        "TRANSLATE_MODEL": "env-model",
    }
    document = parse_document(
        "config.toml",
        {"target_language": "English", "api": {"timeout": 30, "params": {"a": 1}}},
    )
    result = merged_api_settings(environment, "config.toml", document)
    assert isinstance(result, Ok)
    config = result.value
    assert config.base_url == "http://env"
    assert config.api_key == "env-key"
    assert config.model == "env-model"
    assert config.timeout == 5.0
    assert config.parameters["a"] == 1


def test_build_config_missing() -> None:
    assert DEFAULT_API_SETTINGS.base_url == MissingApiSetting()
    assert missing_api_settings(DEFAULT_API_SETTINGS) == (
        "api.base_url (TRANSLATE_BASE_URL)",
        "api.api_key (TRANSLATE_API_KEY)",
        "api.model (TRANSLATE_MODEL)",
    )
    result = build_config(DEFAULT_API_SETTINGS)
    assert isinstance(result, Err)
    assert "missing required API settings" in describe(result.error)

    supplied = ApiSettings(
        base_url=SuppliedApiSetting("http://endpoint.test/"),
        api_key=SuppliedApiSetting("key"),
        model=SuppliedApiSetting("model"),
    )
    assert missing_api_settings(supplied) == ()
    assert build_config(supplied) == Ok(
        Config("http://endpoint.test", "key", "model", 120.0, 100000, {})
    )


def test_parse_document() -> None:
    assert parse_document("f", {}) == Err(
        ConfigError("target language is required; set target_language in a config file")
    )
    assert parse_document("f", {"target_language": "English"}) == Ok(
        ConfigDocument(
            target_language=parse_target_language("English"),
            source_language=AUTO_SOURCE,
            filter=FilterSettings(),
        )
    )
    result = parse_document("f", {"weird": 1})
    assert isinstance(result, Err)
    assert "weird" in describe(result.error)
    for document in (
        {"glossary": "a.json"},
        {"glossary": [1]},
        {"glossary": [""]},
    ):
        bad_glossary = parse_document("f", document)
        assert isinstance(bad_glossary, Err)
        assert "glossary must be a list of file paths" in describe(bad_glossary.error)


def test_parse_options_table() -> None:
    assert parse_options_table("f", {"ascii": True}) == Ok(OptionDefaults(ascii=True))
    assert parse_options_table("f", {"ensure_paragraphs": True}) == Ok(
        OptionDefaults(ensure_paragraphs=ExplicitParagraphs(True))
    )
    assert parse_options_table("f", {"ensure_paragraphs": 2}) == Ok(
        OptionDefaults(
            ensure_paragraphs=ExplicitParagraphs(ExplicitParagraphCount(2)),
        )
    )
    assert parse_options_table("f", {"retranslate_untranslated": True}) == Ok(
        OptionDefaults(retranslate_untranslated=True)
    )
    assert parse_options_table("f", {"substitute_glossary_terms": True}) == Ok(
        OptionDefaults(substitute_glossary_terms=True)
    )
    assert isinstance(parse_options_table("f", {"ascii": "yes"}), Err)
    for bad in ("yes", 0, -1, 1.5, None):
        result = parse_options_table("f", {"ensure_paragraphs": bad})
        assert isinstance(result, Err)
        assert (
            "ensure_paragraphs must be true, false, or a positive integer"
            in describe(result.error)
        )
        result = parse_options_table("f", {"retranslate_untranslated": bad})
        assert isinstance(result, Err)
        assert "retranslate_untranslated must be true or false" in describe(
            result.error
        )
        result = parse_options_table("f", {"substitute_glossary_terms": bad})
        assert isinstance(result, Err)
        assert "substitute_glossary_terms must be true or false" in describe(
            result.error
        )
    assert isinstance(parse_options_table("f", {"other": 1}), Err)


def test_pass_draft_from() -> None:
    result = parsed_pass_table({"mode": "weird"}).run()
    assert isinstance(result, Err)
    assert (
        "f: [pass.p]: mode must be analysis, translate, review, or "
        "update_glossary" in describe(result.error)
    )

    result = pass_draft_from(
        "f",
        "p",
        {"mode": "update_glossary"},
        CustomInstruction("inst"),
        "update_glossary",
    )
    assert isinstance(result, Ok)
    assert result.value.mode == "update_glossary"
    assert result.value.target == parse_target_language("English")

    result = pass_draft_from(
        "f",
        "p",
        {"mode": "update_glossary", "target_language": "Chinese"},
        CustomInstruction("inst"),
        "update_glossary",
    )
    assert isinstance(result, Ok)
    assert result.value.target == parse_target_language("Chinese")

    for bad_target_language in ("", "  ", 3, True, None):
        result = pass_draft_from(
            "f",
            "p",
            {"mode": "update_glossary", "target_language": bad_target_language},
            CustomInstruction("inst"),
            "update_glossary",
        )
        assert isinstance(result, Err)
        assert "target_language must be a non-empty string" in describe(result.error)

    result = parsed_pass_table(
        {
            "mode": "translate",
            "target_language": "French",
            "instruction": "inst",
        }
    ).run()
    assert isinstance(result, Ok)
    assert result.value.target == parse_target_language("French")

    result = pass_draft_from(
        "f",
        "p",
        {"mode": "translate", "params": {"t": 1}},
        CustomInstruction("inst"),
        "translate",
    )
    assert isinstance(result, Ok)
    assert result.value.mode == "translate"
    assert result.value.model == InheritedModel()
    assert result.value.instruction == CustomInstruction("inst")
    assert result.value.ascii is False
    assert result.value.ensure_paragraphs == InheritedParagraphs()
    assert result.value.retranslate_untranslated is False

    result = pass_draft_from(
        "f",
        "p",
        {"mode": "translate", "retranslate_untranslated": True},
        CustomInstruction("inst"),
        "translate",
    )
    assert isinstance(result, Ok)
    assert result.value.retranslate_untranslated is True

    result = pass_draft_from(
        "f",
        "p",
        {"mode": "translate", "substitute_glossary_terms": True},
        CustomInstruction("inst"),
        "translate",
    )
    assert isinstance(result, Ok)
    assert result.value.substitute_glossary_terms is True

    non_translation_modes: tuple[PassMode, ...] = ("analysis", "update_glossary")
    for mode in non_translation_modes:
        result = pass_draft_from(
            "f",
            "p",
            {"mode": mode, "substitute_glossary_terms": True},
            CustomInstruction("inst"),
            mode,
        )
        assert isinstance(result, Err)
        assert (
            "substitute_glossary_terms applies only to translate and review "
            "passes" in describe(result.error)
        )

    for bad in ("yes", 0, -1, 1.5, None):
        result = pass_draft_from(
            "f",
            "p",
            {"mode": "translate", "substitute_glossary_terms": bad},
            CustomInstruction("inst"),
            "translate",
        )
        assert isinstance(result, Err)
        assert "substitute_glossary_terms must be true or false" in describe(
            result.error
        )

    for bad in ("yes", 0, -1, 1.5, None):
        result = pass_draft_from(
            "f",
            "p",
            {"mode": "translate", "retranslate_untranslated": bad},
            CustomInstruction("inst"),
            "translate",
        )
        assert isinstance(result, Err)
        assert "retranslate_untranslated must be true or false" in describe(
            result.error
        )

    result = pass_draft_from(
        "f",
        "p",
        {"mode": "translate", "ensure_paragraphs": True},
        CustomInstruction("inst"),
        "translate",
    )
    assert isinstance(result, Ok)
    assert result.value.ensure_paragraphs == ExplicitParagraphs(True)

    result = pass_draft_from(
        "f",
        "p",
        {"mode": "translate", "ensure_paragraphs": 3},
        CustomInstruction("inst"),
        "translate",
    )
    assert isinstance(result, Ok)
    assert result.value.ensure_paragraphs == ExplicitParagraphs(
        ExplicitParagraphCount(3)
    )

    for bad in ("yes", 0, -1, 1.5, None):
        result = pass_draft_from(
            "f",
            "p",
            {"mode": "translate", "ensure_paragraphs": bad},
            CustomInstruction("inst"),
            "translate",
        )
        assert isinstance(result, Err)
        assert (
            "ensure_paragraphs must be true, false, or a positive integer"
            in describe(result.error)
        )

    result = parsed_pass_table({"mode": "translate", "strict_fidelity": True}).run()
    assert isinstance(result, Err)
    assert "unknown key(s): strict_fidelity" in describe(result.error)


def test_option_defaults_apply_at_draft_construction() -> None:
    options = OptionDefaults(
        ascii=True,
        ensure_paragraphs=ExplicitParagraphs(True),
        retranslate_untranslated=True,
        substitute_glossary_terms=True,
    )
    inherited = pass_draft_from(
        "f", "p", {"mode": "translate"}, BuiltInInstruction(), "translate", options
    )
    assert isinstance(inherited, Ok)
    assert inherited.value.ascii is True
    assert inherited.value.ensure_paragraphs == InheritedParagraphs()
    assert inherited.value.retranslate_untranslated is True
    assert inherited.value.substitute_glossary_terms is True

    overridden = pass_draft_from(
        "f",
        "p",
        {
            "mode": "translate",
            "ascii": False,
            "ensure_paragraphs": False,
            "retranslate_untranslated": False,
            "substitute_glossary_terms": False,
        },
        BuiltInInstruction(),
        "translate",
        options,
    )
    assert isinstance(overridden, Ok)
    assert overridden.value.ascii is False
    assert overridden.value.ensure_paragraphs == ExplicitParagraphs(False)
    assert overridden.value.retranslate_untranslated is False
    assert overridden.value.substitute_glossary_terms is False


def test_pass_target_language_overrides_the_document_target() -> None:
    result = pass_draft_from(
        "f",
        "p",
        {"mode": "translate"},
        BuiltInInstruction(),
        "translate",
        global_target=parse_target_language("English"),
    )
    assert isinstance(result, Ok)
    assert result.value.target == parse_target_language("English")

    overridden = pass_draft_from(
        "f",
        "p",
        {"mode": "translate", "target_language": "Chinese"},
        BuiltInInstruction(),
        "translate",
        global_target=parse_target_language("English"),
    )
    assert isinstance(overridden, Ok)
    assert overridden.value.target == parse_target_language("Chinese")


def test_build_setup_resolves_ensure_paragraphs_precedence() -> None:
    config = Config("u", "k", "m", 1.0, 100, {})
    document = ConfigDocument(
        target_language=parse_target_language("English"),
        source_language=parse_source_language("auto"),
        filter=FilterSettings(),
    )

    def setup_with(options: OptionDefaults) -> Setup:
        resolved: Result[ResolvedPasses, TranslationError] = Ok(
            ResolvedPasses(
                option_defaults=options,
                global_prompts={},
                global_style=StylePolicy(),
                global_output=OutputPolicy(),
                pass_drafts=(
                    PassDraft(
                        name="unset",
                        mode="translate",
                        instruction=CustomInstruction("i"),
                        parameters={},
                        target=parse_target_language("English"),
                    ),
                    PassDraft(
                        name="explicit",
                        mode="translate",
                        instruction=CustomInstruction("i"),
                        parameters={},
                        target=parse_target_language("English"),
                        ensure_paragraphs=ExplicitParagraphs(False),
                    ),
                    PassDraft(
                        name="forced",
                        mode="translate",
                        instruction=CustomInstruction("i"),
                        parameters={},
                        target=parse_target_language("English"),
                        ensure_paragraphs=ExplicitParagraphs(True),
                    ),
                ),
            )
        )
        result = build_setup(config, resolved, document)
        assert isinstance(result, Ok)
        return result.value

    setup = setup_with(OptionDefaults())
    assert not setup.ensure_paragraphs
    assert [
        pass_definition.paragraph_tolerance for pass_definition in setup.passes
    ] == [
        ParagraphToleranceDisabled(),
        ParagraphToleranceDisabled(),
        ParagraphToleranceWithin(0),
    ]

    setup = setup_with(
        OptionDefaults(ensure_paragraphs=ExplicitParagraphs(ExplicitParagraphCount(2)))
    )
    assert setup.ensure_paragraphs == ExplicitParagraphCount(2)
    assert [
        pass_definition.paragraph_tolerance for pass_definition in setup.passes
    ] == [
        ParagraphToleranceWithin(2),
        ParagraphToleranceDisabled(),
        ParagraphToleranceWithin(0),
    ]


def test_ensure_paragraphs_output_precedence_matrix() -> None:
    config = Config("u", "k", "m", 1.0, 100, {})
    document = ConfigDocument(
        target_language=parse_target_language("English"),
        source_language=parse_source_language("auto"),
        filter=FilterSettings(),
    )
    approximate = OutputPolicy(paragraphs="approximate")

    def finalized_pass(
        options: OptionDefaults,
        output: OutputPolicy,
        ensure_paragraphs: ExplicitParagraphs | InheritedParagraphs = INHERITED,
    ) -> PassDefinition:
        resolved: Result[ResolvedPasses, TranslationError] = Ok(
            ResolvedPasses(
                option_defaults=options,
                global_prompts={},
                global_style=StylePolicy(),
                global_output=OutputPolicy(),
                pass_drafts=(
                    PassDraft(
                        name="p",
                        mode="translate",
                        instruction=BuiltInInstruction(),
                        parameters={},
                        target=parse_target_language("English"),
                        output=output,
                        ensure_paragraphs=ensure_paragraphs,
                    ),
                ),
            )
        )
        result = build_setup(config, resolved, document)
        assert isinstance(result, Ok)
        return result.value.passes[0]

    omitted_inherits = finalized_pass(OptionDefaults(), approximate)
    assert omitted_inherits.paragraph_tolerance == ParagraphToleranceWithin(1)
    assert omitted_inherits.output.paragraphs == "approximate"

    exact_disables = finalized_pass(OptionDefaults(), OutputPolicy())
    assert exact_disables.paragraph_tolerance == ParagraphToleranceDisabled()
    assert exact_disables.output.paragraphs == "exact"

    explicit_zero = finalized_pass(
        OptionDefaults(), approximate, ExplicitParagraphs(True)
    )
    assert explicit_zero.paragraph_tolerance == ParagraphToleranceWithin(0)
    assert explicit_zero.output.paragraphs == "exact"

    global_explicit = finalized_pass(
        OptionDefaults(ensure_paragraphs=ExplicitParagraphs(True)), approximate
    )
    assert global_explicit.paragraph_tolerance == ParagraphToleranceWithin(0)

    pass_wins = finalized_pass(
        OptionDefaults(ensure_paragraphs=ExplicitParagraphs(True)),
        approximate,
        ExplicitParagraphs(ExplicitParagraphCount(3)),
    )
    assert pass_wins.paragraph_tolerance == ParagraphToleranceWithin(3)


def test_resolve_call_settings() -> None:
    config = Config("u", "k", "default-model", 1.0, 100, {"a": 1})
    pass_definition = PassDefinition(
        name="p",
        instruction="i",
        operation=TranslateOperation(),
        parameters={"b": 2},
        model="pass-model",
        ascii=False,
        target=parse_target_language("English"),
    )
    model, parameters = resolve_call_settings(config, pass_definition)
    assert model == "pass-model"
    assert parameters == {"a": 1, "b": 2}


def test_finalization_inherits_the_config_model() -> None:
    config = Config("u", "k", "default-model", 1.0, 100, {})
    draft = PassDraft(
        name="p",
        mode="translate",
        instruction=CustomInstruction("i"),
        parameters={},
        target=parse_target_language("English"),
    )
    result = finalize_pass_draft(
        draft,
        config,
        parse_source_language("auto"),
        {},
        StylePolicy(),
        OutputPolicy(),
        InheritedParagraphs(),
    )
    assert isinstance(result, Ok)
    assert result.value[0].model == "default-model"

    explicit = replace(draft, model=ExplicitModel("pass-model"))
    result = finalize_pass_draft(
        explicit,
        config,
        parse_source_language("auto"),
        {},
        StylePolicy(),
        OutputPolicy(),
        InheritedParagraphs(),
    )
    assert isinstance(result, Ok)
    assert result.value[0].model == "pass-model"


def test_explicit_paragraph_setting_tolerances() -> None:
    assert explicit_paragraph_tolerance(False) == ParagraphToleranceDisabled()
    assert explicit_paragraph_tolerance(True) == ParagraphToleranceWithin(0)
    assert explicit_paragraph_tolerance(ExplicitParagraphCount(2)) == (
        ParagraphToleranceWithin(2)
    )
    assert str(ExplicitParagraphCount(2)) == "2"


def salt_test_pass() -> PassDefinition:
    return PassDefinition(
        name="p",
        instruction="i",
        operation=TranslateOperation(),
        parameters={},
        model="model-x",
        ascii=False,
        target=parse_target_language("English"),
    )


def test_pass_salt_includes_glossary_and_effective_language() -> None:
    pass_definition = salt_test_pass()
    assert pass_salt(pass_definition) == (
        CACHE_SALT_VERSION + "\x00p\x00i\x00\x00\x00[]\n\x00"
    )
    entries = (
        GlossaryEntry(
            "南京", SuppliedGlossaryText("Nanjing"), MissingGlossaryText(), "other"
        ),
    )
    salted = pass_salt(pass_definition, entries)
    assert salted != pass_salt(pass_definition)
    assert '"original": "南京"' in salted
    assert '"translated": "Nanjing"' in salted
    assert pass_salt(pass_definition, entries) == salted

    glossary_pass = replace(
        salt_test_pass(),
        instruction="",
        operation=UpdateGlossaryOperation("glossary.json"),
    )
    assert pass_salt(glossary_pass, entries) == pass_salt(glossary_pass)
    assert "南京" not in pass_salt(glossary_pass, entries)
    assert pass_salt(
        glossary_pass, effective_language=parse_target_language("Chinese")
    ) == pass_salt(
        replace(glossary_pass, target=parse_target_language("Chinese")),
        effective_language=parse_target_language("Chinese"),
    )


def test_pass_salt_includes_substitution_component() -> None:
    pass_definition = salt_test_pass()
    substituted = replace(pass_definition, substitute_glossary_terms=True)
    assert pass_salt(substituted) != pass_salt(pass_definition)
    assert pass_salt(substituted) == pass_salt(substituted)
    assert retranslation_salt(substituted) == (
        pass_salt(substituted) + "\x00retranslate"
    )


def test_pass_and_retranslation_salts_normalize_language() -> None:
    for operation in (
        AnalysisOperation(),
        TranslateOperation(),
        UpdateGlossaryOperation("glossary.json"),
    ):
        pass_definition = replace(salt_test_pass(), operation=operation)
        assert pass_salt(
            pass_definition, effective_language=parse_target_language("Chinese")
        ) != pass_salt(
            pass_definition, effective_language=parse_target_language("French")
        )
    pass_definition = salt_test_pass()
    assert pass_salt(
        pass_definition, effective_language=parse_target_language("Chinese")
    ) == pass_salt(pass_definition, effective_language=parse_target_language("chinese"))
    assert pass_salt(
        pass_definition, effective_language=parse_target_language("Chinese")
    ) == pass_salt(
        pass_definition, effective_language=parse_target_language("  CHINESE  ")
    )
    assert retranslation_salt(pass_definition) == (
        pass_salt(pass_definition) + "\x00retranslate"
    )
    assert retranslation_salt(
        pass_definition, effective_language=parse_target_language("Chinese")
    ) != retranslation_salt(
        pass_definition, effective_language=parse_target_language("English")
    )


def test_pass_salt_distinguishes_source_language_from_target() -> None:
    pass_definition = salt_test_pass()
    chinese_source = pass_salt(
        pass_definition, source_language=parse_source_language("Chinese")
    )
    assert chinese_source != pass_salt(pass_definition)
    assert pass_salt(
        pass_definition, source_language=parse_source_language(" MUL ")
    ) == pass_salt(pass_definition, source_language=parse_source_language("mixed"))
    assert pass_salt(
        pass_definition, source_language=parse_source_language("auto")
    ) == pass_salt(pass_definition, source_language=parse_source_language("guess"))
    assert pass_salt(
        pass_definition, source_language=parse_source_language("mul")
    ) == pass_salt(pass_definition, source_language=parse_source_language("mixed"))
    assert pass_salt(
        pass_definition,
        effective_language=parse_target_language("Chinese"),
        source_language=parse_source_language("French"),
    ) != pass_salt(
        pass_definition,
        effective_language=parse_target_language("French"),
        source_language=parse_source_language("Chinese"),
    )
    assert retranslation_salt(
        pass_definition, source_language=parse_source_language("Chinese")
    ) != retranslation_salt(
        pass_definition, source_language=parse_source_language("French")
    )
    assert retranslation_salt(
        pass_definition, source_language=parse_source_language("auto")
    ) == retranslation_salt(
        pass_definition, source_language=parse_source_language("und")
    )


def test_cache_salts_follow_the_documented_version_bump() -> None:
    pass_definition = salt_test_pass()
    current = pass_salt(
        pass_definition,
        effective_language=parse_target_language("English"),
        source_language=parse_source_language("Chinese"),
    )
    assert current == (
        CACHE_SALT_VERSION + "\x00p\x00i\x00english\x00Chinese\x00[]\n\x00"
    )
    assert cache_key("text", "model", current) != cache_key("text", "model")


def test_cache_key_variants() -> None:
    base = cache_key("text", "model")
    assert base == cache_key("text", "model")
    assert base != cache_key("text", "model", "salt")
    assert base != cache_key("text", "model", "", "work")
    assert base != cache_key("text", "model", "", "", {"temperature": 1})
    assert base != cache_key("text", "model", analysis="brief")
    assert cache_key("text", "model", analysis="brief") == cache_key(
        "text", "model", analysis="brief"
    )


def test_parse_pass_table_and_inline_instruction() -> None:
    parsed = parsed_pass_table({"instruction": " do "}).run()
    assert isinstance(parsed, Ok)
    assert parsed.value.name == "p"
    assert parsed.value.instruction == CustomInstruction("do")
    omitted = parsed_pass_table({}).run()
    assert isinstance(omitted, Ok)
    assert omitted.value.instruction == BuiltInInstruction()
    table = {"mode": "analysis", "instruction": "a"}
    conflicting = parsed_pass_table(table).run()
    assert isinstance(conflicting, Ok)
    empty = parsed_pass_table({"mode": "analysis"}).run()
    assert isinstance(empty, Ok)
    assert empty.value.instruction == BuiltInInstruction()

    inline = load_instruction_text("f", "p", {"instruction": " inst "}, ".").run()
    assert isinstance(inline, Ok)
    assert inline.value == CustomInstruction("inst")
    missing_source = load_instruction_text("f", "p", {"mode": "custom"}, ".").run()
    assert isinstance(missing_source, Ok)
    assert missing_source.value == BuiltInInstruction()
    conflicting_load = load_instruction_text(
        "f", "p", {"instruction": "", "instruction_file": "x"}, "."
    ).run()
    assert isinstance(conflicting_load, Err)
    assert "exactly one of instruction_file or instruction is required" in describe(
        conflicting_load.error
    )
    for instruction in ("   ", "", 3, None):
        result = load_instruction_text(
            "f", "p", {"instruction": instruction}, "."
        ).run()
        assert isinstance(result, Err)
        assert "instruction is empty" in describe(result.error)


def test_parse_pass_table_rejects_non_table() -> None:
    non_table = parsed_pass_table("translate").run()
    assert isinstance(non_table, Err)
    assert "[pass.p] must be a table" in describe(non_table.error)


def test_document_passes_rejects_empty_pass_name() -> None:
    result = document_passes(
        "f",
        {"": {"instruction": "i"}},
        OptionDefaults(),
        parse_target_language("English"),
        StylePolicy(),
        OutputPolicy(),
    ).run()
    assert isinstance(result, Err)
    assert "pass names must be non-empty strings" in describe(result.error)


def test_document_passes_without_tables_fails_config() -> None:
    result = document_passes(
        "f",
        {},
        OptionDefaults(),
        parse_target_language("English"),
        StylePolicy(),
        OutputPolicy(),
    ).run()
    assert isinstance(result, Err)
    assert "no [pass.<name>] tables" in describe(result.error)


def test_resolve_passes_requires_pass_table() -> None:
    result = resolve_passes(
        "user", ok_document({"target_language": "English", "api": {}})
    ).run()
    assert isinstance(result, Err)
    assert "no [pass.<name>] tables" in describe(result.error)


def test_resolve_passes_selection_and_options() -> None:
    user = ok_document(
        {
            "target_language": "English",
            "api": {},
            "options": {"ascii": True},
            "pass": {"p": {"instruction": "i"}},
        }
    )
    result = resolve_passes("user", user).run()
    assert isinstance(result, Ok)
    assert result.value.global_style == StylePolicy()
    assert result.value.option_defaults == OptionDefaults(ascii=True)
    assert dict(result.value.global_prompts) == {}
    assert len(result.value.pass_drafts) == 1


def test_resolve_config_path_requested_then_xdg_default() -> None:
    assert resolve_config_path(ExplicitConfigPath("a.toml"), {}).run() == "a.toml"
    assert resolve_config_path(ExplicitConfigPath(" a.toml "), {}).run() == " a.toml "
    assert (
        resolve_config_path(DefaultConfigPath(), {"XDG_CONFIG_HOME": "/cfg"}).run()
        == "/cfg/l2l/config.toml"
    )
    # TRANSLATE_CONFIG is no longer honoured
    assert (
        resolve_config_path(
            DefaultConfigPath(),
            {"TRANSLATE_CONFIG": "b.toml", "XDG_CONFIG_HOME": "/cfg"},
        ).run()
        == "/cfg/l2l/config.toml"
    )


def test_mask_api_key() -> None:
    assert mask_api_key("secret-key") == "secr...ey"
    assert mask_api_key("short") == "***"
    assert mask_api_key("") == "***"


def test_setup_report_lists_api_and_passes() -> None:
    setup = Setup(
        config=Config(
            base_url="http://endpoint.test/v1",
            api_key="secret-key",
            model="m",
            timeout=30.0,
            maximum_tokens=1000,
            parameters={"temperature": 1},
        ),
        passes=(
            PassDefinition(
                name="translate",
                instruction="T.",
                operation=TranslateOperation(),
                parameters={"reasoning": "high"},
                model="m",
                ascii=True,
                target=parse_target_language("English"),
            ),
        ),
        ensure_paragraphs=False,
        target=parse_target_language("English"),
        source=parse_source_language("auto"),
    )
    report = setup_report(setup, True)
    assert "api.base_url: http://endpoint.test/v1" in report
    assert "api.model: m" in report
    assert "api.api_key: secr...ey" in report
    assert '"temperature": 1' in report
    assert (
        "pass 1/1 [translate]: mode=translate ascii=True"
        " retranslate_untranslated=False model=m instruction=2 chars"
        " target_language=English scripts=Latin"
        " uses_target_language_placeholder=False" in report
    )
    assert "options.ensure_paragraphs: True" in report


def test_pass_draft_from_parses_paragraphs_per_call() -> None:
    absent = pass_draft_from(
        "f", "p", {"instruction": "i"}, BuiltInInstruction(), "translate"
    )
    assert isinstance(absent, Ok)
    assert absent.value.paragraph_grouping == TokenBudgetGrouping()

    zero = pass_draft_from(
        "f",
        "p",
        {"mode": "translate", "paragraphs_per_call": 0},
        CustomInstruction("inst"),
        "translate",
    )
    assert isinstance(zero, Ok)
    assert zero.value.paragraph_grouping == TokenBudgetGrouping()

    batched = pass_draft_from(
        "f",
        "p",
        {"mode": "translate", "paragraphs_per_call": 3},
        CustomInstruction("inst"),
        "translate",
    )
    assert isinstance(batched, Ok)
    assert batched.value.paragraph_grouping == ParagraphsPerCall(3)

    for bad in (-1, True, 1.5, "all", "3"):
        result = pass_draft_from(
            "f",
            "p",
            {"mode": "translate", "paragraphs_per_call": bad},
            CustomInstruction("inst"),
            "translate",
        )
        assert isinstance(result, Err)
        assert (
            "paragraphs_per_call must be a non-negative integer "
            "(0 groups by token budget)" in describe(result.error)
        )

    non_translation_modes: tuple[PassMode, ...] = ("analysis", "update_glossary")
    for mode in non_translation_modes:
        result = pass_draft_from(
            "f",
            "p",
            {"mode": mode, "paragraphs_per_call": 2},
            BuiltInInstruction(),
            mode,
        )
        assert isinstance(result, Err)
        assert (
            "paragraphs_per_call applies only to translate and review passes"
            in describe(result.error)
        )

    batching_modes: tuple[PassMode, ...] = ("translate", "review")
    for mode in batching_modes:
        result = pass_draft_from(
            "f",
            "p",
            {"mode": mode, "paragraphs_per_call": 2},
            BuiltInInstruction(),
            mode,
        )
        assert isinstance(result, Ok)
        assert result.value.paragraph_grouping == ParagraphsPerCall(2)


def test_parse_pass_table_rejects_removed_mode_names() -> None:
    for mode in ("chunk", "paragraph"):
        result = parsed_pass_table({"mode": mode}).run()
        assert isinstance(result, Err)
        assert (
            "f: [pass.p]: mode must be analysis, translate, review, or "
            "update_glossary" in describe(result.error)
        )


def test_finalized_pass_definition_forwards_paragraphs_per_call() -> None:
    result = finalize_pass_draft(
        PassDraft(
            name="p",
            mode="translate",
            instruction=BuiltInInstruction(),
            parameters={},
            target=parse_target_language("English"),
            ascii=False,
            paragraph_grouping=ParagraphsPerCall(3),
        ),
        Config("u", "k", "m", 1.0, 100, {}),
        parse_source_language("Chinese"),
        {},
        StylePolicy(),
        OutputPolicy(),
        InheritedParagraphs(),
    )
    assert isinstance(result, Ok)
    assert result.value[0].paragraph_grouping == ParagraphsPerCall(3)


def test_pass_draft_from_parses_concurrent_calls() -> None:
    absent = pass_draft_from(
        "f", "p", {"instruction": "i"}, BuiltInInstruction(), "translate"
    )
    assert isinstance(absent, Ok)
    assert absent.value.concurrent_calls == 1

    for mode in ("translate", "review"):
        allowed = pass_draft_from(
            "f", "p", {"mode": mode, "concurrent_calls": 2}, BuiltInInstruction(), mode
        )
        assert isinstance(allowed, Ok)
        assert allowed.value.concurrent_calls == 2

    for bad in (0, -1, True, 1.5, "many", "4"):
        result = pass_draft_from(
            "f",
            "p",
            {"mode": "translate", "concurrent_calls": bad},
            CustomInstruction("inst"),
            "translate",
        )
        assert isinstance(result, Err)
        assert "concurrent_calls must be a positive integer" in describe(result.error)

    non_translation_modes: tuple[PassMode, ...] = ("analysis", "update_glossary")
    for mode in non_translation_modes:
        result = pass_draft_from(
            "f", "p", {"mode": mode, "concurrent_calls": 2}, BuiltInInstruction(), mode
        )
        assert isinstance(result, Err)
        assert (
            "concurrent_calls applies only to translate and review passes"
            in describe(result.error)
        )


def test_finalized_pass_definition_forwards_concurrent_calls() -> None:
    for draft_concurrent_calls, expected in (
        (2, 2),
        (DEFAULT_CONCURRENT_CALLS, 1),
    ):
        result = finalize_pass_draft(
            PassDraft(
                name="p",
                mode="translate",
                instruction=BuiltInInstruction(),
                parameters={},
                target=parse_target_language("English"),
                ascii=False,
                paragraph_grouping=ParagraphsPerCall(3),
                concurrent_calls=draft_concurrent_calls,
            ),
            Config("u", "k", "m", 1.0, 100, {}),
            parse_source_language("Chinese"),
            {},
            StylePolicy(),
            OutputPolicy(),
            InheritedParagraphs(),
        )
        assert isinstance(result, Ok)
        assert result.value[0].concurrent_calls == expected


def test_pass_draft_from_rejects_bad_fields() -> None:
    for bad_ascii in ("yes", None):
        result = pass_draft_from(
            "f",
            "p",
            {"mode": "translate", "ascii": bad_ascii},
            CustomInstruction("i"),
            "translate",
        )
        assert isinstance(result, Err)
        assert "ascii must be true or false" in describe(result.error)

    for bad_model in ("  ", None):
        result = pass_draft_from(
            "f",
            "p",
            {"mode": "translate", "model": bad_model},
            CustomInstruction("i"),
            "translate",
        )
        assert isinstance(result, Err)
        assert "model must be a non-empty string" in describe(result.error)

    result = pass_draft_from(
        "f",
        "p",
        {"mode": "translate", "params": 3},
        CustomInstruction("i"),
        "translate",
    )
    assert isinstance(result, Err)
    assert "params must be a table" in describe(result.error)


def test_pass_draft_from_accepts_valid_fields() -> None:
    result = pass_draft_from(
        "f",
        "p",
        {
            "mode": "translate",
            "ascii": True,
            "model": " m1 ",
            "target_language": " ja ",
            "retranslate_untranslated": True,
        },
        CustomInstruction("i"),
        "translate",
    )
    assert isinstance(result, Ok)
    assert result.value.ascii is True
    assert result.value.model == ExplicitModel("m1")
    assert result.value.target == parse_target_language("ja")
    assert result.value.retranslate_untranslated is True


def test_pass_draft_from_validates_include_types() -> None:
    result = pass_draft_from(
        "f",
        "p",
        {"mode": "update_glossary", "include_types": ["character"]},
        CustomInstruction("i"),
        "update_glossary",
    )
    assert isinstance(result, Ok)
    assert result.value.include_types == SelectedGlossaryTypes(("character",))

    all_type_tables: tuple[dict[str, object], ...] = (
        {"mode": "update_glossary"},
        {"mode": "update_glossary", "include_types": []},
    )
    for table in all_type_tables:
        result = pass_draft_from(
            "f",
            "p",
            table,
            CustomInstruction("i"),
            "update_glossary",
        )
        assert isinstance(result, Ok)
        assert result.value.include_types == AllGlossaryTypes()

    result = pass_draft_from(
        "f",
        "p",
        {"mode": "translate", "include_types": ["character"]},
        CustomInstruction("i"),
        "translate",
    )
    assert isinstance(result, Err)
    assert "include_types applies only to update_glossary passes" in describe(
        result.error
    )

    for bad_include_types in (
        "character",
        3,
        [""],
        ["vehicle"],
        [3],
        ["character", ""],
    ):
        result = pass_draft_from(
            "f",
            "p",
            {"mode": "update_glossary", "include_types": bad_include_types},
            CustomInstruction("i"),
            "update_glossary",
        )
        assert isinstance(result, Err)
        assert "include_types" in describe(result.error)


def test_document_passes_rejects_bad_pass_tables() -> None:
    result = document_passes(
        "f",
        {"p": "translate"},
        OptionDefaults(),
        parse_target_language("English"),
        StylePolicy(),
        OutputPolicy(),
    ).run()
    assert isinstance(result, Err)
    assert "[pass.p] must be a table" in describe(result.error)


def test_document_passes_preserves_document_order() -> None:
    result = document_passes(
        "f",
        {
            "c": {"mode": "analysis"},
            "a": {"instruction": "i-a"},
            "b": {"instruction": "i-b"},
        },
        OptionDefaults(),
        parse_target_language("English"),
        StylePolicy(),
        OutputPolicy(),
    ).run()
    assert isinstance(result, Ok)
    assert [draft.name for draft in result.value] == ["c", "a", "b"]


def test_document_passes_rejects_name_key() -> None:
    result = document_passes(
        "f",
        {"p": {"name": "p", "instruction": "i"}},
        OptionDefaults(),
        parse_target_language("English"),
        StylePolicy(),
        OutputPolicy(),
    ).run()
    assert isinstance(result, Err)
    assert "unknown key(s): name" in describe(result.error)


def test_document_rejects_non_table_pass() -> None:
    result = parse_document("f", {"target_language": "English", "pass": 3})
    assert isinstance(result, Err)
    assert "[pass] must be a table" in describe(result.error)


def test_load_instruction_text_rejects_bad_file_settings(
    tmp_path: Path,
) -> None:
    result = load_instruction_text(
        "f", "p", {"instruction_file": 3}, str(tmp_path)
    ).run()
    assert isinstance(result, Err)
    assert "instruction_file must be a path" in describe(result.error)

    result = load_instruction_text(
        "f", "p", {"instruction_file": "missing.txt"}, str(tmp_path)
    ).run()
    assert isinstance(result, Err)
    assert isinstance(result.error, FileError)
    assert "could not read f: [pass.p]: instruction file" in describe(result.error)


def test_load_instruction_text_reads_a_non_empty_instruction_file(
    tmp_path: Path,
) -> None:
    path = tmp_path / "instruction.txt"
    path.write_text("  translate with care \n", encoding="utf-8")
    result = load_instruction_text(
        "f", "p", {"instruction_file": "instruction.txt"}, str(tmp_path)
    ).run()
    assert isinstance(result, Ok)
    assert result.value == CustomInstruction("translate with care")


def test_load_instruction_text_rejects_an_empty_instruction_file(
    tmp_path: Path,
) -> None:
    path = tmp_path / "instruction.txt"
    path.write_text("   \n", encoding="utf-8")
    result = load_instruction_text(
        "f", "p", {"instruction_file": "instruction.txt"}, str(tmp_path)
    ).run()
    assert isinstance(result, Err)
    assert "instruction file is empty" in describe(result.error)


def test_read_document_without_a_file_fails_on_missing_target() -> None:
    result = read_document("f", "config file", exists=False).run()
    assert isinstance(result, Err)
    assert (
        "target language is required; set target_language in a config file"
        in describe(result.error)
    )


def test_resolve_config_path_default_is_xdg_user_config(tmp_path: Path) -> None:
    user_root = tmp_path / "cfg"
    user_path = user_root / "l2l" / "config.toml"
    assert resolve_config_path(
        DefaultConfigPath(), {"XDG_CONFIG_HOME": str(user_root)}
    ).run() == str(user_path)
    # the local ./l2l.toml file is no longer a config source
    (tmp_path / "l2l.toml").write_text('[pass.x]\nmode = "translate"\n')
    assert resolve_config_path(
        DefaultConfigPath(), {"XDG_CONFIG_HOME": str(user_root)}
    ).run() == str(user_path)


def test_load_setup_reports_malformed_toml(tmp_path: Path) -> None:
    config_path = tmp_path / "broken.toml"
    config_path.write_text("[api\nbroken", encoding="utf-8")
    arguments = Arguments(
        command=TranslateCommand(dry_run=False),
        default_glossary="",
        config=ExplicitConfigPath(str(config_path)),
    )
    result = load_setup(arguments, {}).run()
    assert isinstance(result, Err)
    assert "cannot parse config file" in describe(result.error)


def test_pass_params_must_contain_json_values() -> None:
    result = pass_draft_from(
        "f", "p", {"params": {"t": [object()]}}, CustomInstruction("i"), "translate"
    )
    assert isinstance(result, Err)
    assert "params must contain only JSON values" in describe(result.error)


SELECTED_CONFIG_TEXT: Final = (
    'target_language = "English"\n'
    'glossary = ["selected-glossary.json"]\n'
    "\n[api]\n"
    'base_url = "http://endpoint.test/v1"\n'
    'api_key = "key"\n'
    'model = "m"\n'
    "\n[pass.translate]\n"
    'mode = "translate"\n'
    'instruction = "Translate."\n'
)


def glossary_arguments(config_path: Path) -> Arguments:
    return Arguments(
        command=TranslateCommand(dry_run=False),
        default_glossary="",
        config=ExplicitConfigPath(str(config_path)),
    )


def test_document_language_parsing_validates() -> None:
    assert parse_document_target_language("f", {"target_language": " French "}) == Ok(
        parse_target_language("French")
    )
    for bad_target_language in ("", "  ", 3, True, None):
        result = parse_document_target_language(
            "f", {"target_language": bad_target_language}
        )
        assert isinstance(result, Err)
        assert "target_language must be a non-empty string" in describe(result.error)

    missing = parse_document_target_language("f", {})
    assert isinstance(missing, Err)
    assert (
        "target language is required; set target_language in a config file"
        in describe(missing.error)
    )

    assert parse_document_source_language("f", {}) == Ok(parse_source_language("auto"))
    assert parse_document_source_language("f", {"source_language": " Chinese "}) == Ok(
        parse_source_language("Chinese")
    )
    for bad_source_language in ("", "  ", 3, True, None):
        source_result = parse_document_source_language(
            "f", {"source_language": bad_source_language}
        )
        assert isinstance(source_result, Err)
        assert "source_language must be a non-empty string" in describe(
            source_result.error
        )


def test_parse_document_reads_the_source_language() -> None:
    document = parse_document(
        "config.toml", {"target_language": "English", "source_language": "Spanish"}
    )
    assert isinstance(document, Ok)
    assert document.value.source_language == parse_source_language("Spanish")

    without_source = parse_document("config.toml", {"target_language": "English"})
    assert isinstance(without_source, Ok)
    assert without_source.value.source_language == AUTO_SOURCE


def test_parse_document_normalizes_the_source_language_once() -> None:
    mixed = parse_document(
        "config.toml", {"target_language": "English", "source_language": " MUL "}
    )
    assert isinstance(mixed, Ok)
    assert mixed.value.source_language == MIXED_SOURCE

    guess = parse_document(
        "config.toml", {"target_language": "English", "source_language": "Guess"}
    )
    assert isinstance(guess, Ok)
    assert guess.value.source_language == AUTO_SOURCE


def test_parse_document_fails_on_invalid_source_language() -> None:
    for value in ("", "  ", 3, True):
        result = parse_document(
            "config.toml", {"target_language": "English", "source_language": value}
        )
        assert isinstance(result, Err)
        assert "source_language must be a non-empty string" in describe(result.error)


def test_load_setup_threads_resolved_source_language(tmp_path: Path) -> None:
    config_path = tmp_path / "book.toml"
    config_path.write_text(
        SELECTED_CONFIG_TEXT.replace(
            'target_language = "English"\n',
            'target_language = "English"\nsource_language = " MUL "\n',
        ).replace('glossary = ["selected-glossary.json"]\n', ""),
        encoding="utf-8",
    )
    result = load_setup(
        glossary_arguments(config_path),
        {"XDG_CONFIG_HOME": str(tmp_path / "nouser")},
    ).run()
    assert isinstance(result, Ok)
    assert source_language_text(result.value.source) == "mixed"


def test_load_setup_defaults_source_language_to_auto(tmp_path: Path) -> None:
    config_path = tmp_path / "book.toml"
    config_path.write_text(
        SELECTED_CONFIG_TEXT.replace('glossary = ["selected-glossary.json"]\n', ""),
        encoding="utf-8",
    )
    result = load_setup(
        glossary_arguments(config_path),
        {"XDG_CONFIG_HOME": str(tmp_path / "nouser")},
    ).run()
    assert isinstance(result, Ok)
    assert source_language_text(result.value.source) == "auto"


def test_load_setup_requires_target_language(tmp_path: Path) -> None:
    config_path = tmp_path / "book.toml"
    config_path.write_text(
        SELECTED_CONFIG_TEXT.replace('target_language = "English"\n', ""),
        encoding="utf-8",
    )
    result = load_setup(
        glossary_arguments(config_path),
        {"XDG_CONFIG_HOME": str(tmp_path / "nouser")},
    ).run()
    assert isinstance(result, Err)
    assert (
        "target language is required; set target_language in a config file"
        in describe(result.error)
    )


def test_load_setup_resolves_target_language_precedence(tmp_path: Path) -> None:
    user_home = tmp_path / "user"
    user_config_directory = user_home / "l2l"
    user_config_directory.mkdir(parents=True)
    (user_config_directory / "config.toml").write_text(
        'target_language = "Japanese"\n', encoding="utf-8"
    )

    selected_directory = tmp_path / "selected"
    selected_directory.mkdir()
    selected_config = selected_directory / "book.toml"
    selected_config.write_text(SELECTED_CONFIG_TEXT, encoding="utf-8")
    (selected_directory / "selected-glossary.json").write_text("[]", encoding="utf-8")

    environment = {"XDG_CONFIG_HOME": str(user_home)}
    configured = load_setup(glossary_arguments(selected_config), environment).run()
    assert isinstance(configured, Ok)
    assert configured.value.target.text == "English"


def test_parse_document_rejects_bad_glossary_values() -> None:
    for document in (
        {"glossary": None},
        {"glossary": "a.json"},
        {"glossary": [1]},
        {"glossary": [""]},
    ):
        result = parse_document("f", document)
        assert isinstance(result, Err)
        assert "f: glossary must be a list of file paths" in describe(result.error)


def test_load_setup_resolves_and_merges_glossaries(tmp_path: Path) -> None:
    config_directory = tmp_path / "book"
    config_directory.mkdir()
    config_path = config_directory / "book.toml"
    config_path.write_text(SELECTED_CONFIG_TEXT, encoding="utf-8")
    (config_directory / "selected-glossary.json").write_text(
        '[{"original": "甲", "translated": "Aleph", "pronouns": "she/her"}]',
        encoding="utf-8",
    )

    cli_glossary = tmp_path / "cli-glossary.json"
    cli_glossary.write_text(
        '[{"original": "乙", "translated": "Bee"}]', encoding="utf-8"
    )

    arguments = replace(glossary_arguments(config_path), glossary=(str(cli_glossary),))
    result = load_setup(arguments, {"XDG_CONFIG_HOME": str(tmp_path / "nouser")}).run()
    assert isinstance(result, Ok)
    setup = result.value
    assert setup.glossary_paths == (
        str(config_directory / "selected-glossary.json"),
        str(cli_glossary),
    )
    assert [entry.original for entry in setup.glossary_entries] == ["甲", "乙"]
    assert setup.glossary_entries[0].translated == SuppliedGlossaryText("Aleph")
    for pass_definition in setup.passes:
        assert pass_definition.instruction == "Translate."


def test_load_setup_treats_unwritten_glossary_files_as_empty(tmp_path: Path) -> None:
    config_path = tmp_path / "book.toml"
    config_path.write_text(SELECTED_CONFIG_TEXT, encoding="utf-8")
    (tmp_path / "selected-glossary.json").write_text("\n", encoding="utf-8")

    not_written = tmp_path / "not-written.json"
    arguments = replace(glossary_arguments(config_path), glossary=(str(not_written),))
    result = load_setup(arguments, {"XDG_CONFIG_HOME": str(tmp_path / "nouser")}).run()
    assert isinstance(result, Ok)
    setup = result.value
    assert setup.glossary_paths == (
        str(tmp_path / "selected-glossary.json"),
        str(not_written),
    )
    assert setup.glossary_entries == ()


def test_load_setup_without_glossary_keeps_instructions(tmp_path: Path) -> None:
    config_path = tmp_path / "book.toml"
    config_path.write_text(
        SELECTED_CONFIG_TEXT.replace('glossary = ["selected-glossary.json"]\n', ""),
        encoding="utf-8",
    )
    result = load_setup(
        glossary_arguments(config_path),
        {"XDG_CONFIG_HOME": str(tmp_path / "nouser")},
    ).run()
    assert isinstance(result, Ok)
    setup = result.value
    assert setup.glossary_paths == ()
    assert setup.glossary_entries == ()
    assert [pass_definition.instruction for pass_definition in setup.passes] == [
        "Translate."
    ]


def test_load_setup_rejects_invalid_glossary_entries(tmp_path: Path) -> None:
    config_path = tmp_path / "book.toml"
    config_path.write_text(SELECTED_CONFIG_TEXT, encoding="utf-8")
    (tmp_path / "selected-glossary.json").write_text(
        '[{"translated": "x"}]', encoding="utf-8"
    )
    result = load_setup(
        glossary_arguments(config_path),
        {"XDG_CONFIG_HOME": str(tmp_path / "nouser")},
    ).run()
    assert isinstance(result, Err)
    assert "entry 1" in describe(result.error)


def test_load_setup_accepts_update_glossary_pass_with_cli_glossary(
    tmp_path: Path,
) -> None:
    config_path = tmp_path / "book.toml"
    config_path.write_text(
        SELECTED_CONFIG_TEXT.replace(
            'mode = "translate"', 'mode = "update_glossary"'
        ).replace("[pass.translate]", "[pass.glossary]"),
        encoding="utf-8",
    )
    (tmp_path / "selected-glossary.json").write_text(
        '[{"original": "甲", "translated": "Aleph"}]', encoding="utf-8"
    )
    cli_glossary = tmp_path / "cli-glossary.json"
    cli_glossary.write_text("[]", encoding="utf-8")
    arguments = replace(glossary_arguments(config_path), glossary=(str(cli_glossary),))
    result = load_setup(arguments, {"XDG_CONFIG_HOME": str(tmp_path / "nouser")}).run()
    assert isinstance(result, Ok)
    setup = result.value
    assert setup.passes[0].operation == UpdateGlossaryOperation(str(cli_glossary))
    assert setup.passes[0].mode == "update_glossary"
    assert [item.original for item in setup.glossary_entries] == ["甲"]


def test_load_setup_rejects_update_glossary_pass_without_cli_glossary(
    tmp_path: Path,
) -> None:
    config_path = tmp_path / "book.toml"
    config_path.write_text(
        SELECTED_CONFIG_TEXT.replace('mode = "translate"', 'mode = "update_glossary"'),
        encoding="utf-8",
    )
    (tmp_path / "selected-glossary.json").write_text(
        '[{"original": "甲", "translated": "Aleph"}]', encoding="utf-8"
    )
    result = load_setup(
        glossary_arguments(config_path),
        {"XDG_CONFIG_HOME": str(tmp_path / "nouser")},
    ).run()
    assert isinstance(result, Err)
    assert (
        "an update_glossary pass requires at least one --glossary file on the "
        "command line" in describe(result.error)
    )


def test_setup_report_lists_glossary_when_configured() -> None:
    setup = Setup(
        config=Config(
            base_url="http://endpoint.test/v1",
            api_key="secret-key",
            model="m",
            timeout=30.0,
            maximum_tokens=1000,
            parameters={},
        ),
        passes=(
            PassDefinition(
                name="translate",
                instruction="T.",
                operation=TranslateOperation(),
                parameters={},
                model="m",
                ascii=True,
                target=parse_target_language("English"),
            ),
        ),
        ensure_paragraphs=False,
        target=parse_target_language("English"),
        source=parse_source_language("auto"),
        glossary_paths=("generic.json", "book.json"),
        glossary_entries=(
            GlossaryEntry(
                "南京", SuppliedGlossaryText("Nanjing"), MissingGlossaryText(), "other"
            ),
        ),
    )
    report = setup_report(setup, False)
    assert "glossary: 2 file(s), 1 entries" in report
    assert "  - generic.json" in report
    assert "  - book.json" in report


def test_setup_report_omits_glossary_when_unconfigured() -> None:
    setup = Setup(
        config=Config(
            base_url="http://endpoint.test/v1",
            api_key="secret-key",
            model="m",
            timeout=30.0,
            maximum_tokens=1000,
            parameters={},
        ),
        passes=(
            PassDefinition(
                name="translate",
                instruction="T.",
                operation=TranslateOperation(),
                parameters={},
                model="m",
                ascii=True,
                target=parse_target_language("English"),
            ),
        ),
        ensure_paragraphs=False,
        target=parse_target_language("English"),
        source=parse_source_language("auto"),
    )
    assert "glossary" not in setup_report(setup, False)


def make_setup_for_warnings(
    target_language: str = "English",
    passes: tuple[PassDefinition, ...] = (),
    glossary_entries: tuple[GlossaryEntry, ...] = (),
) -> Setup:
    return Setup(
        config=Config("u", "k", "m", 1.0, 1000, {}),
        passes=passes,
        ensure_paragraphs=False,
        target=parse_target_language(target_language),
        source=parse_source_language("auto"),
        glossary_entries=glossary_entries,
    )


def test_ascii_pass_with_non_latin_target_fails_at_finalization() -> None:
    def finalized(
        target_language: str,
    ) -> Result[
        tuple[PassDefinition, tuple[str, ...]],
        TranslationError,
    ]:
        ascii_draft = PassDraft(
            name="p",
            mode="translate",
            instruction=CustomInstruction("i"),
            parameters={},
            target=parse_target_language(target_language),
            ascii=True,
        )
        return finalize_pass_draft(
            ascii_draft,
            Config("u", "k", "m", 1.0, 100, {}),
            parse_source_language("auto"),
            {},
            StylePolicy(),
            OutputPolicy(),
            InheritedParagraphs(),
        )

    for language in ("English", "Spanish", "English (US)", "Zorblaxian"):
        assert isinstance(finalized(language), Ok)

    rejected = finalized("Chinese")
    assert isinstance(rejected, Err)
    message = describe(rejected.error)
    assert "pass 1 [p]" in message
    assert "Chinese" in message
    assert "Han" in message
    assert "ascii = false" in message

    overridden = finalize_pass_draft(
        PassDraft(
            name="p",
            mode="translate",
            instruction=CustomInstruction("i"),
            parameters={},
            target=parse_target_language("Japanese"),
            ascii=True,
        ),
        Config("u", "k", "m", 1.0, 100, {}),
        parse_source_language("auto"),
        {},
        StylePolicy(),
        OutputPolicy(),
        InheritedParagraphs(),
    )
    assert isinstance(overridden, Err)
    assert "Japanese" in describe(overridden.error)


def test_setup_warnings_report_unknown_languages() -> None:
    warnings = setup_warnings(make_setup_for_warnings("Zorblaxian"))
    assert len(warnings) == 1
    assert "not recognized" in warnings[0]
    assert setup_warnings(make_setup_for_warnings("English")) == ()


def warning_test_pass(instruction: str) -> PassDefinition:
    return PassDefinition(
        name="p",
        instruction=instruction,
        operation=TranslateOperation(),
        parameters={},
        model="model-x",
        ascii=False,
        target=parse_target_language("English"),
    )


def test_setup_warnings_report_instructions_without_the_language() -> None:
    without_language = make_setup_for_warnings("English", (warning_test_pass("T."),))
    assert any(
        "does not mention the target language" in warning
        for warning in setup_warnings(without_language)
    )

    with_placeholder = make_setup_for_warnings(
        "English",
        (warning_test_pass("Translate into {target_language}."),),
    )
    assert setup_warnings(with_placeholder) == ()

    named = make_setup_for_warnings(
        "English",
        (warning_test_pass("Translate into English."),),
    )
    assert setup_warnings(named) == ()

    glossary_pass = make_setup_for_warnings(
        "English",
        (
            replace(
                warning_test_pass(""),
                operation=UpdateGlossaryOperation("glossary.json"),
            ),
        ),
    )
    assert setup_warnings(glossary_pass) == ()


def test_setup_warnings_report_glossary_script_mismatches() -> None:
    mismatched = make_setup_for_warnings(
        "English",
        glossary_entries=(
            GlossaryEntry(
                "南京", SuppliedGlossaryText("南京"), MissingGlossaryText(), "other"
            ),
        ),
    )
    warnings = setup_warnings(mismatched)
    assert len(warnings) == 1
    assert "glossary entry" in warnings[0]
    assert "another target language" in warnings[0]

    matched = make_setup_for_warnings(
        "English",
        glossary_entries=(
            GlossaryEntry(
                "南京", SuppliedGlossaryText("Nanjing"), MissingGlossaryText(), "other"
            ),
        ),
    )
    assert setup_warnings(matched) == ()

    unknown = make_setup_for_warnings(
        "Zorblaxian",
        glossary_entries=(
            GlossaryEntry(
                "南京", SuppliedGlossaryText("南京"), MissingGlossaryText(), "other"
            ),
        ),
    )
    assert all("glossary entry" not in warning for warning in setup_warnings(unknown))

    untranslated_entry = make_setup_for_warnings(
        "English",
        glossary_entries=(
            GlossaryEntry(
                "南京", MissingGlossaryText(), MissingGlossaryText(), "other"
            ),
        ),
    )
    assert setup_warnings(untranslated_entry) == ()


def write_prompt_file(directory: Path, name: str, text: str) -> str:
    (directory / name).write_text(text, encoding="utf-8")
    return name


def test_prompt_override_inline_wins_over_colliding_file(tmp_path: Path) -> None:
    write_prompt_file(tmp_path, "accuracy", "FILE TEXT")
    result = document_prompt_overrides(
        str(tmp_path / "cfg.toml"), {"accuracy": " INLINE "}
    ).run()
    assert isinstance(result, Ok)
    assert result.value["accuracy"] == PromptSectionOverride("INLINE", "global-inline")


def test_prompt_override_file_is_read_once_and_stripped(tmp_path: Path) -> None:
    write_prompt_file(tmp_path, "fluency.txt", "  FILE TEXT\n")
    result = document_prompt_overrides(
        str(tmp_path / "cfg.toml"),
        {"fluency": {"file": "fluency.txt"}},
    ).run()
    assert isinstance(result, Ok)
    assert result.value["fluency"] == PromptSectionOverride("FILE TEXT", "global-file")


def test_prompt_override_missing_or_empty_file_fails(tmp_path: Path) -> None:
    missing = document_prompt_overrides(
        str(tmp_path / "cfg.toml"), {"style": {"file": "absent.txt"}}
    ).run()
    assert isinstance(missing, Err)

    write_prompt_file(tmp_path, "empty.txt", "")
    empty = document_prompt_overrides(
        str(tmp_path / "cfg.toml"), {"style": {"file": "empty.txt"}}
    ).run()
    assert isinstance(empty, Err)
    assert "prompt file is empty" in describe(empty.error)

    write_prompt_file(tmp_path, "blank.txt", "  \n\t")
    blank = document_prompt_overrides(
        str(tmp_path / "cfg.toml"), {"style": {"file": "blank.txt"}}
    ).run()
    assert isinstance(blank, Err)
    assert "prompt file is empty" in describe(blank.error)


def test_prompt_override_shapes_are_validated() -> None:
    invalid_tables: tuple[tuple[dict[str, object], str], ...] = (
        ({"nope": "x"}, "unknown prompt section(s): nope"),
        ({"accuracy": 3}, "must be inline text or a table"),
        ({"accuracy": "   "}, 'must be empty ("") to remove a section'),
        ({"accuracy": {"file": "f.txt", "extra": 1}}, "exactly one key, file"),
        ({"accuracy": {}}, "exactly one key, file"),
        ({"accuracy": {"file": ""}}, "file must be a non-empty path string"),
        ({"accuracy": {"file": 3}}, "file must be a non-empty path string"),
    )
    for table, fragment in invalid_tables:
        result = document_prompt_overrides("f", table).run()
        assert isinstance(result, Err), table
        assert fragment in describe(result.error)


def test_prompt_override_empty_inline_removal_is_kept() -> None:
    result = document_prompt_overrides(
        "f", {"style": "", "accuracy": "New text."}
    ).run()
    assert isinstance(result, Ok)
    assert result.value["style"] == PromptSectionOverride("", "global-inline")
    assert result.value["accuracy"].text == "New text."


def test_resolve_passes_carries_global_prompts_with_origins() -> None:
    document = ok_document(
        {
            "target_language": "English",
            "pass": {"p": {"instruction": "i"}},
            "prompts": {"accuracy": "FROM CONFIG", "fluency": "CONFIG FLUENCY"},
        }
    )
    result = resolve_passes("config.toml", document).run()
    assert isinstance(result, Ok)
    global_prompts = result.value.global_prompts
    assert global_prompts["accuracy"].text == "FROM CONFIG"
    assert global_prompts["accuracy"].origin == "global-inline"
    assert global_prompts["fluency"].text == "CONFIG FLUENCY"


def test_per_pass_prompts_error_on_custom_and_glossary_passes() -> None:
    override: Mapping[PromptSectionName, PromptSectionOverride] = MappingProxyType(
        {"style": PromptSectionOverride("S", "pass-inline")}
    )
    custom = pass_draft_from(
        "f", "p", {}, CustomInstruction("instruction"), "translate", prompts=override
    )
    assert isinstance(custom, Err)
    assert "per-pass prompt overrides apply only to" in describe(custom.error)

    dedicated = pass_draft_from(
        "f",
        "p",
        {"mode": "update_glossary"},
        BuiltInInstruction(),
        "update_glossary",
        prompts=override,
    )
    assert isinstance(dedicated, Err)


def render_finalized(
    draft: PassDraft,
) -> tuple[PassDefinition, tuple[str, ...]]:
    result = finalize_pass_draft(
        draft,
        Config("u", "k", "m", 1.0, 100, {}),
        parse_source_language("Chinese"),
        {},
        StylePolicy(),
        OutputPolicy(),
        InheritedParagraphs(),
    )
    assert isinstance(result, Ok)
    return result.value[0], result.value[1]


def test_per_pass_prompts_override_sections_and_keep_unrelated_globals() -> None:
    draft = PassDraft(
        name="p",
        mode="translate",
        instruction=BuiltInInstruction(),
        parameters={},
        target=parse_target_language("English"),
        prompts=MappingProxyType(
            {
                "accuracy": PromptSectionOverride("PASS ACCURACY.", "pass-inline"),
                "style": PromptSectionOverride("", "pass-inline"),
            }
        ),
    )
    finalized, _ = render_finalized(draft)
    assert "PASS ACCURACY." in finalized.instruction
    assert ACCURACY_SECTION_TEXT not in finalized.instruction
    assert finalized.prompt_section_origins["accuracy"] == "pass-inline"
    assert "style" not in finalized.prompt_omitted_sections
    assert REGISTER_FIDELITY_GUIDANCE_TEXTS["preserve"] in finalized.instruction


def test_global_prompts_replace_sections_in_rendered_passes() -> None:
    draft = PassDraft(
        name="p",
        mode="translate",
        instruction=BuiltInInstruction(),
        parameters={},
        target=parse_target_language("English"),
    )
    result = finalize_pass_draft(
        draft,
        Config("u", "k", "m", 1.0, 100, {}),
        parse_source_language("Chinese"),
        MappingProxyType(
            {
                "context_handling": PromptSectionOverride(
                    "GLOBAL CONTEXT.", "global-inline"
                )
            }
        ),
        StylePolicy(),
        OutputPolicy(),
        InheritedParagraphs(),
    )
    assert isinstance(result, Ok)
    finalized, _ = result.value
    assert "GLOBAL CONTEXT." in finalized.instruction
    assert CONTEXT_HANDLING_SECTION_TEXT not in finalized.instruction
    assert finalized.prompt_section_origins["context_handling"] == "global-inline"


def test_empty_override_on_empty_static_section_warns_as_no_op() -> None:
    style_only = PassDraft(
        name="p",
        mode="translate",
        instruction=BuiltInInstruction(),
        parameters={},
        target=parse_target_language("English"),
        prompts=MappingProxyType({"style": PromptSectionOverride("", "pass-inline")}),
    )
    _, warnings = render_finalized(style_only)
    assert len(warnings) == 1
    assert "pass [p]" in warnings[0]
    assert "style" in warnings[0]
    assert "removes nothing" in warnings[0]

    accuracy_only = PassDraft(
        name="p",
        mode="translate",
        instruction=BuiltInInstruction(),
        parameters={},
        target=parse_target_language("English"),
        prompts=MappingProxyType(
            {"accuracy": PromptSectionOverride("", "pass-inline")}
        ),
    )
    finalized, warnings = render_finalized(accuracy_only)
    assert warnings == ()
    assert ACCURACY_SECTION_TEXT not in finalized.instruction


def test_global_prompts_warn_once_per_affected_custom_pass() -> None:
    custom = PassDraft(
        name="custom",
        mode="translate",
        instruction=CustomInstruction("Translate."),
        parameters={},
        target=parse_target_language("English"),
    )
    result = finalize_pass_draft(
        custom,
        Config("u", "k", "m", 1.0, 100, {}),
        parse_source_language("auto"),
        MappingProxyType(
            {"accuracy": PromptSectionOverride("REPLACED.", "global-inline")}
        ),
        StylePolicy(),
        OutputPolicy(),
        InheritedParagraphs(),
    )
    assert isinstance(result, Ok)
    finalized, warnings = result.value
    assert finalized.instruction == "Translate."
    assert len(warnings) == 1
    assert "pass [custom]" in warnings[0]
    assert "accuracy" in warnings[0]

    glossary = PassDraft(
        name="g",
        mode="update_glossary",
        instruction=BuiltInInstruction(),
        parameters={},
        target=parse_target_language("English"),
    )
    result = finalize_pass_draft(
        glossary,
        Config("u", "k", "m", 1.0, 100, {}),
        parse_source_language("auto"),
        MappingProxyType(
            {"accuracy": PromptSectionOverride("REPLACED.", "global-inline")}
        ),
        StylePolicy(),
        OutputPolicy(),
        InheritedParagraphs(),
        ("glossary.json",),
    )
    assert isinstance(result, Ok)
    assert result.value[1] == ()


def test_setup_report_includes_config_warnings() -> None:
    setup = make_setup_for_warnings("English", (warning_test_pass("i"),))
    assert "something odd happened" not in setup_warnings(setup)
    warned = replace(setup, config_warnings=("something odd happened",))
    assert "something odd happened" in setup_warnings(warned)


def test_parse_style_table_applies_present_keys_onto_the_base() -> None:
    assert parse_style_table("f", {}, "[style]", StylePolicy()) == Ok(StylePolicy())
    parsed = parse_style_table(
        "f",
        {"formality": "formal", "honorifics": "titles", "register_fidelity": "soften"},
        "[style]",
        StylePolicy(),
    )
    assert isinstance(parsed, Ok)
    assert parsed.value == StylePolicy(
        formality="formal", honorifics="titles", register_fidelity="soften"
    )
    preserved = parse_style_table(
        "f",
        {
            "formality": "preserve",
            "honorifics": "keep",
            "register_fidelity": "preserve",
        },
        "[style]",
        StylePolicy(),
    )
    assert isinstance(preserved, Ok)
    assert preserved.value == StylePolicy(
        formality="preserve", honorifics="keep", register_fidelity="preserve"
    )
    partial_style = parse_style_table(
        "f", {"honorifics": "drop"}, "[style]", StylePolicy(formality="formal")
    )
    assert isinstance(partial_style, Ok)
    assert partial_style.value == StylePolicy(formality="formal", honorifics="drop")
    for table, fragment in (
        ("not a table", "[style] must be a table"),
        ({"unknown": "formal"}, "unknown style key(s): unknown"),
        ({"formality": "casual"}, "formality must be one of"),
        ({"honorifics": 3}, "honorifics must be one of"),
        (
            {"register_fidelity": "destroy"},
            "register_fidelity must be one of",
        ),
    ):
        result = parse_style_table("f", table, "[style]", StylePolicy())
        assert isinstance(result, Err), table
        assert fragment in describe(result.error)


def test_pass_style_errors_outside_rendered_text_passes() -> None:
    custom = pass_style_patch(
        "f",
        "p",
        {"style": {"formality": "formal"}},
        CustomInstruction("inst"),
        "translate",
        StylePolicy(),
    )
    assert isinstance(custom, Err)
    assert "per-pass style applies only to" in describe(custom.error)

    analysis = pass_style_patch(
        "f", "p", {"style": {}}, BuiltInInstruction(), "analysis", StylePolicy()
    )
    assert isinstance(analysis, Err)

    glossary = pass_style_patch(
        "f",
        "p",
        {"style": {"formality": "formal"}},
        BuiltInInstruction(),
        "update_glossary",
        StylePolicy(),
    )
    assert isinstance(glossary, Err)

    rendered = pass_style_patch(
        "f",
        "p",
        {"style": {"formality": "formal"}},
        BuiltInInstruction(),
        "translate",
        StylePolicy(),
    )
    assert isinstance(rendered, Ok)
    assert rendered.value == StylePolicy(formality="formal")

    omitted = pass_style_patch(
        "f",
        "p",
        {},
        BuiltInInstruction(),
        "translate",
        StylePolicy(formality="informal"),
    )
    assert isinstance(omitted, Ok)
    assert omitted.value == StylePolicy(formality="informal")

    custom_omitted = pass_style_patch(
        "f",
        "p",
        {},
        CustomInstruction("inst"),
        "translate",
        StylePolicy(formality="informal"),
    )
    assert isinstance(custom_omitted, Ok)
    assert custom_omitted.value == StylePolicy()


def test_document_glossary_requires_a_config_file_path() -> None:
    result = parse_glossary_paths("", ["terms.tsv"])
    assert isinstance(result, Err)
    assert "glossary configured in a config document without a file path" in describe(
        result.error
    )


def test_document_glossary_rejects_invalid_paths() -> None:
    result = parse_glossary_paths("f", "terms.tsv")
    assert isinstance(result, Err)
    assert "f: glossary must be a list of file paths" in describe(result.error)


def test_style_precedence_defaults_user_selected_per_pass() -> None:
    user_style = document_style_policy("user", {"formality": "formal"})
    assert isinstance(user_style, Ok)
    selected_style = parse_style_table(
        "selected",
        {"formality": "informal", "honorifics": "drop"},
        "[style]",
        user_style.value,
    )
    assert isinstance(selected_style, Ok)
    per_pass = parse_style_table(
        "selected",
        {"register_fidelity": "soften"},
        "[pass.p]: [pass.style]",
        selected_style.value,
    )
    assert isinstance(per_pass, Ok)
    assert per_pass.value == StylePolicy(
        formality="informal", honorifics="drop", register_fidelity="soften"
    )


def test_style_policy_flows_into_finalized_passes() -> None:
    draft = PassDraft(
        name="p",
        mode="translate",
        instruction=BuiltInInstruction(),
        parameters={},
        target=parse_target_language("English"),
        style=StylePolicy(formality="formal"),
    )
    result = finalize_pass_draft(
        draft,
        Config("u", "k", "m", 1.0, 100, {}),
        parse_source_language("auto"),
        {},
        StylePolicy(),
        OutputPolicy(),
        InheritedParagraphs(),
    )
    assert isinstance(result, Ok)
    finalized = result.value[0]
    assert finalized.style == StylePolicy(formality="formal")
    assert "Write the translation in a formal register." in finalized.instruction


def test_global_style_warns_when_unused_by_roles() -> None:
    custom = PassDraft(
        name="custom",
        mode="translate",
        instruction=CustomInstruction("Translate."),
        parameters={},
        target=parse_target_language("English"),
    )
    result = finalize_pass_draft(
        custom,
        Config("u", "k", "m", 1.0, 100, {}),
        parse_source_language("auto"),
        {},
        StylePolicy(formality="informal"),
        OutputPolicy(),
        InheritedParagraphs(),
    )
    assert isinstance(result, Ok)
    _, warnings = result.value
    assert len(warnings) == 1
    assert "style settings do not apply" in warnings[0]
    assert "custom" in warnings[0]

    rendered = PassDraft(
        name="p",
        mode="translate",
        instruction=BuiltInInstruction(),
        parameters={},
        target=parse_target_language("English"),
    )
    result = finalize_pass_draft(
        rendered,
        Config("u", "k", "m", 1.0, 100, {}),
        parse_source_language("auto"),
        {},
        StylePolicy(),
        OutputPolicy(),
        InheritedParagraphs(),
    )
    assert isinstance(result, Ok)
    assert result.value[1] == ()


def test_honorifics_warns_for_unsupported_sources() -> None:
    draft = PassDraft(
        name="p",
        mode="translate",
        instruction=BuiltInInstruction(),
        parameters={},
        target=parse_target_language("English"),
        style=StylePolicy(honorifics="titles"),
    )
    result = finalize_pass_draft(
        draft,
        Config("u", "k", "m", 1.0, 100, {}),
        parse_source_language("Chinese"),
        {},
        StylePolicy(),
        OutputPolicy(),
        InheritedParagraphs(),
    )
    assert isinstance(result, Ok)
    _, warnings = result.value
    assert len(warnings) == 1
    assert "honorifics" in warnings[0]
    assert "Japanese or Korean" in warnings[0]

    japanese = PassDraft(
        name="p",
        mode="translate",
        instruction=BuiltInInstruction(),
        parameters={},
        target=parse_target_language("English"),
        style=StylePolicy(honorifics="titles"),
    )
    result = finalize_pass_draft(
        japanese,
        Config("u", "k", "m", 1.0, 100, {}),
        parse_source_language("Japanese"),
        {},
        StylePolicy(),
        OutputPolicy(),
        InheritedParagraphs(),
    )
    assert isinstance(result, Ok)
    assert result.value[1] == ()


def test_parse_output_table_applies_present_keys_onto_the_base() -> None:
    assert parse_output_table("f", {}, "[output]", OutputPolicy()) == Ok(OutputPolicy())
    parsed = parse_output_table(
        "f",
        {"paragraphs": "approximate", "maximum_characters": 300},
        "[output]",
        OutputPolicy(),
    )
    assert isinstance(parsed, Ok)
    assert parsed.value == OutputPolicy(
        paragraphs="approximate", maximum_characters=CharacterLimit(300)
    )
    exact = parse_output_table("f", {"paragraphs": "exact"}, "[output]", OutputPolicy())
    assert isinstance(exact, Ok)
    assert exact.value == OutputPolicy(paragraphs="exact")
    layered = parse_output_table(
        "f",
        {"maximum_characters": 40},
        "[pass.p]: [pass.output]",
        OutputPolicy(paragraphs="approximate"),
    )
    assert isinstance(layered, Ok)
    assert layered.value == OutputPolicy(
        paragraphs="approximate", maximum_characters=CharacterLimit(40)
    )
    for table, fragment in (
        ("nope", "[output] must be a table"),
        ({"unknown": 1}, "unknown output key(s): unknown"),
        ({"paragraphs": None}, 'paragraphs must be "exact" or "approximate"'),
        ({"paragraphs": "loose"}, 'paragraphs must be "exact" or "approximate"'),
        (
            {"maximum_characters": None},
            "maximum_characters must be a positive integer",
        ),
        ({"maximum_characters": True}, "maximum_characters must be a positive integer"),
        ({"maximum_characters": 0}, "maximum_characters must be a positive integer"),
        ({"maximum_characters": -2}, "maximum_characters must be a positive integer"),
        ({"maximum_characters": 2.5}, "maximum_characters must be a positive integer"),
        (
            {"maximum_characters": "300"},
            "maximum_characters must be a positive integer",
        ),
    ):
        result = parse_output_table("f", table, "[output]", OutputPolicy())
        assert isinstance(result, Err), table
        assert fragment in describe(result.error)


def test_pass_output_errors_outside_rendered_text_passes() -> None:
    custom = pass_output_patch(
        "f", "p", {"output": {}}, CustomInstruction("inst"), "translate", OutputPolicy()
    )
    assert isinstance(custom, Err)
    assert "per-pass output applies only to" in describe(custom.error)

    analysis = pass_output_patch(
        "f", "p", {"output": {}}, BuiltInInstruction(), "analysis", OutputPolicy()
    )
    assert isinstance(analysis, Err)

    rendered = pass_output_patch(
        "f",
        "p",
        {"output": {"maximum_characters": 40}},
        BuiltInInstruction(),
        "translate",
        OutputPolicy(),
    )
    assert isinstance(rendered, Ok)
    assert rendered.value == OutputPolicy(maximum_characters=CharacterLimit(40))

    omitted = pass_output_patch(
        "f",
        "p",
        {},
        BuiltInInstruction(),
        "translate",
        OutputPolicy(paragraphs="approximate"),
    )
    assert isinstance(omitted, Ok)
    assert omitted.value == OutputPolicy(paragraphs="approximate")

    custom_omitted = pass_output_patch(
        "f",
        "p",
        {},
        CustomInstruction("inst"),
        "translate",
        OutputPolicy(paragraphs="approximate"),
    )
    assert isinstance(custom_omitted, Ok)
    assert custom_omitted.value == OutputPolicy()


def test_parse_glossary_entry_type_names_the_offending_value() -> None:
    ok = parse_glossary_entry_type("character")
    assert isinstance(ok, Ok)
    assert ok.value == "character"

    bad = parse_glossary_entry_type("vehicle")
    assert isinstance(bad, Err)
    message = describe(bad.error)
    assert "'vehicle'" in message
    assert "character, place, other" in message


def test_resolved_paragraph_tolerance_matrix() -> None:
    exact = OutputPolicy()
    approximate = OutputPolicy(paragraphs="approximate")
    inherited = InheritedParagraphs()
    assert resolved_paragraph_tolerance(inherited, inherited, exact) == (
        ParagraphToleranceDisabled()
    )
    assert resolved_paragraph_tolerance(inherited, inherited, approximate) == (
        ParagraphToleranceWithin(1)
    )
    assert resolved_paragraph_tolerance(
        ExplicitParagraphs(True), inherited, approximate
    ) == ParagraphToleranceWithin(0)
    assert resolved_paragraph_tolerance(
        inherited, ExplicitParagraphs(True), approximate
    ) == ParagraphToleranceWithin(0)
    assert resolved_paragraph_tolerance(
        ExplicitParagraphs(ExplicitParagraphCount(2)), inherited, exact
    ) == ParagraphToleranceWithin(2)
    assert (
        resolved_paragraph_tolerance(ExplicitParagraphs(False), inherited, approximate)
        == ParagraphToleranceDisabled()
    )
    assert resolved_paragraph_tolerance(
        ExplicitParagraphs(ExplicitParagraphCount(2)),
        ExplicitParagraphs(True),
        approximate,
    ) == ParagraphToleranceWithin(2)


def test_explicit_ensure_paragraphs_wins_over_approximate_output() -> None:
    draft = PassDraft(
        name="p",
        mode="translate",
        instruction=BuiltInInstruction(),
        parameters={},
        target=parse_target_language("English"),
        output=OutputPolicy(paragraphs="approximate"),
        ensure_paragraphs=ExplicitParagraphs(True),
    )
    result = finalize_pass_draft(
        draft,
        Config("u", "k", "m", 1.0, 100, {}),
        parse_source_language("auto"),
        {},
        StylePolicy(),
        OutputPolicy(),
        InheritedParagraphs(),
    )
    assert isinstance(result, Ok)
    finalized = result.value[0]
    assert finalized.paragraph_tolerance == ParagraphToleranceWithin(0)
    assert finalized.output.paragraphs == "exact"
    assert EXACT_PARAGRAPH_RULE_TEXT in finalized.instruction


def test_approximate_output_renders_tolerance_one_and_salt_changes() -> None:
    relaxed = PassDraft(
        name="p",
        mode="translate",
        instruction=BuiltInInstruction(),
        parameters={},
        target=parse_target_language("English"),
        output=OutputPolicy(paragraphs="approximate"),
    )
    result = finalize_pass_draft(
        relaxed,
        Config("u", "k", "m", 1.0, 100, {}),
        parse_source_language("auto"),
        {},
        StylePolicy(),
        OutputPolicy(),
        InheritedParagraphs(),
    )
    assert isinstance(result, Ok)
    finalized = result.value[0]
    assert finalized.paragraph_tolerance == ParagraphToleranceWithin(1)
    assert APPROXIMATE_PARAGRAPH_RULE_TEXT in finalized.instruction
    assert EXACT_PARAGRAPH_RULE_TEXT not in finalized.instruction
    strict = pass_salt(finalized)
    looser = pass_salt(
        replace(finalized, paragraph_tolerance=ParagraphToleranceWithin(2))
    )
    assert strict != looser


def test_maximum_characters_renders_and_salts() -> None:
    limited = PassDraft(
        name="p",
        mode="translate",
        instruction=BuiltInInstruction(),
        parameters={},
        target=parse_target_language("English"),
        output=OutputPolicy(maximum_characters=CharacterLimit(40)),
    )
    result = finalize_pass_draft(
        limited,
        Config("u", "k", "m", 1.0, 100, {}),
        parse_source_language("auto"),
        {},
        StylePolicy(),
        OutputPolicy(),
        InheritedParagraphs(),
    )
    assert isinstance(result, Ok)
    finalized = result.value[0]
    assert "Keep each output paragraph to at most 40 characters." in (
        finalized.instruction
    )
    assert finalized.output.maximum_characters == CharacterLimit(40)
    assert pass_salt(finalized) != pass_salt(
        replace(finalized, output=OutputPolicy(maximum_characters=CharacterLimit(100)))
    )
    assert output_policy_salt_component(finalized) != ""
    custom_result = finalize_pass_draft(
        PassDraft(
            name="custom",
            mode="translate",
            instruction=CustomInstruction("T."),
            parameters={},
            target=parse_target_language("English"),
        ),
        Config("u", "k", "m", 1.0, 100, {}),
        parse_source_language("auto"),
        {},
        StylePolicy(),
        OutputPolicy(),
        InheritedParagraphs(),
    )
    assert isinstance(custom_result, Ok)
    assert output_policy_salt_component(custom_result.value[0]) == ""


def test_global_output_warns_when_unused() -> None:
    custom = PassDraft(
        name="custom",
        mode="translate",
        instruction=CustomInstruction("Translate."),
        parameters={},
        target=parse_target_language("English"),
    )
    result = finalize_pass_draft(
        custom,
        Config("u", "k", "m", 1.0, 100, {}),
        parse_source_language("auto"),
        {},
        StylePolicy(),
        OutputPolicy(paragraphs="approximate"),
        InheritedParagraphs(),
    )
    assert isinstance(result, Ok)
    _, warnings = result.value
    assert any("global output settings do not apply" in warning for warning in warnings)


def test_analysis_pass_without_instruction_loads_and_renders_analyser(
    tmp_path: Path,
) -> None:
    config_path = tmp_path / "analysis.toml"
    config_path.write_text(
        'target_language = "English"\n'
        "\n[api]\n"
        'base_url = "http://endpoint.test/v1"\n'
        'api_key = "secret-key"\n'
        'model = "m"\n'
        "\n[pass.prepare]\n"
        'mode = "analysis"\n'
    )
    arguments = Arguments(
        command=TranslateCommand(dry_run=False),
        default_glossary="",
        config=ExplicitConfigPath(str(config_path)),
    )
    result = load_setup(arguments, {}).run()
    assert isinstance(result, Ok)
    prepared = result.value.passes[0]
    assert prepared.prompt_role == "analyser"
    assert prepared.instruction.startswith(
        "You are the preparation stage of a fiction translation pipeline."
    )
