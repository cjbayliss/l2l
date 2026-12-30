# SPDX-License-Identifier: CC0-1.0

from __future__ import annotations

from dataclasses import replace
from types import MappingProxyType
from typing import Final

import pytest

from l2l.config.resolution import (
    finalize_pass_draft,
    finalize_passes,
    selected_pass_roles,
)
from l2l.glossary import MAXIMUM_GLOSSARY_ENTRIES
from l2l.languages import (
    parse_source_language,
    parse_target_language,
    target_language_scripts,
)
from l2l.monads import Ok
from l2l.prompts import (
    ANALYSER_HEADINGS,
    ANALYSER_OPENING_LINE,
    ANALYSER_OUTPUT_RULES_TEXT,
    ANALYSER_ROLE_TEXT,
    ANALYSER_WORD_LIMIT,
    APPROXIMATE_PARAGRAPH_RULE_TEXT,
    ASCII_FIX_INSTRUCTION_TEXT,
    CHINESE_SOURCE_GUIDANCE_TEXT,
    EXACT_PARAGRAPH_RULE_TEXT,
    FLUENCY_SECTION_TEXT,
    GENERIC_SOURCE_GUIDANCE_TEXT,
    GLOSSARY_ENTRY_LIMIT_RULE_TEXT,
    GLOSSARY_EXTRACTION_INSTRUCTION_TEXT,
    HONORIFICS_GUIDANCE_TEXTS,
    JAPANESE_SOURCE_GUIDANCE_TEXT,
    MIXED_SOURCE_GUIDANCE_TEXT,
    PROMPT_SECTION_NAMES,
    REGISTER_FIDELITY_GUIDANCE_TEXTS,
    REVIEWER_SECTIONS,
    TRANSLATOR_SECTIONS,
    CharacterLimit,
    OutputPolicy,
    PassPromptRequest,
    PromptSections,
    StylePolicy,
    formality_guidance_text,
    glossary_extraction_instruction_with,
    glossary_rendering_guidance_text,
    honorifics_guidance_text,
    instruction_with_parsed_languages,
    paragraph_rule_text,
    render_pass_prompt,
    source_preset_guidance_text,
    target_region_guidance_text,
    target_scripts_guidance_text,
)
from l2l.settings import (
    BuiltInInstruction,
    Config,
    CustomInstruction,
    InheritedParagraphs,
    PassDraft,
    PassMode,
    build_settings,
)
from l2l.text import dominant_script

FINALIZE_CONFIG: Final = Config("u", "k", "m", 1.0, 100, {})


def translator_request(
    source_language: str = "Chinese", target_language: str = "English"
) -> PassPromptRequest:
    return PassPromptRequest(
        role="translator",
        source_language=parse_source_language(source_language),
        target_language=parse_target_language(target_language),
    )


def reviewer_request(
    source_language: str = "Chinese", target_language: str = "English"
) -> PassPromptRequest:
    return PassPromptRequest(
        role="reviewer",
        source_language=parse_source_language(source_language),
        target_language=parse_target_language(target_language),
    )


def analyser_request(
    source_language: str = "Chinese", target_language: str = "English"
) -> PassPromptRequest:
    return PassPromptRequest(
        role="analyser",
        source_language=parse_source_language(source_language),
        target_language=parse_target_language(target_language),
        output_policy=OutputPolicy(),
    )


def test_translator_prompt_renders_every_built_in_section() -> None:
    rendered = render_pass_prompt(translator_request())
    assert rendered.role == "translator"
    assert rendered.included_sections == PROMPT_SECTION_NAMES
    assert rendered.omitted_sections == ()
    assert all(
        rendered.section_origins[name] == "built-in" for name in PROMPT_SECTION_NAMES
    )
    for section_text in TRANSLATOR_SECTIONS.values():
        if not section_text:
            continue
        assert (
            instruction_with_parsed_languages(
                section_text,
                parse_source_language("Chinese"),
                parse_target_language("English"),
            )
            in rendered.instruction
        )


def test_reviewer_prompt_uses_reviewer_sections_and_generated_guidance() -> None:
    rendered = render_pass_prompt(reviewer_request("Japanese"))
    assert rendered.role == "reviewer"
    assert rendered.instruction.startswith(REVIEWER_SECTIONS["role"])
    assert REVIEWER_SECTIONS["task"] in rendered.instruction
    assert REVIEWER_SECTIONS["output_rules"] in rendered.instruction
    assert JAPANESE_SOURCE_GUIDANCE_TEXT in rendered.instruction
    assert CHINESE_SOURCE_GUIDANCE_TEXT not in rendered.instruction


def test_analyser_prompt_defines_the_brief_contract() -> None:
    rendered = render_pass_prompt(analyser_request())
    assert rendered.role == "analyser"
    assert ANALYSER_OPENING_LINE in rendered.instruction
    assert ANALYSER_OUTPUT_RULES_TEXT in rendered.instruction
    assert all(heading in rendered.instruction for heading in ANALYSER_HEADINGS)
    assert f"under {ANALYSER_WORD_LIMIT} words" in rendered.instruction


def test_dedicated_template_instructions_use_the_shared_constants() -> None:
    settings = build_settings()
    assert settings.glossary_extraction_instruction == (
        GLOSSARY_EXTRACTION_INSTRUCTION_TEXT
    )
    assert settings.ascii_fix_instruction == ASCII_FIX_INSTRUCTION_TEXT


def test_glossary_rendering_guidance_follows_source_and_target_scripts() -> None:
    def guidance(text: str, target_language: str) -> str:
        return glossary_rendering_guidance_text(
            dominant_script(text),
            target_language_scripts(parse_target_language(target_language)),
        )

    assert guidance("你好南京大观园。", "French") != ""
    assert guidance("你好南京大观园。", "Chinese") == ""
    assert guidance("你好南京大观园。", "Japanese") == ""
    assert guidance("Hello, Nanjing.", "French") == ""
    assert guidance("你好南京大观园。", "Russian") == ""


def test_pinyin_guidance_leaves_translatable_names_unromanized() -> None:
    guidance_text = glossary_rendering_guidance_text(
        dominant_script("你好南京大观园。"),
        target_language_scripts(parse_target_language("French")),
    )
    assert "translated" in guidance_text
    assert "romanized" in guidance_text


def test_glossary_extraction_instruction_joins_script_guidance() -> None:
    settings = build_settings()
    rendered = glossary_extraction_instruction_with(
        settings.glossary_extraction_instruction,
        "你好南京大观园。",
        parse_target_language("French"),
    )
    assert rendered.startswith(settings.glossary_extraction_instruction)
    assert rendered != settings.glossary_extraction_instruction
    assert glossary_extraction_instruction_with(
        settings.glossary_extraction_instruction,
        "Hello, Nanjing.",
        parse_target_language("French"),
    ) == "\n".join(
        (settings.glossary_extraction_instruction, GLOSSARY_ENTRY_LIMIT_RULE_TEXT)
    )


def test_glossary_extraction_instruction_bounds_entry_count() -> None:
    settings = build_settings()
    rendered = glossary_extraction_instruction_with(
        settings.glossary_extraction_instruction,
        "你好南京大观园。",
        parse_target_language("English"),
    )
    assert f"at most {MAXIMUM_GLOSSARY_ENTRIES} entries" in rendered
    assert "Technique names" in rendered


def test_rendered_instruction_has_no_padding_or_blank_gaps() -> None:
    rendered = render_pass_prompt(translator_request())
    assert not rendered.instruction.startswith("\n")
    assert not rendered.instruction.endswith("\n")
    assert "\n\n\n" not in rendered.instruction


def test_unknown_braces_are_left_untouched() -> None:
    substituted = instruction_with_parsed_languages(
        "Keep {like: this} and {target_language}.",
        parse_source_language("auto"),
        parse_target_language("English"),
    )
    assert substituted == "Keep {like: this} and English."


def test_effective_per_pass_target_language_appears_in_the_built_in() -> None:
    rendered = render_pass_prompt(translator_request(target_language="British English"))
    assert "Translate from Chinese into British English." in rendered.instruction


def test_paragraph_rule_is_generated_not_static() -> None:
    exact = render_pass_prompt(translator_request())
    assert paragraph_rule_text(True) in exact.instruction
    assert paragraph_rule_text(False) not in exact.instruction
    approximate = render_pass_prompt(
        PassPromptRequest(
            role="translator",
            source_language=parse_source_language("Chinese"),
            target_language=parse_target_language("English"),
            output_policy=OutputPolicy(paragraphs="approximate"),
        )
    )
    assert paragraph_rule_text(False) in approximate.instruction
    assert paragraph_rule_text(True) not in approximate.instruction
    analyser = render_pass_prompt(
        PassPromptRequest(
            role="analyser",
            source_language=parse_source_language("Chinese"),
            target_language=parse_target_language("English"),
            output_policy=OutputPolicy(),
        )
    )
    assert paragraph_rule_text(True) not in analyser.instruction
    assert paragraph_rule_text(False) not in analyser.instruction


def custom_draft() -> PassDraft:
    return PassDraft(
        name="translate",
        mode="translate",
        instruction=CustomInstruction("Translate to {target_language}."),
        parameters={},
        target=parse_target_language("English"),
    )


def omitted_draft(mode: PassMode) -> PassDraft:
    return PassDraft(
        name=mode,
        mode=mode,
        instruction=BuiltInInstruction(),
        parameters={},
        target=parse_target_language("English"),
    )


def test_selected_pass_roles_across_modes() -> None:
    drafts = (
        PassDraft(
            name="analyse",
            mode="analysis",
            instruction=CustomInstruction("Analyse."),
            parameters={},
            target=parse_target_language("English"),
        ),
        PassDraft(
            name="glossary",
            mode="update_glossary",
            instruction=BuiltInInstruction(),
            parameters={},
            target=parse_target_language("English"),
        ),
        PassDraft(
            name="first",
            mode="translate",
            instruction=BuiltInInstruction(),
            parameters={},
            target=parse_target_language("English"),
        ),
        PassDraft(
            name="second",
            mode="review",
            instruction=BuiltInInstruction(),
            parameters={},
            target=parse_target_language("English"),
        ),
        PassDraft(
            name="third",
            mode="translate",
            instruction=BuiltInInstruction(),
            parameters={},
            target=parse_target_language("English"),
        ),
    )
    assert selected_pass_roles(drafts) == (
        "analyser",
        "custom",
        "translator",
        "reviewer",
        "translator",
    )


def test_explicit_instruction_bytes_pass_through_unchanged() -> None:
    for draft, expected in (
        (custom_draft(), "Translate to {target_language}."),
        (
            PassDraft(
                name="translate",
                mode="translate",
                instruction=CustomInstruction("From file."),
                parameters={},
                target=parse_target_language("English"),
            ),
            "From file.",
        ),
    ):
        result = finalize_pass_draft(
            draft,
            FINALIZE_CONFIG,
            parse_source_language("auto"),
            {},
            StylePolicy(),
            OutputPolicy(),
            InheritedParagraphs(),
        )
        assert isinstance(result, Ok)
        assert result.value[0].instruction == expected
        assert result.value[0].prompt_role == "custom"


def test_update_glossary_omitted_instruction_stays_dedicated() -> None:
    result = finalize_pass_draft(
        omitted_draft("update_glossary"),
        FINALIZE_CONFIG,
        parse_source_language("auto"),
        {},
        StylePolicy(),
        OutputPolicy(),
        InheritedParagraphs(),
        ("glossary.json",),
    )
    assert isinstance(result, Ok)
    assert result.value[0].instruction == GLOSSARY_EXTRACTION_INSTRUCTION_TEXT
    assert result.value[0].prompt_role == "custom"


def test_omitted_text_pass_renders_built_in() -> None:
    result = finalize_pass_draft(
        omitted_draft("translate"),
        FINALIZE_CONFIG,
        parse_source_language("Chinese"),
        {},
        StylePolicy(),
        OutputPolicy(),
        InheritedParagraphs(),
    )
    assert isinstance(result, Ok)
    finalized = result.value[0]
    assert finalized.prompt_role == "translator"
    assert finalized.instruction == render_pass_prompt(translator_request()).instruction
    assert finalized.prompt_omitted_sections == ()
    assert finalized.prompt_section_origins["accuracy"] == "built-in"


def test_review_pass_renders_reviewer_and_later_translate_passes_stay_translator() -> (
    None
):
    finalized = finalize_passes(
        (
            omitted_draft("translate"),
            omitted_draft("review"),
            omitted_draft("translate"),
        ),
        FINALIZE_CONFIG,
        parse_source_language("auto"),
        {},
        StylePolicy(),
        OutputPolicy(),
        InheritedParagraphs(),
    )
    assert isinstance(finalized, Ok)
    roles = tuple(definition.prompt_role for definition in finalized.value.passes)
    assert roles == ("translator", "reviewer", "translator")


def test_analysis_without_instruction_renders_the_analyser() -> None:
    result = finalize_passes(
        (omitted_draft("analysis"),),
        FINALIZE_CONFIG,
        parse_source_language("auto"),
        {},
        StylePolicy(),
        OutputPolicy(),
        InheritedParagraphs(),
    )
    assert isinstance(result, Ok)
    finalized = result.value.passes[0]
    assert finalized.prompt_role == "analyser"
    assert finalized.instruction.startswith(ANALYSER_ROLE_TEXT)
    assert ANALYSER_OPENING_LINE in finalized.instruction


def test_finalize_passes_renders_every_omitted_text_pass() -> None:
    finalized = finalize_passes(
        (custom_draft(), omitted_draft("translate")),
        FINALIZE_CONFIG,
        parse_source_language("auto"),
        {},
        StylePolicy(),
        OutputPolicy(),
        InheritedParagraphs(),
    )
    assert isinstance(finalized, Ok)
    assert finalized.value.passes[0].instruction == "Translate to {target_language}."
    assert finalized.value.passes[1].prompt_role == "translator"


def test_incomplete_section_mappings_are_rejected() -> None:
    incomplete = dict.fromkeys(PROMPT_SECTION_NAMES[:-1], "")
    with pytest.raises(ValueError, match="prompt sections must cover exactly"):
        PromptSections(MappingProxyType(incomplete))


def test_target_region_guidance_known_bare_and_unknown_regions() -> None:
    labelled_regions = {
        region: target_region_guidance_text(parse_target_language(f"en-{region}"))
        for region in ("AU", "GB", "US")
    }
    assert all(labelled_regions.values())
    assert len(set(labelled_regions.values())) == len(labelled_regions)
    assert target_region_guidance_text(parse_target_language("en")) == ""
    assert target_region_guidance_text(parse_target_language("en-XX")) == ""
    assert target_region_guidance_text(parse_target_language("Zorblaxian")) == ""
    assert target_region_guidance_text(
        parse_target_language("en-AU")
    ) == target_region_guidance_text(parse_target_language("en_AU"))
    assert target_region_guidance_text(
        parse_target_language("en-AU")
    ) == target_region_guidance_text(parse_target_language("EN-AU"))


def test_target_scripts_guidance_only_for_known_scripts() -> None:
    english_guidance = target_scripts_guidance_text(parse_target_language("English"))
    japanese_guidance = target_scripts_guidance_text(parse_target_language("Japanese"))
    assert english_guidance
    assert japanese_guidance
    assert english_guidance != japanese_guidance
    assert target_scripts_guidance_text(parse_target_language("Zorblaxian")) == ""


def test_source_presets_by_base_language() -> None:
    assert (
        source_preset_guidance_text(parse_source_language("Chinese"))
        == CHINESE_SOURCE_GUIDANCE_TEXT
    )
    assert (
        source_preset_guidance_text(parse_source_language("zh-Hant"))
        == CHINESE_SOURCE_GUIDANCE_TEXT
    )
    assert (
        source_preset_guidance_text(parse_source_language("Japanese"))
        == JAPANESE_SOURCE_GUIDANCE_TEXT
    )
    assert (
        source_preset_guidance_text(parse_source_language("ja"))
        == JAPANESE_SOURCE_GUIDANCE_TEXT
    )
    assert (
        source_preset_guidance_text(parse_source_language("French"))
        == GENERIC_SOURCE_GUIDANCE_TEXT
    )
    assert source_preset_guidance_text(parse_source_language("Zorblaxian")) == ""
    assert source_preset_guidance_text(parse_source_language("auto")) == ""
    assert (
        source_preset_guidance_text(parse_source_language("mixed"))
        == MIXED_SOURCE_GUIDANCE_TEXT
    )
    assert "dominant language" in MIXED_SOURCE_GUIDANCE_TEXT
    assert "untranslated" not in MIXED_SOURCE_GUIDANCE_TEXT


def test_honorifics_guidance_only_for_japanese_and_korean() -> None:
    keep = StylePolicy()
    assert (
        honorifics_guidance_text(parse_source_language("Japanese"), keep)
        == HONORIFICS_GUIDANCE_TEXTS["keep"]
    )
    assert honorifics_guidance_text(parse_source_language("Korean"), keep) != ""
    assert honorifics_guidance_text(parse_source_language("Chinese"), keep) == ""
    assert honorifics_guidance_text(parse_source_language("auto"), keep) == ""
    drop = replace(keep, honorifics="drop")
    titles = replace(keep, honorifics="titles")
    assert (
        honorifics_guidance_text(parse_source_language("ja"), drop)
        == HONORIFICS_GUIDANCE_TEXTS["drop"]
    )
    assert (
        honorifics_guidance_text(parse_source_language("ja"), titles)
        == HONORIFICS_GUIDANCE_TEXTS["titles"]
    )


def test_formality_guidance_table_and_fallback() -> None:
    preserve = StylePolicy()
    assert formality_guidance_text(parse_target_language("Japanese"), preserve) == ""
    formal_guidance = {
        language: formality_guidance_text(
            parse_target_language(language), replace(preserve, formality="formal")
        )
        for language in ("ja", "fr", "de", "es", "en")
    }
    informal_guidance = {
        language: formality_guidance_text(
            parse_target_language(language), replace(preserve, formality="informal")
        )
        for language in ("ja", "fr", "de", "es", "ru")
    }
    assert all(formal_guidance.values())
    assert all(informal_guidance.values())
    assert len(set(formal_guidance.values())) == len(formal_guidance)
    assert len(set(informal_guidance.values())) == len(informal_guidance)
    unknown_formal = replace(preserve, formality="formal")
    assert (
        formality_guidance_text(parse_target_language("Zorblaxian"), unknown_formal)
        == formal_guidance["en"]
    )


def test_register_fidelity_fragments_never_contradict_fluency() -> None:
    assert (
        REGISTER_FIDELITY_GUIDANCE_TEXTS["preserve"]
        == "Keep vulgarity, scorn, and sarcasm at their full source force."
    )
    assert (
        REGISTER_FIDELITY_GUIDANCE_TEXTS["soften"]
        == "Vulgarity, scorn, or sarcasm may be softened, but preserve "
        "their intent."
    )
    assert "sarcasm" not in FLUENCY_SECTION_TEXT


def test_generated_guidance_applies_to_translator_and_not_analyser() -> None:
    translator = render_pass_prompt(translator_request())
    assert CHINESE_SOURCE_GUIDANCE_TEXT in translator.instruction
    assert REGISTER_FIDELITY_GUIDANCE_TEXTS["preserve"] in translator.instruction
    assert EXACT_PARAGRAPH_RULE_TEXT in translator.instruction
    analyser = render_pass_prompt(analyser_request())
    assert CHINESE_SOURCE_GUIDANCE_TEXT not in analyser.instruction
    assert REGISTER_FIDELITY_GUIDANCE_TEXTS["preserve"] not in analyser.instruction
    assert EXACT_PARAGRAPH_RULE_TEXT not in analyser.instruction
    assert ANALYSER_OUTPUT_RULES_TEXT in analyser.instruction


def test_generated_guidance_survives_section_overrides() -> None:
    rendered = render_pass_prompt(
        PassPromptRequest(
            role="reviewer",
            source_language=parse_source_language("Japanese"),
            target_language=parse_target_language("en-AU"),
            style_policy=StylePolicy(formality="formal"),
            overrides=MappingProxyType(
                {
                    "source_guidance": "Custom source note.",
                    "target_guidance": "",
                    "style": "",
                }
            ),
            override_origins=MappingProxyType(
                {
                    "source_guidance": "pass-inline",
                    "target_guidance": "pass-inline",
                    "style": "pass-inline",
                }
            ),
        )
    )
    assert "Custom source note." in rendered.instruction
    assert JAPANESE_SOURCE_GUIDANCE_TEXT in rendered.instruction
    assert "- Render honorific suffixes consistently" in rendered.instruction
    assert "Use Australian English spelling and conventions." in rendered.instruction
    assert "Write the translation in the Latin script." in rendered.instruction
    assert "Address characters with the formal pronoun" not in rendered.instruction
    assert REGISTER_FIDELITY_GUIDANCE_TEXTS["preserve"] in rendered.instruction
    assert rendered.section_origins["source_guidance"] == "pass-inline"
    assert rendered.section_origins["target_guidance"] == "pass-inline"
    assert rendered.section_origins["style"] == "pass-inline"
    assert rendered.section_origins["accuracy"] == "built-in"


def test_generated_output_rules_survive_section_overrides() -> None:
    request = PassPromptRequest(
        role="translator",
        source_language=parse_source_language("Chinese"),
        target_language=parse_target_language("English"),
        output_policy=OutputPolicy(
            paragraphs="approximate", maximum_characters=CharacterLimit(50)
        ),
        overrides={"output_rules": "Reply with the translation only."},
    )
    rendered = render_pass_prompt(request)
    assert "Reply with the translation only." in rendered.instruction
    assert APPROXIMATE_PARAGRAPH_RULE_TEXT in rendered.instruction
    assert "Keep each output paragraph to at most 50 characters." in (
        rendered.instruction
    )


def test_output_policy_rules_render_into_the_prompt() -> None:
    rendered = render_pass_prompt(
        PassPromptRequest(
            role="translator",
            source_language=parse_source_language("Chinese"),
            target_language=parse_target_language("English"),
            output_policy=OutputPolicy(
                paragraphs="approximate", maximum_characters=CharacterLimit(30)
            ),
        )
    )
    assert APPROXIMATE_PARAGRAPH_RULE_TEXT in rendered.instruction
    assert "Keep each output paragraph to at most 30 characters." in (
        rendered.instruction
    )
    assert rendered.included_sections == PROMPT_SECTION_NAMES
