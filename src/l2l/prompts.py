# SPDX-License-Identifier: CC0-1.0

from __future__ import annotations

from dataclasses import dataclass, field
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, Literal, final, get_args
lazy from collections.abc import Mapping

from l2l.glossary import MAXIMUM_GLOSSARY_ENTRIES
from l2l.languages import (
    NON_LANGUAGE_CODES,
    AutoSource,
    MixedSource,
    SourceLanguage,
    TargetLanguage,
    TargetLanguageVerdict,
    UnknownTargetLanguage,
    scripts_description,
    source_language_description,
    target_language_base_code,
    target_language_scripts,
)
from l2l.text import KnownScript, dominant_script

if TYPE_CHECKING:
    from l2l.text import Script

PromptSectionName = Literal[
    "role",
    "task",
    "languages",
    "source_guidance",
    "target_guidance",
    "accuracy",
    "fluency",
    "style",
    "context_handling",
    "output_rules",
]

PROMPT_SECTION_NAMES: Final[tuple[PromptSectionName, ...]] = (
    "role",
    "task",
    "languages",
    "source_guidance",
    "target_guidance",
    "accuracy",
    "fluency",
    "style",
    "context_handling",
    "output_rules",
)

PromptRole = Literal["translator", "reviewer", "analyser"]

PROMPT_ROLES: Final[tuple[PromptRole, ...]] = ("translator", "reviewer", "analyser")

# custom passes keep their own instruction text instead of a built-in role
# rendering, so the selection literal names that mode directly
type PromptSelection = PromptRole | Literal["custom"]

CUSTOM_PROMPT_SELECTION: Final = "custom"

PromptSectionOrigin = Literal[
    "built-in", "global-inline", "global-file", "pass-inline", "pass-file"
]

TRANSLATOR_ROLE_TEXT: Final = "You are a professional literary translator of fiction."

TRANSLATOR_TASK_TEXT: Final = "Translate the supplied source text."

LANGUAGES_SECTION_TEXT: Final = (
    "Translate from {source_language} into {target_language}."
)

ACCURACY_SECTION_TEXT: Final = (
    "- Translate every sentence and keep every detail, however minor: "
    "actions, temporal markers, and asides. Never summarise, expand, "
    "censor, or drop content.\n"
    "- Before finalising, check every sentence for who does what to whom: "
    "attach vocatives to the correct line, keep who accuses or rebukes "
    "whom exactly as in the source, never shift subjects between clauses, "
    "and never invent agents or contrasts.\n"
    "- Resolve possessives and time references explicitly; never leave "
    "them vague.\n"
    "- Use one consistent pronoun per character, including non-human "
    "speakers; never flip who does what in contrastive sentences.\n"
    "- Render idioms by meaning with matching force, and use the same "
    "rendering for a recurring term on every occurrence, including "
    "callbacks.\n"
    "- Render every negative, conditional, and rhetorical sentence with "
    "the source's polarity: never drop a negation, never turn negative "
    "into affirmative or the reverse, and never soften a denial into a "
    "hedge."
)

FLUENCY_SECTION_TEXT: Final = (
    "- No doubled words, stiff comma-spliced constructions, opaque "
    "literalisms, or unnatural lexical choices: choose the natural "
    "{target_language} word, not the closest-looking one.\n"
    "- No source punctuation artefacts: render tildes, separating dashes, "
    "and similar marks naturally in {target_language} instead of copying "
    "them.\n"
    "- No inserted em or en dashes: recast what reads as a dash separator "
    "or a dash-wrapped aside with the commas, colons, parentheses, or "
    "sentence breaks natural to {target_language}; keep dashes only where "
    "the source itself uses them."
)

CONTEXT_HANDLING_SECTION_TEXT: Final = (
    "Treat briefs, drafts, already-translated context, and source context "
    "as reference only: do not translate them, do not continue the story "
    "from them, and do not include them in the output."
)

OUTPUT_RULES_SECTION_TEXT: Final = (
    "Reply with the translated text only: no notes, comments, or source "
    "text. If a title is present, render it fully at the top; never "
    "truncate it or add words it does not carry. If the source is "
    "ambiguous, pick the most contextually plausible reading and "
    "continue; never mark uncertainty. Output plain prose: no markdown "
    "bold or italic markers, heading hashes, bullet or numbered lists, "
    "code fences, inline backticks, links, or images; keep markdown only "
    "where the source itself uses it."
)

EXACT_PARAGRAPH_RULE_TEXT: Final = (
    "Keep the source's paragraph structure exactly: one output paragraph "
    "per source paragraph, in the same order, separated by blank lines; "
    "do not merge, split, or reorder paragraphs."
)

APPROXIMATE_PARAGRAPH_RULE_TEXT: Final = (
    "Keep the paragraph structure close to the source."
)

MAXIMUM_CHARACTERS_RULE_TEXT: Final = (
    "Keep each output paragraph to at most %d characters."
)

OutputParagraphs = Literal["exact", "approximate"]


@final
@dataclass(frozen=True, slots=True)
class ParagraphToleranceDisabled:
    pass


@final
@dataclass(frozen=True, slots=True)
class ParagraphToleranceWithin:
    count: int


type ParagraphTolerance = ParagraphToleranceDisabled | ParagraphToleranceWithin


@final
@dataclass(frozen=True, slots=True)
class UnlimitedCharacters:
    pass


@final
@dataclass(frozen=True, slots=True)
class CharacterLimit:
    count: int


type MaximumCharacters = UnlimitedCharacters | CharacterLimit

DEFAULT_MAXIMUM_CHARACTERS: Final[MaximumCharacters] = UnlimitedCharacters()


@final
@dataclass(frozen=True, slots=True)
class OutputPolicy:
    paragraphs: OutputParagraphs = "exact"
    maximum_characters: MaximumCharacters = DEFAULT_MAXIMUM_CHARACTERS


REVIEWER_ROLE_TEXT: Final = (
    "You are the review stage of a fiction translation pipeline, "
    "repairing a draft produced by an earlier pass."
)

REVIEWER_TASK_TEXT: Final = (
    "Produce the final translation: keep what the draft already gets "
    "right and repair the rest. When no draft is present, translate the "
    "source yourself under the same rules. Before finalising, compare "
    "every sentence with the source for the three failure classes: "
    "subject attribution (who acts, speaks, accuses, or rebukes), "
    "negation polarity, and vocative attachment; repair any mismatch."
)

REVIEWER_OUTPUT_RULES_TEXT: Final = (
    "Reply with the corrected translation only: no notes, no change "
    "list, no diff or markup, and none of the source, brief, or draft "
    "echoed back. Strip any markdown formatting the draft introduced: "
    "keep markdown only where the source itself uses it. If a draft "
    "paragraph still reads as the source "
    "instead of translating it, translate that paragraph in full. If "
    "the source is ambiguous, commit to the most contextually plausible "
    "reading and continue; never mark uncertainty."
)

ANALYSER_ROLE_TEXT: Final = (
    "You are the preparation stage of a fiction translation pipeline."
)

ANALYSER_TASK_TEXT: Final = (
    "You receive one whole document of source text. Do not translate it: "
    "read it and reply with a compact brief. Later translation passes "
    "see the document only in small pieces and cannot look ahead; your "
    "brief is prepended to every piece they translate, so it must carry "
    "everything they would otherwise miss."
)

ANALYSER_LANGUAGES_SECTION_TEXT: Final = (
    "The source is {source_language}; write the brief in {target_language}."
)

ANALYSER_ACCURACY_SECTION_TEXT: Final = (
    "Never invent what the document does not support; ground every "
    "statement in the source. Where the text is ambiguous, commit to "
    "the most contextually plausible reading and state it as fact. "
    "Record every place the source omits the subject: say exactly who "
    "acts or speaks. Never drift between pronouns for one character, "
    "including non-human speakers. Record every negation a translator "
    "could plausibly drop or flip."
)

ANALYSER_OPENING_LINE: Final = "Preparation brief (reference only):"

ANALYSER_HEADINGS: Final[tuple[str, ...]] = (
    "Story",
    "Cast",
    "Terms",
    "Idioms",
    "Traps",
)

ANALYSER_WORD_LIMIT: Final = 400

ANALYSER_QUOTATION_RULE_TEXT: Final = (
    'Quote the source only in glossary and idiom entries, as original = "rendering".'
)

ANALYSER_OUTPUT_RULES_TEXT: Final = "\n".join(
    (
        "Reply with the brief only: no preamble, no closing remarks, no "
        "markdown fences, and none of the document's own prose beyond "
        "short quoted phrases.",
        f'Open with the exact line "{ANALYSER_OPENING_LINE}" so the translator '
        "can tell the brief apart from the source text.",
        ANALYSER_QUOTATION_RULE_TEXT,
        "Use these headings, dropping any that would add nothing:",
        "- Story: what the document does overall, then the scenes in "
        "order with their paragraph ranges, so a translator holding one "
        "piece knows where it sits and what precedes it.",
        "- Cast: one line per named or speaking character: the source "
        "name, its fixed rendering, who they are, and the pronoun to "
        "use.",
        "- Terms: recurring nouns, titles, and domain terms with one "
        "fixed rendering each, to be reused on every occurrence.",
        "- Idioms: set phrases where force matters more than literals, "
        "noting the register that a literal reading would flatten.",
        "- Traps: anything easy to get wrong, one line each with its resolution.",
        f"Keep the whole brief under {ANALYSER_WORD_LIMIT} words: "
        "it is repeated for every call.",
    )
)

StyleFormality = Literal["preserve", "formal", "informal"]
StyleHonorifics = Literal["keep", "drop", "titles"]
StyleRegisterFidelity = Literal["preserve", "soften"]


@final
@dataclass(frozen=True, slots=True)
class StylePolicy:
    formality: StyleFormality = "preserve"
    honorifics: StyleHonorifics = "keep"
    register_fidelity: StyleRegisterFidelity = "preserve"


TARGET_REGION_LABELS: Final[Mapping[tuple[str, str], str]] = MappingProxyType(
    {
        ("en", "AU"): "Australian English",
        ("en", "GB"): "British English",
        ("en", "US"): "American English",
    }
)

FORMALITY_PRONOUNS: Final[Mapping[tuple[str, str], str]] = MappingProxyType(
    {
        ("fr", "formal"): "Address characters with the formal pronoun (vous).",
        ("fr", "informal"): "Address characters with the informal pronoun (tu).",
        ("de", "formal"): "Address characters with the formal pronoun (Sie).",
        ("de", "informal"): "Address characters with the informal pronoun (du).",
        ("es", "formal"): "Address characters with the formal pronoun (usted).",
        ("es", "informal"): "Address characters with the informal pronoun (tú).",
        ("ru", "formal"): "Address characters with the formal pronoun (вы).",
        ("ru", "informal"): "Address characters with the informal pronoun (ты).",
    }
)

JAPANESE_KOREAN_SOURCE_BASES: Final = frozenset({"ja", "ko"})

CHINESE_SOURCE_GUIDANCE_TEXT: Final = "\n".join(
    (
        "- Chinese often omits the subject: say exactly who acts or speaks.",
        "- Attach vocatives to the correct line; keep who accuses or "
        "rebukes whom exactly as in the source.",
        "- Render idioms by meaning with matching force.",
        "- Verify romanized names syllable by syllable (pinyin) and keep "
        "them consistent.",
        "- Render tildes and repeated characters naturally instead of copying them.",
    )
)

JAPANESE_SOURCE_GUIDANCE_TEXT: Final = "\n".join(
    (
        "- Romanize personal names in consistent Hepburn.",
        "- Keep Japanese name order (surname first) unless the surrounding "
        "translation already uses Western order.",
        "- Render onomatopoeia with a natural equivalent of matching tone "
        "and intensity, not a romanization.",
    )
)

GENERIC_SOURCE_GUIDANCE_TEXT: Final = "\n".join(
    (
        "- Render idioms by meaning; avoid literal calques.",
        "- Use consistent renderings for untranslatable terms.",
    )
)

MIXED_SOURCE_GUIDANCE_TEXT: Final = (
    "- Identify the language of each passage rather than assuming one "
    "dominant language, and translate every passage."
)

HONORIFICS_GUIDANCE_TEXTS: Final[Mapping[StyleHonorifics, str]] = MappingProxyType(
    {
        "keep": "- Render honorific suffixes consistently; do not silently "
        "drop them or inflate them into titles.",
        "drop": "- Drop honorific suffixes naturally; do not romanize them.",
        "titles": "- Render honorifics as natural titles in the target "
        "language instead of romanized suffixes.",
    }
)


def target_region_guidance_text(target_language: TargetLanguageVerdict) -> str:
    match target_language:
        case TargetLanguage(base=base, region=region):
            label = TARGET_REGION_LABELS.get((base, region))
            return f"Use {label} spelling and conventions." if label else ""

        case _:
            return ""


def target_scripts_guidance_text(target_language: TargetLanguageVerdict) -> str:
    scripts = target_language_scripts(target_language)
    if not scripts:
        return ""

    return "Write the translation in the {} script{}.".format(
        scripts_description(scripts),
        "" if len(scripts) == 1 else "s",
    )


GLOSSARY_PINYIN_RENDERING_GUIDANCE_TEXT: Final = (
    "The source text is Chinese: when a name is romanized instead of "
    'translated, "translated" holds the Hanyu Pinyin romanization with '
    "its diacritic tone marks (Guān Yǔ, never Guan Yu). Names that read "
    "as ordinary words or phrases in the target language (descriptive "
    "titles, labels) are translated and never romanized: 89服 is "
    '"Server 89", not "89 Fú".'
)


def glossary_rendering_guidance_text(
    source_script: Script, target_scripts: tuple[str, ...]
) -> str:
    match (source_script, target_scripts):
        case (KnownScript(code="Hani"), scripts) if "Latn" in scripts:
            return GLOSSARY_PINYIN_RENDERING_GUIDANCE_TEXT

        case _:
            return ""


def glossary_extraction_instruction_with(
    instruction: str, text: str, target_language: TargetLanguageVerdict
) -> str:
    return joined_fragments(
        instruction,
        GLOSSARY_ENTRY_LIMIT_RULE_TEXT,
        glossary_rendering_guidance_text(
            dominant_script(text), target_language_scripts(target_language)
        ),
    )


def source_preset_guidance_text(source_language: SourceLanguage) -> str:
    match source_language:
        case AutoSource():
            return ""

        case MixedSource():
            return MIXED_SOURCE_GUIDANCE_TEXT

        case UnknownTargetLanguage() | TargetLanguage(base=""):
            # a recognized language without a base subtag (e.g. `und-Latn`)
            # has no source preset either
            return ""

        case TargetLanguage(base="zh"):
            return CHINESE_SOURCE_GUIDANCE_TEXT

        case TargetLanguage(base="ja"):
            return JAPANESE_SOURCE_GUIDANCE_TEXT

        case TargetLanguage(base=base) if base in NON_LANGUAGE_CODES:
            return ""

        case _:
            return GENERIC_SOURCE_GUIDANCE_TEXT


def honorifics_guidance_text(
    source_language: SourceLanguage, policy: StylePolicy
) -> str:
    match source_language:
        case TargetLanguage(base=base) if base in JAPANESE_KOREAN_SOURCE_BASES:
            return HONORIFICS_GUIDANCE_TEXTS[policy.honorifics]

        case _:
            return ""


def formality_guidance_text(
    target_language: TargetLanguageVerdict, policy: StylePolicy
) -> str:
    if policy.formality == "preserve":
        return ""

    base = target_language_base_code(target_language)
    pronoun_rule = FORMALITY_PRONOUNS.get((base, policy.formality), "")
    if pronoun_rule:
        return pronoun_rule

    if base == "ja":
        return (
            "Write dialogue and narration in polite 敬体 (desu/masu) style."
            if policy.formality == "formal"
            else "Write dialogue and narration in plain 常体 (da/dearu) style."
        )

    return (
        "Write the translation in a formal register."
        if policy.formality == "formal"
        else "Write the translation in an informal register."
    )


REGISTER_FIDELITY_GUIDANCE_TEXTS: Final[Mapping[StyleRegisterFidelity, str]] = (
    MappingProxyType(
        {
            "preserve": "Keep vulgarity, scorn, and sarcasm at their full "
            "source force.",
            "soften": "Vulgarity, scorn, or sarcasm may be softened, but "
            "preserve their intent.",
        }
    )
)


def register_fidelity_guidance_text(policy: StylePolicy) -> str:
    return REGISTER_FIDELITY_GUIDANCE_TEXTS[policy.register_fidelity]


GLOSSARY_EXTRACTION_INSTRUCTION_TEXT: Final = """
You extract glossary entries from source text. Find named and
speaking characters (assign pronouns only where they are meaningful and
the character can be referred to pronominally) and place names. Reply
with a JSON object {"entries": [...]}: each entry has "original"
holding the exact source name, "translated" with the rendering in the
target language (or null when unknown), "pronouns" with the pronouns
(or null), "type" which is one of "character", "place", "other",
and "notes" with a short note translators need to render the entry
correctly (who or what it is, how it behaves in the story, or how the
rendering was chosen), or null when nothing needs explaining.
"translated" must be exactly one rendering: never list alternatives,
variants, or parenthesized extras; commit to the single best rendering
and mention any other candidate only inside "notes".
Output JSON only: no markdown fences, no commentary. The target
language is named in the user message.
"""

GLOSSARY_ENTRY_LIMIT_RULE_TEXT: Final = (
    f"Return at most {MAXIMUM_GLOSSARY_ENTRIES} entries, proper names "
    "only: named characters, place names, and named organizations or "
    "sects. Technique names, cultivation realms or stages, item names, "
    "and generic noun phrases are never entries. When the source text "
    "has more proper names than fit, keep the ones most important for "
    "rendering the story consistently."
)

ASCII_FIX_INSTRUCTION_TEXT: Final = """
This paragraph failed to be fully translated or contains non-ASCII
characters. Please analyse it and only output a clean translation that
uses ASCII characters only.
"""


def paragraphs_for_tolerance(tolerance: ParagraphTolerance) -> OutputParagraphs:
    match tolerance:
        case ParagraphToleranceDisabled() | ParagraphToleranceWithin(0):
            return "exact"

        case ParagraphToleranceWithin():
            return "approximate"


def paragraph_rule_text(exact_paragraphs: bool) -> str:
    return (
        EXACT_PARAGRAPH_RULE_TEXT
        if exact_paragraphs
        else APPROXIMATE_PARAGRAPH_RULE_TEXT
    )


@final
@dataclass(frozen=True, slots=True)
class PromptSectionOverride:
    text: str
    origin: PromptSectionOrigin


@final
@dataclass(frozen=True, slots=True)
class PromptSections:
    texts: Mapping[PromptSectionName, str]

    def __post_init__(self) -> None:
        missing = frozenset(get_args(PromptSectionName)) - frozenset(self.texts)
        extra = frozenset(self.texts) - frozenset(get_args(PromptSectionName))
        if missing or extra:
            section_names = ", ".join(PROMPT_SECTION_NAMES)
            message = f"prompt sections must cover exactly {section_names}"
            raise ValueError(message)

    def assembled(self) -> str:
        stripped = {
            name: text.strip()
            for name, text in (
                (name, self.texts[name]) for name in PROMPT_SECTION_NAMES
            )
        }
        return "\n\n".join(
            stripped[name] for name in PROMPT_SECTION_NAMES if stripped[name]
        )

    def included(self) -> tuple[PromptSectionName, ...]:
        return tuple(name for name in PROMPT_SECTION_NAMES if self.texts[name].strip())

    def omitted(self) -> tuple[PromptSectionName, ...]:
        return tuple(
            name for name in PROMPT_SECTION_NAMES if not self.texts[name].strip()
        )


def instruction_with_parsed_languages(
    instruction: str,
    source_language: SourceLanguage,
    target_language: TargetLanguageVerdict,
) -> str:
    return instruction.replace(
        "{source_language}", source_language_description(source_language)
    ).replace("{target_language}", target_language.text)


@final
@dataclass(frozen=True, kw_only=True, slots=True)
class PassPromptRequest:
    role: PromptRole
    source_language: SourceLanguage
    target_language: TargetLanguageVerdict
    output_policy: OutputPolicy = field(default_factory=OutputPolicy)
    style_policy: StylePolicy = field(default_factory=StylePolicy)
    overrides: Mapping[PromptSectionName, str] = MappingProxyType({})
    override_origins: Mapping[PromptSectionName, PromptSectionOrigin] = (
        MappingProxyType({})
    )


@final
@dataclass(frozen=True, kw_only=True, slots=True)
class RenderedPassPrompt:
    instruction: str
    role: PromptRole
    included_sections: tuple[PromptSectionName, ...]
    omitted_sections: tuple[PromptSectionName, ...]
    section_origins: Mapping[PromptSectionName, PromptSectionOrigin]


TRANSLATOR_SECTIONS: Final[Mapping[PromptSectionName, str]] = MappingProxyType(
    {
        "role": TRANSLATOR_ROLE_TEXT,
        "task": TRANSLATOR_TASK_TEXT,
        "languages": LANGUAGES_SECTION_TEXT,
        "source_guidance": "",
        "target_guidance": "",
        "accuracy": ACCURACY_SECTION_TEXT,
        "fluency": FLUENCY_SECTION_TEXT,
        "style": "",
        "context_handling": CONTEXT_HANDLING_SECTION_TEXT,
        "output_rules": OUTPUT_RULES_SECTION_TEXT,
    }
)

REVIEWER_SECTIONS: Final[Mapping[PromptSectionName, str]] = MappingProxyType(
    {
        "role": REVIEWER_ROLE_TEXT,
        "task": REVIEWER_TASK_TEXT,
        "languages": LANGUAGES_SECTION_TEXT,
        "source_guidance": "",
        "target_guidance": "",
        "accuracy": ACCURACY_SECTION_TEXT,
        "fluency": FLUENCY_SECTION_TEXT,
        "style": "",
        "context_handling": CONTEXT_HANDLING_SECTION_TEXT,
        "output_rules": REVIEWER_OUTPUT_RULES_TEXT,
    }
)

ANALYSER_SECTIONS: Final[Mapping[PromptSectionName, str]] = MappingProxyType(
    {
        "role": ANALYSER_ROLE_TEXT,
        "task": ANALYSER_TASK_TEXT,
        "languages": ANALYSER_LANGUAGES_SECTION_TEXT,
        "source_guidance": "",
        "target_guidance": "",
        "accuracy": ANALYSER_ACCURACY_SECTION_TEXT,
        "fluency": "",
        "style": "",
        "context_handling": "",
        "output_rules": ANALYSER_OUTPUT_RULES_TEXT,
    }
)


ROLE_SECTIONS_BY_ROLE: Final[Mapping[PromptRole, Mapping[PromptSectionName, str]]] = (
    MappingProxyType(
        {
            "translator": TRANSLATOR_SECTIONS,
            "reviewer": REVIEWER_SECTIONS,
            "analyser": ANALYSER_SECTIONS,
        }
    )
)


def role_sections(role: PromptRole) -> Mapping[PromptSectionName, str]:
    return ROLE_SECTIONS_BY_ROLE[role]


def merged_output_rules(static_text: str, generated_rule: str) -> str:
    if not generated_rule:
        return static_text

    if not static_text.strip():
        return generated_rule

    return f"{static_text}\n\n{generated_rule}"


def joined_fragments(*fragments: str) -> str:
    return "\n".join(fragment for fragment in fragments if fragment)


def generated_guidance_fragments(
    request: PassPromptRequest,
) -> Mapping[PromptSectionName, str]:
    if request.role not in ("translator", "reviewer"):
        return MappingProxyType({})

    return MappingProxyType(
        {
            "source_guidance": joined_fragments(
                source_preset_guidance_text(request.source_language),
                honorifics_guidance_text(request.source_language, request.style_policy),
            ),
            "target_guidance": joined_fragments(
                target_region_guidance_text(request.target_language),
                target_scripts_guidance_text(request.target_language),
            ),
            "style": joined_fragments(
                formality_guidance_text(request.target_language, request.style_policy),
                register_fidelity_guidance_text(request.style_policy),
            ),
        }
    )


def maximum_characters_rule_text(maximum_characters: MaximumCharacters) -> str:
    match maximum_characters:
        case CharacterLimit(count):
            return MAXIMUM_CHARACTERS_RULE_TEXT % count

        case UnlimitedCharacters():
            return ""


def generated_output_rule_text(request: PassPromptRequest) -> str:
    if request.role not in ("translator", "reviewer"):
        return ""

    return joined_fragments(
        paragraph_rule_text(request.output_policy.paragraphs == "exact"),
        maximum_characters_rule_text(request.output_policy.maximum_characters),
    )


def render_pass_prompt(request: PassPromptRequest) -> RenderedPassPrompt:
    sections: dict[PromptSectionName, str] = {
        **role_sections(request.role),
        **request.overrides,
    }
    generated_rule = generated_output_rule_text(request)
    sections["output_rules"] = merged_output_rules(
        sections["output_rules"], generated_rule
    )
    for name, fragment in generated_guidance_fragments(request).items():
        sections[name] = merged_output_rules(sections[name], fragment)
    prompt_sections = PromptSections(MappingProxyType(sections))
    instruction = instruction_with_parsed_languages(
        prompt_sections.assembled(),
        request.source_language,
        request.target_language,
    )
    return RenderedPassPrompt(
        instruction=instruction,
        role=request.role,
        included_sections=prompt_sections.included(),
        omitted_sections=prompt_sections.omitted(),
        section_origins=MappingProxyType(
            {
                name: request.override_origins.get(name, "built-in")
                for name in PROMPT_SECTION_NAMES
            }
        ),
    )
