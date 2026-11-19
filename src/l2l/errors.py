# SPDX-License-Identifier: CC0-1.0

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Final, Literal, assert_never, final

from l2l.monads import Err


@final
@dataclass(frozen=True, slots=True)
class ConfigError:
    message: str


@final
@dataclass(frozen=True, slots=True)
class MissingSettings:
    fields: tuple[str, ...]


HttpKind = Literal["unreachable", "protocol", "stream", "interrupted"]


@final
@dataclass(frozen=True, slots=True)
class NamedProvider:
    name: str


@final
@dataclass(frozen=True, slots=True)
class ProviderNotReported:
    pass


type ProviderName = NamedProvider | ProviderNotReported

PROVIDER_NOT_REPORTED: Final[ProviderName] = ProviderNotReported()


@final
@dataclass(frozen=True, slots=True)
class RetryAfter:
    seconds: float


@final
@dataclass(frozen=True, slots=True)
class RetryAfterNotReported:
    pass


type RetryAfterValue = RetryAfter | RetryAfterNotReported

RETRY_AFTER_NOT_REPORTED: Final[RetryAfterValue] = RetryAfterNotReported()


@final
@dataclass(frozen=True, slots=True)
class HttpError:
    kind: HttpKind
    detail: str
    provider_name: ProviderName = PROVIDER_NOT_REPORTED


@final
@dataclass(frozen=True, slots=True)
class HttpStatusError:
    detail: str
    status: int
    retry_after: RetryAfterValue = RETRY_AFTER_NOT_REPORTED
    provider_name: ProviderName = PROVIDER_NOT_REPORTED
    unsupported_stream_options: bool = False


@final
@dataclass(frozen=True, slots=True)
class BudgetError:
    request_tokens: int
    budget: int
    parts: int = 1


@final
@dataclass(frozen=True, slots=True)
class PassError:
    pass_name: str
    inner: TranslationError


@final
@dataclass(frozen=True, slots=True)
class UnitError:
    pass_name: str
    unit_index: int
    inner: TranslationError


@final
@dataclass(frozen=True, slots=True)
class AsciiError:
    pass_name: str
    inner: TranslationError


@final
@dataclass(frozen=True, slots=True)
class AsciiCollapseError:
    pass_name: str
    stubborn: int
    total: int


@final
@dataclass(frozen=True, slots=True)
class UntranslatedError:
    pass_name: str
    index: int
    sample: str


@final
@dataclass(frozen=True, slots=True)
class InvalidOutputError:
    pass_name: str
    attempts: int
    problem: str


@final
@dataclass(frozen=True, slots=True)
class GlossaryReplyError:
    pass_name: str
    problem: str


@final
@dataclass(frozen=True, slots=True)
class FileError:
    path: str
    operation: str
    detail: str


@final
@dataclass(frozen=True, slots=True)
class FilterError:
    problem: str


type SetupError = ConfigError | MissingSettings
type ContextualError = PassError | UnitError | AsciiError
type UnwrappedError = (
    SetupError
    | HttpError
    | HttpStatusError
    | BudgetError
    | AsciiCollapseError
    | UntranslatedError
    | InvalidOutputError
    | GlossaryReplyError
    | FileError
    | FilterError
)
type TranslationError = ContextualError | UnwrappedError


def fail_config(message: str) -> Err[TranslationError]:
    return Err(ConfigError(message))


def fail_missing_settings(fields: tuple[str, ...]) -> Err[TranslationError]:
    return Err(MissingSettings(fields))


PROVIDER_NAME_PATTERN: Final = re.compile(
    r"['\"]provider_name['\"]\s*:\s*['\"]([^'\"]+)['\"]"
)


def provider_name_from_detail(detail: str) -> ProviderName:
    found = PROVIDER_NAME_PATTERN.search(detail)
    return NamedProvider(found.group(1)) if found is not None else ProviderNotReported()


def provider_name_or_from_detail(
    provider_name: ProviderName, detail: str
) -> ProviderName:
    match provider_name:
        case NamedProvider():
            return provider_name

        case ProviderNotReported():
            return provider_name_from_detail(detail)


def fail_http(
    kind: HttpKind,
    detail: str,
    provider_name: ProviderName = PROVIDER_NOT_REPORTED,
) -> Err[TranslationError]:
    # Endpoint bodies embed the failing provider as JSON inside the detail text;
    # parsing it here keeps provider blocking from re-scanning detail strings.
    return Err(
        HttpError(
            kind,
            detail,
            provider_name_or_from_detail(provider_name, detail),
        )
    )


def fail_http_status(
    detail: str,
    status: int,
    retry_after: RetryAfterValue = RETRY_AFTER_NOT_REPORTED,
    provider_name: ProviderName = PROVIDER_NOT_REPORTED,
    unsupported_stream_options: bool = False,
) -> Err[TranslationError]:
    return Err(
        HttpStatusError(
            detail,
            status,
            retry_after,
            provider_name_or_from_detail(provider_name, detail),
            unsupported_stream_options,
        )
    )


def fail_budget(
    request_tokens: int, budget: int, parts: int = 1
) -> Err[TranslationError]:
    return Err(BudgetError(request_tokens, budget, parts))


def fail_pass(pass_name: str, inner: TranslationError) -> Err[TranslationError]:
    return Err(PassError(pass_name, inner))


def fail_unit(
    pass_name: str, unit_index: int, inner: TranslationError
) -> Err[TranslationError]:
    return Err(UnitError(pass_name, unit_index, inner))


def fail_ascii(pass_name: str, inner: TranslationError) -> Err[TranslationError]:
    return Err(AsciiError(pass_name, inner))


def fail_ascii_collapse(
    pass_name: str, stubborn: int, total: int
) -> Err[TranslationError]:
    return Err(AsciiCollapseError(pass_name, stubborn, total))


def fail_untranslated(pass_name: str, index: int, sample: str) -> Err[TranslationError]:
    return Err(UntranslatedError(pass_name, index, sample))


def fail_invalid_output(
    pass_name: str, attempts: int, problem: str
) -> Err[TranslationError]:
    return Err(InvalidOutputError(pass_name, attempts, problem))


def fail_file_error(path: str, operation: str, detail: str) -> Err[TranslationError]:
    return Err(FileError(path, operation, detail))


def fail_filter(problem: str) -> Err[TranslationError]:
    return Err(FilterError(problem))


def describe_http(error: HttpError) -> str:
    match error.kind:
        case "unreachable":
            return f"could not reach endpoint: {error.detail}"

        case "stream":
            return f"endpoint stream error: {error.detail}"

        case "interrupted":
            return f"stream interrupted: {error.detail}"

        case "protocol":
            return error.detail

        case _:
            assert_never(error.kind)


def describe_http_status(error: HttpStatusError) -> str:
    return f"HTTP {error.status} from endpoint: {error.detail}"


def describe_budget(error: BudgetError) -> str:
    subject = (
        f"document requires analysis in {error.parts} parts"
        if error.parts > 1
        else f"request is ~{error.request_tokens} tokens"
    )
    return (
        f"{subject}, over the {error.budget}-token budget; raise api.max_tokens "
        "(--maximum-tokens / TRANSLATE_MAX_TOKENS) or shorten the input"
    )


def describe_context(error: ContextualError) -> str:
    match error:
        case PassError():
            return f"l2l: pass [{error.pass_name}] failed: "

        case UnitError():
            return f"l2l: [{error.pass_name}] failed on unit {error.unit_index + 1}: "

        case AsciiError():
            return f"l2l: pass [{error.pass_name}] ascii enforcement failed: "

        case _:
            assert_never(error)


def unwrap_error(
    error: TranslationError,
) -> tuple[tuple[ContextualError, ...], UnwrappedError]:
    contexts: list[ContextualError] = []
    current = error
    while isinstance(current, (PassError, UnitError, AsciiError)):
        contexts.append(current)
        current = current.inner
    return tuple(contexts), current


def describe_unwrapped(error: UnwrappedError) -> str:
    match error:
        case ConfigError():
            return "l2l: " + error.message

        case MissingSettings():
            return "l2l: missing required API settings: " + ", ".join(error.fields)

        case HttpError():
            return describe_http(error)

        case HttpStatusError():
            return describe_http_status(error)

        case BudgetError():
            return describe_budget(error)

        case AsciiCollapseError():
            return (
                f"{error.stubborn} of {error.total} paragraph(s) would need LLM ASCII "
                "repair; an upstream pass probably returned untranslated text "
                "instead of translating"
            )

        case UntranslatedError():
            return (
                f"l2l: pass [{error.pass_name}] paragraph {error.index + 1} is still "
                f"untranslated after retranslation: {error.sample!r}"
            )

        case GlossaryReplyError():
            return (
                f"l2l: [{error.pass_name}] the model reply is not valid glossary "
                f"output: {error.problem}"
            )

        case InvalidOutputError():
            return (
                f"l2l: pass [{error.pass_name}] output still failed validation after "
                f"{error.attempts} repair attempt(s): {error.problem}; pass "
                "--best-effort to keep the last reply instead"
            )

        case FileError():
            return f"l2l: could not {error.operation} {error.path}: {error.detail}"

        case FilterError():
            return f"l2l: filter: {error.problem}"

        case _:
            assert_never(error)


def describe(error: TranslationError) -> str:
    contexts, unwrapped = unwrap_error(error)
    return "".join(map(describe_context, contexts)) + describe_unwrapped(unwrapped)
