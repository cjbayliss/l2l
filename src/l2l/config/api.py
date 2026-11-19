# SPDX-License-Identifier: CC0-1.0

from __future__ import annotations

from dataclasses import replace
from functools import reduce
from types import MappingProxyType
from typing import Final, Literal, assert_never
lazy from collections.abc import Callable, Mapping

from l2l.errors import TranslationError, fail_config, fail_missing_settings
from l2l.json_values import is_json_object, is_non_empty_string, is_string_keyed_table
from l2l.monads import Ok, Result, result_bind, result_map
from l2l.settings import (
    API_SETTING_KEYS,
    DEFAULT_API_SETTINGS,
    ApiSetting,
    ApiSettings,
    Config,
    MissingApiSetting,
    SuppliedApiSetting,
)
lazy from l2l.config.models import ConfigDocument, DocumentResult

StringApiKey = Literal["base_url", "api_key", "model"]

STRING_API_KEYS: Final[tuple[StringApiKey, ...]] = ("base_url", "api_key", "model")

ENVIRONMENT_STRING_VARIABLES: Final[Mapping[StringApiKey, str]] = MappingProxyType(
    {
        "base_url": "TRANSLATE_BASE_URL",
        "api_key": "TRANSLATE_API_KEY",
        "model": "TRANSLATE_MODEL",
    }
)


def string_api_setting(
    path: str, settings: ApiSettings, table: Mapping[str, object]
) -> Result[ApiSettings, TranslationError]:
    def set_field(settings: ApiSettings, key: StringApiKey, value: str) -> ApiSettings:
        match key:
            case "base_url":
                return replace(settings, base_url=SuppliedApiSetting(value))

            case "api_key":
                return replace(settings, api_key=SuppliedApiSetting(value))

            case "model":
                return replace(settings, model=SuppliedApiSetting(value))

            case _:
                assert_never(key)

    def set_field_checked(
        settings: ApiSettings, key: StringApiKey
    ) -> Result[ApiSettings, TranslationError]:
        if key not in table:
            return Ok(settings)

        value = table[key]
        if not is_non_empty_string(value):
            return fail_config(f"{path}: [api] {key} must be a non-empty string")

        return Ok(set_field(settings, key, value.strip()))

    def step(
        settings_result: Result[ApiSettings, TranslationError], key: StringApiKey
    ) -> Result[ApiSettings, TranslationError]:
        def bind_checked(
            settings: ApiSettings,
        ) -> Result[ApiSettings, TranslationError]:
            return set_field_checked(settings, key)

        return result_bind(settings_result, bind_checked)

    initial: Result[ApiSettings, TranslationError] = Ok(settings)
    return reduce(step, STRING_API_KEYS, initial)


def timeout_api_setting(
    path: str, settings: ApiSettings, table: Mapping[str, object]
) -> Result[ApiSettings, TranslationError]:
    if "timeout" not in table:
        return Ok(settings)

    value = table["timeout"]
    if isinstance(value, bool) or not isinstance(value, int | float) or value <= 0:
        return fail_config(f"{path}: [api] timeout must be a positive number")

    return Ok(replace(settings, timeout=float(value)))


def maximum_tokens_api_setting(
    path: str, settings: ApiSettings, table: Mapping[str, object]
) -> Result[ApiSettings, TranslationError]:
    if "max_tokens" not in table:
        return Ok(settings)

    value = table["max_tokens"]
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        return fail_config(f"{path}: [api] max_tokens must be a positive integer")

    return Ok(replace(settings, maximum_tokens=value))


def parameters_api_setting(
    path: str, settings: ApiSettings, table: Mapping[str, object]
) -> Result[ApiSettings, TranslationError]:
    if "params" not in table:
        return Ok(settings)

    value = table["params"]
    if not is_json_object(value):
        # is_json_object already verifies the string-keyed-table shape, so the
        # coarser check only labels which part of the shape was violated
        return fail_config(
            f"{path}: [api] params must be a table"
            if not is_string_keyed_table(value)
            else f"{path}: [api] params must contain only JSON values"
        )

    return Ok(replace(settings, parameters=value))


API_FIELD_PARSERS: Final = (
    string_api_setting,
    timeout_api_setting,
    maximum_tokens_api_setting,
    parameters_api_setting,
)


def apply_api_document(
    path: str, base: ApiSettings, table: Mapping[str, object]
) -> Result[ApiSettings, TranslationError]:
    unknown = sorted(set(table) - set(API_SETTING_KEYS))
    if unknown:
        return fail_config(
            "{}: [api]: unknown key(s): {}".format(path, ", ".join(unknown))
        )

    def step(
        settings_result: Result[ApiSettings, TranslationError],
        parse: Callable[
            [str, ApiSettings, Mapping[str, object]],
            Result[ApiSettings, TranslationError],
        ],
    ) -> Result[ApiSettings, TranslationError]:
        def bind_parser(
            settings: ApiSettings,
        ) -> Result[ApiSettings, TranslationError]:
            return parse(path, settings, table)

        return result_bind(settings_result, bind_parser)

    initial: Result[ApiSettings, TranslationError] = Ok(base)
    return reduce(step, API_FIELD_PARSERS, initial)


def env_positive_setting[number_t: (int, float)](
    raw: str,
    variable: str,
    parse: Callable[[str], number_t],
    kind: str,
) -> Result[number_t, TranslationError]:
    try:
        parsed = parse(raw)
    except ValueError:
        return fail_config(f"{variable} must be {kind}, got {raw!r}")

    if parsed <= 0:
        return fail_config(f"{variable} must be positive")

    return Ok(parsed)


def apply_api_environment(
    base: ApiSettings, environment: Mapping[str, str]
) -> Result[ApiSettings, TranslationError]:
    def with_string_setting(settings: ApiSettings, key: StringApiKey) -> ApiSettings:
        raw = environment.get(ENVIRONMENT_STRING_VARIABLES[key], "").strip()
        if not raw:
            return settings

        match key:
            case "base_url":
                return replace(settings, base_url=SuppliedApiSetting(raw))

            case "api_key":
                return replace(settings, api_key=SuppliedApiSetting(raw))

            case "model":
                return replace(settings, model=SuppliedApiSetting(raw))

            case _:
                assert_never(key)

    settings = reduce(with_string_setting, STRING_API_KEYS, base)

    def applied_positive_setting[number_t: (int, float)](
        settings_result: Result[ApiSettings, TranslationError],
        variable: str,
        parse: Callable[[str], number_t],
        kind: str,
        apply: Callable[[ApiSettings, number_t], ApiSettings],
    ) -> Result[ApiSettings, TranslationError]:
        raw = environment.get(variable, "").strip()
        if not raw:
            return settings_result

        def bind(settings: ApiSettings) -> Result[ApiSettings, TranslationError]:
            return result_map(
                env_positive_setting(raw, variable, parse, kind),
                lambda value: apply(settings, value),
            )

        return result_bind(settings_result, bind)

    return applied_positive_setting(
        applied_positive_setting(
            Ok(settings),
            "TRANSLATE_TIMEOUT",
            float,
            "a number",
            lambda settings, timeout: replace(settings, timeout=timeout),
        ),
        "TRANSLATE_MAX_TOKENS",
        int,
        "an integer",
        lambda settings, maximum_tokens: replace(
            settings, maximum_tokens=maximum_tokens
        ),
    )


def missing_api_setting_description(
    setting: ApiSetting, description: str
) -> tuple[str, ...]:
    match setting:
        case MissingApiSetting():
            return (description,)

        case SuppliedApiSetting():
            return ()


def missing_api_settings(settings: ApiSettings) -> tuple[str, ...]:
    return (
        *missing_api_setting_description(
            settings.base_url, "api.base_url (TRANSLATE_BASE_URL)"
        ),
        *missing_api_setting_description(
            settings.api_key, "api.api_key (TRANSLATE_API_KEY)"
        ),
        *missing_api_setting_description(settings.model, "api.model (TRANSLATE_MODEL)"),
    )


def build_config(settings: ApiSettings) -> Result[Config, TranslationError]:
    match (settings.base_url, settings.api_key, settings.model):
        case (
            SuppliedApiSetting(base_url),
            SuppliedApiSetting(api_key),
            SuppliedApiSetting(model),
        ):
            return Ok(
                Config(
                    base_url=base_url.rstrip("/"),
                    api_key=api_key,
                    model=model,
                    timeout=settings.timeout,
                    maximum_tokens=settings.maximum_tokens,
                    parameters=MappingProxyType(dict(settings.parameters)),
                )
            )

        case _:
            return fail_missing_settings(missing_api_settings(settings))


def merged_api_settings(
    environment: Mapping[str, str],
    path: str,
    document_result: DocumentResult,
) -> Result[Config, TranslationError]:
    def with_document(document: ConfigDocument) -> Result[Config, TranslationError]:
        def with_document_settings(
            settings: ApiSettings,
        ) -> Result[Config, TranslationError]:
            return result_bind(
                apply_api_environment(settings, environment),
                build_config,
            )

        return result_bind(
            apply_api_document(path, DEFAULT_API_SETTINGS, document.api_table),
            with_document_settings,
        )

    return result_bind(document_result, with_document)
