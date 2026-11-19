# SPDX-License-Identifier: CC0-1.0

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from math import isfinite
from typing import TypeIs

type JsonArray = Sequence[JsonValue]
type JsonObject = Mapping[str, JsonValue]
type JsonValue = bool | int | float | str | JsonArray | JsonObject | None


def is_object_list(value: object) -> TypeIs[list[object]]:
    return isinstance(value, list)


def is_object_table(value: object) -> TypeIs[Mapping[object, object]]:
    # Mapping, not dict, so parsed tables detached from mutable documents
    # (e.g. MappingProxyType) still qualify
    return isinstance(value, Mapping)


def is_string_keyed_table(value: object) -> TypeIs[Mapping[str, object]]:
    if not is_object_table(value):
        return False

    return all(isinstance(key, str) for key in value)


def json_value_tree(value: object) -> Iterable[object]:
    pending = [value]
    while pending:
        current = pending.pop()
        yield current
        match current:
            case object() as items if is_object_list(items):
                pending.extend(items)
            case object() as items if is_string_keyed_table(items):
                pending.extend(items.values())
            case _:
                pass


def is_json_value(value: object) -> TypeIs[JsonValue]:
    return all(
        item is None
        or isinstance(item, (bool, int, str))
        or (isinstance(item, float) and isfinite(item))
        or is_object_list(item)
        or is_string_keyed_table(item)
        for item in json_value_tree(value)
    )


def is_json_object(value: object) -> TypeIs[JsonObject]:
    if not is_string_keyed_table(value):
        return False

    return all(is_json_value(item) for item in value.values())


def is_json_array(value: object) -> TypeIs[JsonArray]:
    if not is_object_list(value):
        return False

    return all(is_json_value(item) for item in value)


def is_non_empty_string(value: object) -> TypeIs[str]:
    return isinstance(value, str) and bool(value.strip())


def is_string_array(value: object) -> TypeIs[list[str]]:
    if not is_object_list(value):
        return False

    return all(isinstance(item, str) for item in value)


def is_non_empty_string_array(value: object) -> TypeIs[list[str]]:
    if not is_object_list(value):
        return False

    return all(is_non_empty_string(item) for item in value)


def is_non_empty_table_array(value: object) -> TypeIs[list[JsonObject]]:
    if not is_object_list(value):
        return False

    if len(value) == 0:
        return False

    return all(is_json_object(item) for item in value)
