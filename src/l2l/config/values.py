# SPDX-License-Identifier: CC0-1.0

from __future__ import annotations

from dataclasses import dataclass
from typing import final

from l2l.monads import Err, Ok, Result
from l2l.settings import ExplicitParagraphCount, ParagraphSetting


@final
@dataclass(frozen=True, slots=True)
class ParagraphSettingProblem:
    value: object


def parse_paragraph_setting(
    value: object,
) -> Result[ParagraphSetting, ParagraphSettingProblem]:
    match value:
        case bool():
            return Ok(value)

        case int() if value > 0:
            return Ok(ExplicitParagraphCount(value))

        case _:
            return Err(ParagraphSettingProblem(value))
