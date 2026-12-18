"""Approximate monetary text, separate from reversible redaction."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from decimal import (
    ROUND_CEILING,
    ROUND_FLOOR,
    ROUND_HALF_UP,
    Decimal,
    InvalidOperation,
    localcontext,
)

FINANCIAL_LABELS = frozenset({"amount"})


def _validate_digits(value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= 6:
        raise ValueError("significant_digits must be an integer between 1 and 6")


@dataclass(frozen=True)
class AmountGeneralizationConfig:
    significant_digits: int = 1
    labels: frozenset[str] = FINANCIAL_LABELS

    def __post_init__(self) -> None:
        _validate_digits(self.significant_digits)
        if isinstance(self.labels, str):
            raise TypeError("labels must contain only supported monetary categories")
        try:
            labels = frozenset(self.labels)
        except TypeError as exc:
            raise ValueError("labels must contain only supported monetary categories") from exc
        if not labels.issubset(FINANCIAL_LABELS):
            raise ValueError("labels must contain only supported monetary categories")
        object.__setattr__(self, "labels", labels)


DEFAULT_AMOUNT_GENERALIZATION = AmountGeneralizationConfig()


_SCALES = {
    "": Decimal(1),
    "十": Decimal(10),
    "百": Decimal(100),
    "千": Decimal(1000),
    "万": Decimal(10000),
    "十万": Decimal(100000),
    "百万": Decimal(1000000),
    "千万": Decimal(10000000),
    "亿": Decimal(100000000),
}
_SPACE = r"[ \u3000]*"
_NUMBER = r"[+-]?(?:(?:[0-9]{1,3}(?:,[0-9]{3})+)|[0-9]+)(?:\.[0-9]+)?"
_PREFIX = r"(?:人民币|RMB|CNY|￥)"
_SCALE = r"(?:千万|百万|十万|亿|万|千|百|十)"
_CURRENCY = r"(?:元|人民币|RMB|CNY)"
_ENDPOINT = rf"(?:{_PREFIX}{_SPACE})?{_NUMBER}{_SPACE}(?:{_SCALE})?{_SPACE}(?:{_CURRENCY})?"
_SCALAR = re.compile(
    rf"(?P<prefix>{_PREFIX})?{_SPACE}(?P<number>{_NUMBER}){_SPACE}"
    rf"(?P<scale>{_SCALE})?{_SPACE}(?P<currency>{_CURRENCY})?",
    re.IGNORECASE,
)
_RANGE = re.compile(
    rf"(?P<low>{_ENDPOINT}){_SPACE}(?:-|~|～|至|到|—|–){_SPACE}(?P<high>{_ENDPOINT})", re.IGNORECASE
)

# Detection accepts complete monetary spellings even when approximation cannot
# interpret their currency/unit. Such values remain masked by the renderer.
_DETECTION_CURRENCY = r"(?:人民币|美元|欧元|英镑|日元|RMB|CNY|USD|EUR|GBP|JPY|元|[￥¥$€£])"
_DETECTION_SCALE = r"(?:千万|百万|十万|亿|万|千|百|十|[kK])"
_DETECTION_POINT = (
    rf"(?:{_DETECTION_CURRENCY}{_SPACE})?{_NUMBER}{_SPACE}"
    rf"(?:{_DETECTION_SCALE})?{_SPACE}(?:{_DETECTION_CURRENCY})?"
)
_MONETARY_VALUE = re.compile(
    rf"{_DETECTION_POINT}(?:{_SPACE}[-~～至到—–]{_SPACE}{_DETECTION_POINT})?",
    re.IGNORECASE,
)
_NUMERIC_CONTINUATION = re.compile(
    rf"[.,，/\-~～至到—–]{_SPACE}(?:{_DETECTION_CURRENCY}{_SPACE})?[+\-]?[0-9]",
    re.IGNORECASE,
)


def monetary_value_continues(text: str, end: int) -> bool:
    """Reject a numeric prefix of a larger number, range, date or percentage."""
    tail = text[end:]
    suffix = tail.lstrip(" \t\u3000")
    if not suffix:
        return False
    if suffix[0] in "%％":
        return True
    continuation = _NUMERIC_CONTINUATION.match(suffix)
    if continuation and (
        suffix[0] not in ".,，/" or (end > 0 and text[end - 1].isdigit())
    ):
        return True
    return tail == suffix and (
        suffix[0] in "0123456789万亿千百十元"
        or (suffix[0].isascii() and (suffix[0].isalnum() or suffix[0] == "_"))
    )


def match_monetary_span(text: str, start: int) -> tuple[int, int] | None:
    """Complete a numeric finding at a known monetary field's value position."""
    if not 0 <= start < len(text):
        return None
    # Older context patterns consume a leading sign before their value group.
    if (start and text[start - 1] in "+-−"
            and (start < 2 or text[start - 2] not in "0123456789.万亿千百十元")):
        start -= 1
    currency_before = re.search(
        r"(?<![A-Za-z0-9])(?:RMB|CNY|USD|EUR|GBP|JPY)$", text[:start], re.IGNORECASE,
    )
    if start and (text[start - 1] in "0123456789.,_" or (
        text[start - 1].isascii() and text[start - 1].isalpha() and currency_before is None
    )):
        return None
    # Unicode minus occupies one character, so normalizing it preserves offsets.
    match = _MONETARY_VALUE.match(text.replace("−", "-"), start)
    if match is None:
        return None
    end = match.end()
    while end > start and text[end - 1] in " \t\u3000":
        end -= 1
    if monetary_value_continues(text, end):
        return None
    if re.fullmatch(r"(?:19|20)\d{2}-\d{1,2}", text[start:end]):
        return None
    return start, end


def is_complete_monetary_span(text: str, start: int, end: int) -> bool:
    while start < end and text[start] in " \t\u3000":
        start += 1
    while end > start and text[end - 1] in " \t\u3000":
        end -= 1
    return match_monetary_span(text, start) == (start, end)


@dataclass(frozen=True)
class _Amount:
    number: Decimal
    scale: str
    has_currency: bool
    has_suffix_currency: bool
    has_prefix_currency: bool

    @property
    def value(self) -> Decimal:
        return self.number * _SCALES[self.scale]


def _parse_endpoint(text: str) -> _Amount | None:
    match = _SCALAR.fullmatch(text.strip())
    if match is None:
        return None
    return _Amount(
        Decimal(match["number"].replace(",", "")),
        match["scale"] or "",
        bool(match["prefix"] or match["currency"]),
        bool(match["currency"]),
        bool(match["prefix"]),
    )


_MONETARY_FIELD = (
    r"(?:金额|收入|成本|余额|报价|单价|总价|价格|工资|薪资|薪酬|本金|利息|"
    r"费用|税额|税款|货款|借款|贷款|欠款|应收款|应付款|借方本币|贷方本币|借方|贷方)"
    r"\s*(?:[（(][^（）()\r\n]{1,12}[）)])?\s*"
    r"(?:[:：=]|为|是|约|达|人民币|RMB|CNY|[￥¥$€£]|\s)*$"
)


def has_monetary_generalization_basis(
    text: str, start: int, end: int, *, monetary_source: bool = False,
    monetary_field: str | None = None,
) -> bool:
    """Require monetary evidence before approximating the broader amount class.

    Explicit quantity units are never parsed as money. A unitless amount needs
    either an existing monetary rule/field label or an immediately named money
    field; the model's generic amount label alone is insufficient.
    """
    raw = text[start:end].strip().replace("−", "-")
    if re.search(_DETECTION_CURRENCY, raw, re.IGNORECASE):
        # Recognizable but unsupported currencies still take the renderer's
        # existing masked fallback path, rather than becoming business counts.
        return True
    if _SCALAR.fullmatch(raw) is None and _RANGE.fullmatch(raw) is None:
        return False
    if monetary_source:
        return True
    if monetary_field and re.search(_MONETARY_FIELD, monetary_field, re.IGNORECASE):
        return True
    prefix = text[max(0, start - 64):start]
    return bool(re.search(_MONETARY_FIELD, prefix, re.IGNORECASE))


def _round_amount(value: Decimal, digits: int, rounding: str) -> Decimal:
    if not value:
        return Decimal(0)
    step = Decimal(1).scaleb(value.copy_abs().adjusted() - digits + 1)
    return value.quantize(step, rounding=rounding)


def _format_amount(value: Decimal, *, currency: bool) -> str:
    scale = (
        "亿"
        if value.copy_abs() >= _SCALES["亿"]
        else "万"
        if value.copy_abs() >= _SCALES["万"]
        else ""
    )
    rendered = format(value / _SCALES[scale], "f")
    if "." in rendered:
        rendered = rendered.rstrip("0").rstrip(".")
    if not value:
        rendered = "0"
    return rendered + scale + ("元" if currency else "")


def generalize_amount(raw: str, *, significant_digits: int = 1) -> str | None:
    """Approximate a supported decimal monetary span; unsupported input returns None.

    Bare values retain an unspecified base unit. Explicit CNY/元 is preserved as
    元. Other currencies, percentages, scientific notation and surrounding prose
    are deliberately unsupported. Range endpoints are rounded outwards so the
    resulting interval contains the original interval.
    """
    _validate_digits(significant_digits)
    if not isinstance(raw, str) or not raw.strip() or len(raw) > 256:
        return None
    text = raw.strip().replace("−", "-")
    try:
        with localcontext() as context:
            context.prec = max(40, len(text) + 16)
            scalar = _parse_endpoint(text)
            if scalar is not None:
                rounded = _round_amount(scalar.value, significant_digits, ROUND_HALF_UP)
                return "约" + _format_amount(rounded, currency=scalar.has_currency)
            match = _RANGE.fullmatch(text)
            if match is None:
                return None
            low, high = _parse_endpoint(match["low"]), _parse_endpoint(match["high"])
            if low is None or high is None:
                return None
            # A trailing scale can apply to both endpoints (80-120万元).
            # An explicit endpoint unit, such as 80元, must never be overridden.
            if not low.scale and not low.has_suffix_currency and high.scale:
                if low.has_prefix_currency and high.has_prefix_currency:
                    # Two independently prefixed values are not a shared-unit
                    # abbreviation: ￥80-￥120万 has an explicit base-unit low.
                    return None
                low = _Amount(
                    low.number,
                    high.scale,
                    low.has_currency,
                    low.has_suffix_currency,
                    low.has_prefix_currency,
                )
            elif not high.scale and not high.has_suffix_currency and low.scale:
                if high.has_currency:
                    # A currency prefix on the second endpoint belongs to that
                    # endpoint: ￥120 must not silently become ￥120万.
                    return None
                high = _Amount(
                    high.number,
                    low.scale,
                    high.has_currency,
                    high.has_suffix_currency,
                    high.has_prefix_currency,
                )
            if low.scale != high.scale:
                # Explicit mixed scales need a separately specified conversion
                # policy; retaining the original mask is safer than guessing.
                return None
            if low.value > high.value:
                return None
            floor = _round_amount(low.value, significant_digits, ROUND_FLOOR)
            ceiling = _round_amount(high.value, significant_digits, ROUND_CEILING)
            currency = low.has_currency or high.has_currency
            low_text = _format_amount(floor, currency=currency)
            high_text = _format_amount(ceiling, currency=currency)
            if not currency and bool(re.search(r"[万亿]", low_text)) != bool(
                re.search(r"[万亿]", high_text)
            ):
                # Do not make a bare 80..120000 range look like 80万..20万.
                low_text, high_text = format(floor, "f"), format(ceiling, "f")
                low_text = low_text.rstrip("0").rstrip(".") if "." in low_text else low_text
                high_text = high_text.rstrip("0").rstrip(".") if "." in high_text else high_text
            return "约" + low_text + "～" + high_text
    except InvalidOperation:
        return None


def render_model_text(
    redacted_text: str,
    replacement_map: Mapping[str, str],
    label_by_placeholder: Mapping[str, str],
    config: AmountGeneralizationConfig,
) -> tuple[str, dict[str, int]]:
    """Render only eligible monetary masks once, leaving the exact map untouched.

    The caller supplies trusted category labels and must exclude tokens whose
    original spans also contain nonfinancial protected information. Counts refer
    to occurrences in this rendered text, not distinct values. The returned
    metadata contains no original values or maps.
    """
    eligible = {
        token
        for token in replacement_map
        if token and label_by_placeholder.get(token) in config.labels
    }
    counts = {"generalized_count": 0, "fallback_count": 0}
    if not eligible:
        return redacted_text, counts
    # Match every complete token first. An eligible custom token such as AMT1
    # must not be replaced inside a different token such as <PHONE:AMT1>.
    tokens = [token for token in replacement_map if token]
    pattern = re.compile(
        "|".join(re.escape(token) for token in sorted(tokens, key=len, reverse=True))
    )

    def replace(match: re.Match[str]) -> str:
        if match.group() not in eligible:
            return match.group()
        rendered = generalize_amount(
            replacement_map[match.group()], significant_digits=config.significant_digits
        )
        if rendered is None:
            counts["fallback_count"] += 1
            return match.group()
        counts["generalized_count"] += 1
        return rendered

    return pattern.sub(replace, redacted_text), counts
