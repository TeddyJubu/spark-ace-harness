from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from re import Pattern
from urllib.parse import urlsplit

import yaml

from ..models import DetectionContext, Evidence, Finding
from ..taxonomy import normalize_label

Validator = Callable[[str], bool]

_CREDENTIAL_URI_SCHEMES = frozenset({
    "http", "https", "postgres", "postgresql", "mysql", "mongodb", "mongodb+srv",
    "redis", "amqp", "amqps",
})
_URI_PROSE_DELIMITERS = "，。；！？、\"<>"


def _has_credential_authority(value: str) -> bool:
    """Keep malformed but explicit userinfo protected without boundary authority."""
    _, separator, rest = value.partition("://")
    if not separator:
        return False
    authority = re.split(r"[/?#]", rest, maxsplit=1)[0]
    userinfo, at, hostport = authority.rpartition("@")
    _, colon, password = userinfo.partition(":")
    return bool(at and colon and password and hostport)


def _credential_uri_parts(value: str) -> tuple[int, int, int] | None:
    """Return URI authority offsets only for structurally valid credentials."""
    try:
        parsed = urlsplit(value)
    except ValueError:
        return None
    if parsed.scheme.lower() not in _CREDENTIAL_URI_SCHEMES or not parsed.netloc:
        return None
    authority_start = len(parsed.scheme) + 3
    authority_end = authority_start + len(parsed.netloc)
    if parsed.netloc.count("@") != 1:
        return None
    userinfo, hostport = parsed.netloc.rsplit("@", 1)
    if ":" not in userinfo:
        return None
    username, password = userinfo.split(":", 1)
    if not username or not password or any(
        ch.isspace() or ch in _URI_PROSE_DELIMITERS or ord(ch) < 32 or ord(ch) == 127
        for ch in userinfo
    ):
        return None
    if not hostport or any(
        ch.isspace() or ch in _URI_PROSE_DELIMITERS + ",;'" or ord(ch) < 32 or ord(ch) == 127
        for ch in hostport
    ):
        return None
    try:
        hostname = parsed.hostname
        port = parsed.port
    except ValueError:
        return None
    if not hostname or (port is not None and not 0 <= port <= 65535):
        return None
    credential_start = authority_start
    credential_end = authority_start + len(userinfo)
    return authority_start, authority_end, credential_end - credential_start


def _always(_: str) -> bool:
    return True


def _luhn(value: str) -> bool:
    digits = [int(ch) for ch in value if ch.isdigit()]
    if not 12 <= len(digits) <= 19:
        return False
    checksum = 0
    parity = len(digits) % 2
    for index, digit in enumerate(digits):
        if index % 2 == parity:
            digit *= 2
            if digit > 9:
                digit -= 9
        checksum += digit
    return checksum % 10 == 0


_ID_WEIGHTS = (7, 9, 10, 5, 8, 4, 2, 1, 6, 3, 7, 9, 10, 5, 8, 4, 2)
_ID_CHECKS = "10X98765432"
_USCC_CHARS = "0123456789ABCDEFGHJKLMNPQRTUWXY"
_USCC_WEIGHTS = (1, 3, 9, 27, 19, 26, 16, 17, 20, 29, 25, 13, 8, 24, 10, 30, 28)


def _china_id_checksum(value: str) -> bool:
    normalized = value.upper()
    if not re.fullmatch(r"\d{17}[0-9X]", normalized):
        return False
    total = sum(int(ch) * weight for ch, weight in zip(normalized[:17], _ID_WEIGHTS))
    return normalized[-1] == _ID_CHECKS[total % 11]


def _uscc_checksum(value: str) -> bool:
    normalized = value.upper()
    if not re.fullmatch(r"[0-9A-HJ-NPQRTUWXY]{18}", normalized):
        return False
    lookup = {character: index for index, character in enumerate(_USCC_CHARS)}
    total = sum(
        lookup[character] * weight for character, weight in zip(normalized[:17], _USCC_WEIGHTS)
    )
    expected = _USCC_CHARS[(31 - total % 31) % 31]
    return normalized[-1] == expected


@dataclass(frozen=True)
class Rule:
    name: str
    label: str
    pattern: Pattern[str]
    score: float
    validator: Validator = _always
    attributes: dict[str, object] | None = None
    redact_group: int | str = 0


DEFAULT_RULES: tuple[Rule, ...] = (
    Rule(
        "explicit_personal_mobile",
        "private_phone",
        re.compile(
            r"(?<![\w])(?:个人手机(?:号|号码)|联系人手机(?:号|号码))"
            r"[\"']?[ \t]*[:=：][ \t]*[\"']?"
            r"(?P<value>(?:\+86[ \t-]?)?1[3-9]\d(?:[ \t-]?\d){8})(?!\d)"
        ),
        0.99,
        attributes={"explicit_personal_field": True},
        redact_group="value",
    ),
    Rule(
        "explicit_personal_email",
        "private_email",
        re.compile(
            r"(?<![\w])(?:个人(?:电子)?邮箱|联系人(?:电子)?邮箱)"
            r"[\"']?[ \t]*[:=：][ \t]*[\"']?"
            r"(?P<value>[A-Za-z0-9][A-Za-z0-9._%+-]{0,63}@"
            r"(?:[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?\.)+[A-Za-z]{2,63})"
        ),
        0.99,
        attributes={"explicit_personal_field": True},
        redact_group="value",
    ),
    Rule(
        "china_id",
        "government_id",
        re.compile(r"(?<!\d)\d{17}[0-9Xx](?!\w)"),
        0.999,
        _china_id_checksum,
        {"checksum_valid": True},
    ),
    Rule(
        "bank_card",
        "bank_card",
        re.compile(
            r"(?:银行卡(?:号|号码)?|信用卡(?:号|号码)?|借记卡(?:号|号码)?|卡号)"
            r"\s*[:=：]?\s*[\"']?(?P<value>\d(?:[ -]?\d){11,18})(?!\d)"
        ),
        0.98,
        _luhn,
        {"checksum_valid": True},
        redact_group="value",
    ),
    Rule(
        "bank_account_context",
        "account_number",
        re.compile(
            r"(?:银行账号|银行账户|收款账号|结算账户|对公账户)\s*[:=：]?\s*"
            r"[\"']?(?P<value>\d(?:[ -]?\d){5,31})[\"']?"
        ),
        0.96,
        redact_group="value",
    ),
    Rule(
        "login_account",
        "login_account",
        re.compile(
            r"(?i)(?:(?<!银行)(?<!收款)(?<!结算)(?<!对公)(?:登录)?账号|"
            r"用户名|登录名|username|login(?:[_-]?(?:name|id|account))?)\s*[:=：]\s*"
            r"[\"']?(?P<value>[A-Za-z0-9\u4e00-\u9fff@._-]{2,64})[\"']?"
        ),
        0.94,
        redact_group="value",
    ),
    Rule(
        "openai_style_key",
        "secret",
        re.compile(r"(?<![A-Za-z0-9])sk-[A-Za-z0-9_-]{16,}(?![A-Za-z0-9])"),
        0.995,
    ),
    Rule(
        "aws_access_key",
        "secret",
        re.compile(r"(?<![A-Z0-9])(?:AKIA|ASIA)[A-Z0-9]{16}(?![A-Z0-9])"),
        0.995,
    ),
    Rule(
        "assigned_secret",
        "secret",
        re.compile(
            r"(?i)(?:(?:api[_-]?key|access[_-]?token|client[_-]?secret|password|passwd|"
            r"密码|口令|访问令牌|令牌|密钥)\s*[:=：]\s*)"
            r"[\"']?(?P<value>[^\s,，;；。！？\"'<>]{6,256})[\"']?"
        ),
        0.93,
        redact_group="value",
    ),
    Rule(
        "bearer_token",
        "secret",
        re.compile(r"(?i)(?<![A-Za-z0-9])Bearer\s+(?P<value>[A-Za-z0-9._~+/-]{12,}=*)"),
        0.98,
        redact_group="value",
    ),
    Rule(
        "jwt",
        "secret",
        re.compile(
            r"(?<![A-Za-z0-9_-])eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}(?![A-Za-z0-9_-])"
        ),
        0.98,
    ),
    Rule(
        "private_key_pem",
        "secret",
        re.compile(
            r"-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----[\s\S]*?"
            r"-----END (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----"
        ),
        0.999,
    ),
    Rule(
        "private_url_credentials",
        "secret",
        re.compile(
            r"(?i)(?<![A-Za-z0-9_])(?:https?|postgres(?:ql)?|mysql|mongodb(?:\+srv)?|redis|amqps?)://"
            # RFC userinfo sub-delimiters (e.g. ; , ') can be part of a password;
            # path/query separators and prose delimiters cannot precede its @.
            r"[^\s/?#，。；！？、\"<>]+@[^\s,;，。；！？、\"'<>]+"
        ),
        0.99,
        attributes={"structured_uri": True, "boundary_kind": "credential_uri"},
    ),
)


VALIDATORS: dict[str, Validator] = {
    "none": _always,
    "luhn": _luhn,
    "china_id_checksum": _china_id_checksum,
    "uscc_checksum": _uscc_checksum,
}


# Only confirmed account/credential roles, safety-priority identity roles and
# explicitly personal contact fields may bypass the LLM visibility decision.
# organization_identifier is the existing alias for tax/social-credit IDs here;
# it does not authorize broad organization-registration or property rules.
_IDENTITY_RULE_LABELS = frozenset({
    "government_id", "organization_identifier", "vehicle_plate",
})
_PERSONAL_CONTACT_RULE_LABELS = frozenset({"private_phone", "private_email"})
_PLACEHOLDER = re.compile(r"<[^<>\r\n]+:\d+>|\[\[PG_[^\r\n]*?\]\]|\{MASKED_[^{}\r\n]+\}")
_MASK_RUN = re.compile(r"[*×●•]{3,}")
_NON_VALUES = frozenset({
    "null", "none", "nil", "undefined", "true", "false", "n/a", "redacted", "masked",
    "已脱敏", "已掩码", "已隐藏",
})


def _is_concrete_value(value: str, label: str) -> bool:
    value = value.strip()
    if not value or value.lower() in _NON_VALUES:
        return False
    if re.match(r"(?:仅(?:显示|保留)?)?(?:尾号|尾数)\s*[:：]?\s*\d", value):
        return False
    if label in _IDENTITY_RULE_LABELS and re.search(r"[XxＸｘ]{3,}", value):
        return False
    if re.fullmatch(r"\[(?:REDACTED|MASKED)\]", value, re.IGNORECASE):
        return False
    if _MASK_RUN.search(value) or re.fullmatch(r"[xXＸｘ*×●•.\s]+", value):
        return False
    return re.fullmatch(r"<[^<>]+>|\$\{[^{}]+\}|\{\{[^{}]+\}\}", value) is None


def _complete_value(text: str, start: int, end: int, label: str) -> bool:
    """Reject prefixes of masked/longer tokens, without assigning visibility."""
    value = text[start:end]
    tail = text[end:]
    # Pattern length limits and masks must not turn a token into a valid prefix.
    # Sentence-final punctuation is not an account continuation.
    if (tail and re.match(r"[A-Za-z0-9_@.*×●•Ｘｘ-]", tail)
            and not (tail[0] == "." and (len(tail) == 1 or tail[1].isspace()))):
        return False
    if start and value[0].isascii() and value[0].isalnum():
        preceding = text[start - 1]
        if preceding.isascii() and (preceding.isalnum() or preceding in "_@*×●•"):
            return False
    if re.match(r"[ \t]*[*×●•]{3,}", tail):
        return False
    if label in _PERSONAL_CONTACT_RULE_LABELS:
        # A personal field does not make an incomplete URL/email prefix or one
        # number from an undelimited numeric sequence a complete contact value.
        if tail.startswith(("+", "%", "/", "?", "#")):
            return False
        if label == "private_phone" and re.match(r"[ \t-]+\d", tail):
            return False
    return not (
        normalize_label(label) == "account"
        and re.fullmatch(r"[\d -]+", value)
        and re.match(r"[ -]+\d", tail)
    )


class RulesDetector:
    name = "rules"
    version = "3"

    def __init__(self, rules: tuple[Rule, ...] = DEFAULT_RULES) -> None:
        for rule in rules:
            if normalize_label(rule.label) not in {"account", "secret"} and (
                rule.label not in _IDENTITY_RULE_LABELS
                and rule.label not in _PERSONAL_CONTACT_RULE_LABELS
            ):
                raise ValueError(
                    f"Rule {rule.name!r}: label {rule.label!r} requires contextual "
                    "public/private detection; regex may only protect accounts, "
                    "secrets, government IDs, tax/credit IDs, vehicle plates "
                    "and explicitly personal phone/email fields"
                )
        self._rules = rules

    @classmethod
    def from_yaml(cls, path: str | Path | None) -> RulesDetector:
        """Load safe declarative regex rules in addition to built-in rules."""
        if path is None:
            return cls()
        file_path = Path(path)
        if not file_path.is_file():
            raise FileNotFoundError(f"Custom rule file does not exist: {file_path}")
        payload = yaml.safe_load(file_path.read_text(encoding="utf-8")) or []
        if isinstance(payload, dict):
            payload = payload.get("rules", [])
        if not isinstance(payload, list):
            raise TypeError("Custom rules YAML must contain a list or a rules list")
        custom: list[Rule] = []
        for index, item in enumerate(payload):
            if not isinstance(item, dict):
                raise TypeError(f"Custom rule {index} must be an object")
            name = str(item.get("name", "")).strip()
            label = str(item.get("label", "")).strip()
            expression = str(item.get("pattern", ""))
            if not name or not label or not expression:
                raise ValueError(f"Custom rule {index} requires name, label and pattern")
            flag_names = item.get("flags", [])
            if not isinstance(flag_names, list):
                raise TypeError(f"Custom rule {name!r} flags must be a list")
            flags = 0
            for flag_name in flag_names:
                normalized = str(flag_name).lower()
                if normalized in {"ignorecase", "i"}:
                    flags |= re.IGNORECASE
                elif normalized in {"multiline", "m"}:
                    flags |= re.MULTILINE
                else:
                    raise ValueError(f"Unsupported regex flag {flag_name!r} in rule {name!r}")
            validator_name = str(item.get("validator", "none"))
            validator = VALIDATORS.get(validator_name)
            if validator is None:
                raise ValueError(
                    f"Unsupported validator {validator_name!r}; known: {sorted(VALIDATORS)}"
                )
            score = float(item.get("score", 0.9))
            if not 0 <= score <= 1:
                raise ValueError(f"Custom rule {name!r} score must be between 0 and 1")
            attributes = item.get("attributes") or {}
            if not isinstance(attributes, dict):
                raise TypeError(f"Custom rule {name!r} attributes must be an object")
            compiled_pattern = re.compile(expression, flags)
            redact_group: int | str = item.get("redact_group", 0)
            if isinstance(redact_group, bool) or not isinstance(redact_group, (int, str)):
                raise TypeError(f"Custom rule {name!r} redact_group must be int or string")
            if isinstance(redact_group, int):
                if not 0 <= redact_group <= compiled_pattern.groups:
                    raise ValueError(f"Custom rule {name!r} redact_group is out of range")
            elif redact_group not in compiled_pattern.groupindex:
                raise ValueError(f"Custom rule {name!r} has no named group {redact_group!r}")
            custom.append(
                Rule(
                    name=name,
                    label=label,
                    pattern=compiled_pattern,
                    score=score,
                    validator=validator,
                    attributes={str(key): value for key, value in attributes.items()},
                    redact_group=redact_group,
                )
            )
        return cls((*DEFAULT_RULES, *custom))

    async def detect(
        self, text: str, *, context: DetectionContext | None = None
    ) -> list[Finding]:
        if not text or (context is not None and context.excluded):
            return []
        placeholder_spans = [match.span() for match in _PLACEHOLDER.finditer(text)]
        findings: list[Finding] = []
        for rule in self._rules:
            for match in rule.pattern.finditer(text):
                value = match.group(rule.redact_group)
                if not _is_concrete_value(value, rule.label) or not rule.validator(value):
                    continue
                rule_attributes = {"rule": rule.name, **(rule.attributes or {})}
                if rule_attributes.get("structured_uri"):
                    parsed = _credential_uri_parts(value)
                    if parsed is None:
                        if not _has_credential_authority(value):
                            continue
                        rule_attributes.update({
                            "structured_uri": False,
                            "boundary_kind": "credential_uri_unverified",
                        })
                    else:
                        authority_start, authority_end, credential_length = parsed
                        value_start = match.start(rule.redact_group)
                        rule_attributes.update({
                            "uri_authority_start": value_start + authority_start,
                            "uri_authority_end": value_start + authority_end,
                            "credential_start": value_start + authority_start,
                            "credential_end": value_start + authority_start + credential_length,
                        })
                start, end = match.span(rule.redact_group)
                if any(start < mask_end and end > mask_start for mask_start, mask_end in placeholder_spans):
                    continue
                if not _complete_value(text, start, end, rule.label):
                    continue
                findings.append(
                    Finding(
                        label=rule.label,
                        start=start,
                        end=end,
                        evidences=(
                            Evidence(
                                detector=self.name,
                                detector_version=self.version,
                                score=rule.score,
                                attributes={
                                    **rule_attributes,
                                    "always_sensitive": True,
                                },
                            ),
                        ),
                    )
                )
        return findings
