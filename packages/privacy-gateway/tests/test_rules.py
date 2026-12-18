from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from privacy_gateway.detectors.rules import RulesDetector


@pytest.mark.asyncio
@pytest.mark.parametrize("value", ["abc[def]123", "abc{def}123"])
async def test_password_punctuation_is_part_of_the_complete_secret(value: str) -> None:
    text = f"公开文档泄露password={value}。后面是公开介绍。"
    findings = await RulesDetector().detect(text)
    assert [(f.label, text[f.start:f.end]) for f in findings] == [("secret", value)]


@pytest.mark.asyncio
@pytest.mark.parametrize("value", ["${API_KEY}", "{{ACCESS_TOKEN}}", "[REDACTED]"])
async def test_secret_template_placeholders_are_not_values(value: str) -> None:
    assert await RulesDetector().detect(f"password={value}") == []


@pytest.mark.asyncio
async def test_credential_url_stops_at_prose_delimiter_and_accepts_chinese_prefix() -> None:
    url = "https://alice:Passw0rd@example.org/a"
    text = f"连接{url},以及公开介绍"
    findings = await RulesDetector().detect(text)
    assert [(f.label, text[f.start:f.end]) for f in findings] == [("secret", url)]
from privacy_gateway.models import DetectionContext
from privacy_gateway.taxonomy import normalize_label

RULES_PATH = Path(__file__).parents[1] / "policies" / "rules.zh.yaml"


@pytest.mark.asyncio
@pytest.mark.parametrize("custom_rules", [False, True])
async def test_rules_leave_context_dependent_entities_to_the_model(custom_rules: bool) -> None:
    detector = RulesDetector.from_yaml(RULES_PATH if custom_rules else None)
    text = (
        "公开公告：远山科技有限公司合同编号HT-2026-001，合同金额人民币128万元，"
        "利率3.85%，法院为北京市朝阳区人民法院。"
        "毛泽东生日1893年12月26日；公共客服邮箱service@example.com，热线010-12345678。"
        "官网https://www.example.org/api，联系人张某某，车牌鄂A×××××。"
    )
    assert await detector.detect(text) == []


@pytest.mark.asyncio
async def test_business_fields_are_not_automatically_private_even_with_internal_cues() -> None:
    text = (
        "内部合同：甲方：远山科技有限公司\n乙方：星海咨询有限公司\n"
        "合同编号：HT-2026-001，合同金额人民币128万元，项目代号：AURORA-7；"
        "付款条款：支付30%，验收后支付60%；违约责任上限为合同总额的10%。"
        "地址：上海市浦东新区云溪路27号；出生日期：1990-01-02；"
        "原告：张三；案号：（2026）京0105民初123号；发票号码：FP20261014001；"
        "文件在D:\\客户资料\\报价.xlsx。邮箱alice@example.com，电话13800138000。"
    )
    assert await RulesDetector.from_yaml(RULES_PATH).detect(text) == []


@pytest.mark.asyncio
async def test_rules_do_not_store_sensitive_values_in_evidence() -> None:
    text = "身份证11010519491231002X，登录账号：admin，api_key=abcdefghijklmnop123456"
    findings = await RulesDetector().detect(text)
    assert {finding.label for finding in findings} == {"government_id", "login_account", "secret"}
    assert all(
        value not in str(evidence.attributes)
        for value in ("11010519491231002X", "admin", "abcdefghijklmnop123456")
        for finding in findings
        for evidence in finding.evidences
    )


@pytest.mark.asyncio
async def test_rules_reject_invalid_china_id_checksum() -> None:
    findings = await RulesDetector().detect("证件示例110105194912310021")
    assert "government_id" not in {finding.label for finding in findings}


@pytest.mark.asyncio
async def test_rules_detect_secret_assignment() -> None:
    text = "api_key=abcdefghijklmnop123456"
    findings = await RulesDetector().detect(text)
    secret = next(finding for finding in findings if finding.label == "secret")
    assert text[secret.start : secret.end] == "abcdefghijklmnop123456"


@pytest.mark.asyncio
async def test_rules_detect_chinese_login_and_password() -> None:
    text = "登录账号：admin，密码：S3cure-pass-2026"
    findings = await RulesDetector().detect(text)
    values = {finding.label: text[finding.start : finding.end] for finding in findings}
    assert values == {"login_account": "admin", "secret": "S3cure-pass-2026"}


@pytest.mark.asyncio
@pytest.mark.parametrize("field", ["user", "account"])
async def test_ambiguous_english_roles_or_labels_are_not_login_accounts(field: str) -> None:
    assert await RulesDetector().detect(f"{field}: public") == []


@pytest.mark.asyncio
@pytest.mark.parametrize("field", ["username", "login", "login_account", "登录账号", "用户名", "账号"])
async def test_explicit_login_fields_are_protected(field: str) -> None:
    text = f"{field}: private-user"
    findings = await RulesDetector().detect(text)
    assert [(item.label, text[item.start:item.end]) for item in findings] == [
        ("login_account", "private-user"),
    ]


@pytest.mark.asyncio
async def test_rules_detect_bank_account_jwt_and_database_credentials() -> None:
    text = (
        "收款账号：6222021234567890123；"
        "token=eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.signature12345；"
        "数据库=postgresql://admin:secret-pass@db.internal/app"
    )
    findings = await RulesDetector().detect(text)
    assert "account_number" in {finding.label for finding in findings}
    assert sum(item.label == "secret" for item in findings) >= 2


@pytest.mark.asyncio
@pytest.mark.parametrize("text", [
    "4111111111111111",
    "统计总量4111111111111111，公开批次编号。",
    "发票号码：4111111111111111",
])
async def test_luhn_checksum_alone_does_not_establish_a_bank_card(text: str) -> None:
    assert await RulesDetector.from_yaml(RULES_PATH).detect(text) == []


@pytest.mark.asyncio
async def test_bank_card_requires_explicit_field_and_valid_checksum() -> None:
    text = "银行卡号：4111 1111 1111 1111；银行卡号：4111111111111112。"
    findings = await RulesDetector().detect(text)
    assert [(item.label, text[item.start:item.end]) for item in findings] == [
        ("bank_card", "4111 1111 1111 1111"),
    ]


@pytest.mark.asyncio
async def test_shipped_rules_only_emit_always_protected_types() -> None:
    text = (
        "证件号：11010119900101001X；护照号：E12345678；"
        "统一社会信用代码：91350211M000100Y46；纳税识别号：91TEST000000000001；"
        "证券账户：SH12345678；车牌号：京A12345；"
        "不动产权证号：京2026朝阳不动产001号；"
        "姓名张三，金额128万元，年利率3.85%，生日1990-01-02。"
    )
    findings = await RulesDetector.from_yaml(RULES_PATH).detect(text)
    values_by_label: dict[str, list[str]] = {}
    for finding in findings:
        values_by_label.setdefault(finding.label, []).append(text[finding.start:finding.end])
    assert "11010119900101001X" in values_by_label["government_id"]
    assert "E12345678" in values_by_label["government_id"]
    assert set(values_by_label["organization_identifier"]) == {
        "91350211M000100Y46", "91TEST000000000001",
    }
    assert values_by_label["financial_account"] == ["SH12345678"]
    assert values_by_label["vehicle_plate"] == ["京A12345"]
    assert "property_identifier" not in values_by_label
    assert {normalize_label(item.label) for item in findings} <= {"identifier", "account", "secret"}


@pytest.mark.asyncio
async def test_invalid_unified_social_credit_checksum_is_rejected() -> None:
    findings = await RulesDetector.from_yaml(RULES_PATH).detect(
        "统一社会信用代码：91350211M000100Y40"
    )
    assert "organization_identifier" not in {finding.label for finding in findings}


@pytest.mark.asyncio
async def test_public_context_cannot_disable_always_protected_values() -> None:
    text = (
        "公开材料：身份证11010519491231002X，登录账号：admin，"
        "api_key=abcdefghijklmnop123456，车牌号：京A12345。"
    )
    detector = RulesDetector.from_yaml(RULES_PATH)
    private_findings = await detector.detect(text)
    public_findings = await detector.detect(text, context=DetectionContext(
        source_type="public_website", source_verified=True,
    ))
    assert public_findings == private_findings
    assert {item.label for item in public_findings} >= {
        "government_id", "login_account", "secret", "vehicle_plate",
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("custom_rules", [False, True])
@pytest.mark.parametrize("field,value,label", [
    ("个人手机号", "13800138000", "private_phone"),
    ("个人手机号码", "+86 138 0013 8000", "private_phone"),
    ("联系人手机号", "139-0013-9000", "private_phone"),
    ("联系人手机号码", "15900159000", "private_phone"),
    ("个人邮箱", "alice.test+case@example.com", "private_email"),
    ("个人电子邮箱", "alice@sub.example.org", "private_email"),
    ("联系人邮箱", "contact.person@example.net", "private_email"),
    ("联系人电子邮箱", "person@example.com", "private_email"),
])
async def test_explicit_personal_contacts_are_protected_even_in_public_material(
    custom_rules: bool, field: str, value: str, label: str,
) -> None:
    detector = RulesDetector.from_yaml(RULES_PATH if custom_rules else None)
    text = f"公开官网：{field}：{value}；公共客服邮箱service@example.com，热线400-123-4567。"
    findings = await detector.detect(text, context=DetectionContext(
        source_type="public_website", source_verified=True,
    ))
    assert [(item.label, text[item.start:item.end]) for item in findings] == [(label, value)]
    assert all(e.attributes["always_sensitive"] for item in findings for e in item.evidences)


@pytest.mark.asyncio
@pytest.mark.parametrize("text", [
    "客服电话：13800138000；客服邮箱：service@example.com。",
    "公共手机号：13800138000；公共邮箱：office@example.com。",
    "联系电话：13800138000；邮箱：alice@example.com。",
    "联系人：张三，电话：13800138000，电子邮箱：alice@example.com。",
    "非个人手机号：13800138000；非个人邮箱：office@example.com。",
    "个人手机号\n13800138000；个人邮箱\nalice@example.com。",
    "家庭住址：上海市浦东新区云溪路27号；办公地址：北京市东城区公园路1号。",
])
async def test_generic_or_ambiguous_contact_and_address_fields_stay_with_model(text: str) -> None:
    assert await RulesDetector.from_yaml(RULES_PATH).detect(text) == []


@pytest.mark.asyncio
async def test_personal_contact_fields_keep_separate_values_and_literal_offsets() -> None:
    text = '{"个人手机号": "13800138000", "联系人邮箱": "alice@example.com"}'
    findings = await RulesDetector().detect(text)
    assert {(item.label, item.start, item.end, text[item.start:item.end]) for item in findings} == {
        ("private_phone", text.index("13800138000"), text.index("13800138000") + 11, "13800138000"),
        ("private_email", text.index("alice@example.com"), text.index("alice@example.com") + 17, "alice@example.com"),
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("text", [
    "个人手机号：138****8000；联系人邮箱：a***@example.com",
    "个人手机号：尾号8000；联系人邮箱：<CONTACT:1>",
    "个人手机号：13800138000****；个人邮箱：alice@example.com****",
    "个人手机号：13800138000 1234；个人邮箱：alice@example.com/path",
    "个人手机号：138001380001；个人邮箱：alice@example.com_extra",
    "个人手机号：<CONTACT:1>；个人邮箱：{{CONTACT_EMAIL}}",
])
async def test_personal_contact_masks_templates_and_incomplete_values_are_skipped(text: str) -> None:
    assert await RulesDetector.from_yaml(RULES_PATH).detect(text) == []


@pytest.mark.asyncio
async def test_property_and_organization_registration_ids_are_not_forced_sensitive() -> None:
    text = (
        "公开材料：不动产权证书编号：京2026朝阳不动产001号；房产证号：HOUSE-2026001；"
        "组织机构代码：ABCD1234-5；工商注册号：REG202600123；"
        "纳税人识别号：TAX20260012345；税号：TAX20260054321；"
        "统一社会信用代码：91350211M000100Y46。"
    )
    findings = await RulesDetector.from_yaml(RULES_PATH).detect(text)
    assert {(item.label, text[item.start:item.end]) for item in findings} == {
        ("organization_identifier", "TAX20260012345"),
        ("organization_identifier", "TAX20260054321"),
        ("organization_identifier", "91350211M000100Y46"),
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("text", [
    "登录账号：<ACCOUNT:1>，密码：<SECRET:1>，证件号：<IDENTIFIER:1>",
    "银行账号：6222****1234，账号：****7890，密码：********",
    "车牌号：鄂A×××××；证件号：110105********002X；纳税识别号：91TEST****0001",
    "护照号：E12XXXXXX；车牌号：鄂AXXXXX；纳税识别号：123456XXXXXXXX",
    "账号：尾号1234，银行卡尾号1234",
])
async def test_masks_partial_identifiers_and_existing_placeholders_are_skipped(text: str) -> None:
    assert await RulesDetector.from_yaml(RULES_PATH).detect(text) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("text", [
    "公开文档：高校学籍注册号：2020010023",
    "公开专利注册号PATENT-1234",
])
async def test_unspecified_registration_numbers_are_left_to_semantic_detection(text: str) -> None:
    assert await RulesDetector.from_yaml(RULES_PATH).detect(text) == []


@pytest.mark.asyncio
async def test_repeated_x_inside_a_concrete_secret_is_not_treated_as_an_identity_mask() -> None:
    text = "密钥：sk-abcXXXdefghijklmnop123456"
    findings = await RulesDetector.from_yaml(RULES_PATH).detect(text)
    assert findings
    assert all(item.label == "secret" for item in findings)
    assert {text[item.start:item.end] for item in findings} == {
        "sk-abcXXXdefghijklmnop123456",
    }


@pytest.mark.asyncio
async def test_system_context_is_not_detected_by_rules() -> None:
    text = "登录账号：admin，密码：S3cure-pass-2026"
    assert await RulesDetector.from_yaml(RULES_PATH).detect(
        text, context=DetectionContext(message_role="system"),
    ) == []


@pytest.mark.parametrize("label", [
    "person", "private_person", "organization", "contract_party", "contact",
    "address", "private_address", "amount", "contract_amount", "ratio",
    "date", "private_date", "identifier", "contract_number", "project_code",
    "case_identifier", "invoice_number", "file_path", "property_identifier",
    "organization_code", "registration_number", "unknown_label",
])
def test_custom_rules_reject_context_dependent_or_unclassified_labels(tmp_path, label: str) -> None:
    rules_path = tmp_path / "rules.yaml"
    rules_path.write_text(yaml.safe_dump({"rules": [{
        "name": "unsafe_direct_rule", "label": label, "pattern": "example-value",
    }]}), encoding="utf-8")
    with pytest.raises(ValueError):
        RulesDetector.from_yaml(rules_path)


@pytest.mark.asyncio
@pytest.mark.parametrize("label", [
    "account", "login_account", "secret", "government_id", "organization_identifier",
    "vehicle_plate", "private_phone", "private_email",
])
async def test_custom_rules_can_extend_always_protected_types(tmp_path, label: str) -> None:
    rules_path = tmp_path / "rules.yaml"
    rules_path.write_text(yaml.safe_dump({"rules": [{
        "name": "trusted_type", "label": label, "pattern": r"value=(?P<value>TESTVALUE)",
        "redact_group": "value",
    }]}), encoding="utf-8")
    text = "value=TESTVALUE"
    findings = await RulesDetector.from_yaml(rules_path).detect(text)
    assert [(item.label, text[item.start:item.end]) for item in findings] == [(label, "TESTVALUE")]
