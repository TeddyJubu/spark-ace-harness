from __future__ import annotations

from dataclasses import replace

from .models import Finding

SENSITIVE_LABELS = (
    "person",
    "organization",
    "contact",
    "address",
    "identifier",
    "account",
    "secret",
    "amount",
    "ratio",
    "date",
)

CONTROL_LABELS = frozenset({"public_information", "job_title"})

# Apply the same exclusions to model values and rule-derived aliases.
GENERIC_ORGANIZATION_VALUES = frozenset({
    "公司", "本公司", "该公司", "集团", "本集团", "该集团", "银行",
    "证券公司", "基金管理公司", "客户", "客户方", "供应商", "项目", "董事会", "公告",
})

LABEL_FAMILIES: dict[str, str] = {
    "private_person": "person",
    "legal_participant": "person",
    "organization_name": "organization",
    "customer_supplier": "organization",
    "related_party": "organization",
    "contract_party": "organization",
    "private_email": "contact",
    "private_phone": "contact",
    "private_url": "contact",
    "private_address": "address",
    "organization_address": "address",
    "geographic_location": "address",
    "government_id": "identifier",
    "medical_record_number": "identifier",
    "organization_identifier": "identifier",
    "project_code": "identifier",
    "contract_number": "identifier",
    "unique_transaction_id": "identifier",
    "invoice_number": "identifier",
    "case_identifier": "identifier",
    "vehicle_plate": "identifier",
    "property_identifier": "identifier",
    "file_path": "identifier",
    "account_number": "account",
    "login_account": "account",
    "financial_account": "account",
    "bank_card": "account",
    "unpublished_revenue": "amount",
    "salary": "amount",
    "contract_amount": "amount",
    "price": "amount",
    "financial_amount": "amount",
    "sensitive_business_metric": "ratio",
    "payment_percentage": "ratio",
    "liability_percentage": "ratio",
    "private_date": "date",
}

AMOUNT_SOURCE_LABELS = frozenset(
    {"amount", "unpublished_revenue", "salary", "contract_amount", "price", "financial_amount"}
)


def normalize_label(label: str) -> str:
    return LABEL_FAMILIES.get(label, label)


def normalize_finding(finding: Finding) -> Finding:
    normalized_label = normalize_label(finding.label)
    if normalized_label == finding.label:
        return finding
    evidences = tuple(
        replace(
            evidence,
            attributes={**evidence.attributes, "source_label": finding.label},
        )
        for evidence in finding.evidences
    )
    return replace(finding, label=normalized_label, evidences=evidences)


def source_labels(finding: Finding) -> set[str]:
    labels = {finding.label}
    labels.update(
        str(source_label)
        for evidence in finding.evidences
        if (source_label := evidence.attributes.get("source_label")) is not None
    )
    return labels
