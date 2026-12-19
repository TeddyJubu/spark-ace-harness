"""Read an attachment and call PrivacyRedactionService without the API server.

The gateway API is not started and no HTTP request is sent to /v1/redact. The
local_llm detector may still make its own request to the configured model endpoint.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from uuid import uuid4

from attachment_reader import AttachmentTextError, extract_text, redact_extracted_text

from privacy_gateway.amount_generalization import (
    DEFAULT_AMOUNT_GENERALIZATION,
    FINANCIAL_LABELS,
    AmountGeneralizationConfig,
)
from privacy_gateway.config import Settings
from privacy_gateway.runtime import build_service


async def redact_attachment(
    attachment: Path,
    *,
    dictionary_path: Path | None,
    tenant: str,
    amount_generalization: AmountGeneralizationConfig | None = DEFAULT_AMOUNT_GENERALIZATION,
) -> tuple[dict[str, object], set[str]]:
    settings = Settings.load()
    service, configured_detectors = build_service(
        settings,
        dictionary_path=dictionary_path,
    )
    try:
        text = extract_text(attachment)
        body = await redact_extracted_text(
            text, service, tenant=tenant, format_hint=attachment.suffix.lower(),
            request_id=f"direct-{uuid4().hex}",
            amount_generalization=amount_generalization,
        )
        return body, configured_detectors
    finally:
        await service.close()


def build_parser() -> argparse.ArgumentParser:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description=(
            "Extract one attachment and call PrivacyRedactionService directly; "
            "the gateway API server is not required."
        )
    )
    parser.add_argument("attachment", type=Path, help=".txt/.md/.csv/.tsv/.xlsx file")
    parser.add_argument(
        "--dictionary",
        type=Path,
        default=project_root / "policies" / "dictionary.example.yaml",
        help="Dictionary YAML (default: policies/dictionary.example.yaml)",
    )
    parser.add_argument("--tenant", default="default", help="Policy tenant value")
    parser.add_argument(
        "--output",
        type=Path,
        help="UTF-8 output file (model_text by default; redacted_text with --no-generalize-amounts)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print text, summary and findings as JSON instead of plain text",
    )
    parser.add_argument(
        "--generalize-amounts",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Approximate monetary values for model use (default: enabled)",
    )
    parser.add_argument(
        "--amount-significant-digits",
        type=int,
        choices=range(1, 7),
        help="Significant digits for approximate amounts (default: 1)",
    )
    parser.add_argument(
        "--amount-labels",
        nargs="+",
        choices=sorted(FINANCIAL_LABELS),
        help="Monetary labels to generalize (default: all monetary labels)",
    )
    parser.add_argument(
        "--show-map",
        action="store_true",
        help="Include replacement_map in --json output; contains original sensitive values",
    )
    return parser


async def _run(args: argparse.Namespace) -> int:
    attachment = args.attachment.expanduser().resolve()
    dictionary = args.dictionary.expanduser().resolve() if args.dictionary else None
    if not args.generalize_amounts and (
        args.amount_significant_digits is not None or args.amount_labels is not None
    ):
        raise ValueError("Amount options cannot be used with --no-generalize-amounts")
    generalization = None
    if args.generalize_amounts:
        options = {"significant_digits": args.amount_significant_digits or 1}
        if args.amount_labels is not None:
            options["labels"] = frozenset(args.amount_labels)
        generalization = AmountGeneralizationConfig(**options)
    body, configured_detectors = await redact_attachment(
        attachment,
        dictionary_path=dictionary,
        tenant=args.tenant,
        amount_generalization=generalization,
    )
    redacted_text = str(body["redacted_text"])
    output_text = str(body["model_text"]) if generalization is not None else redacted_text
    if args.output:
        output = args.output.expanduser().resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(output_text, encoding="utf-8")

    findings = body.get("findings", [])
    used_detectors = sorted(
        {
            detector
            for finding in findings
            if isinstance(finding, dict)
            for detector in finding.get("detectors", [])
        }
    )
    print(
        f"检测器：已配置={','.join(sorted(configured_detectors)) or 'none'}；"
        f"实际命中={','.join(used_detectors) or 'none'}",
        file=sys.stderr,
    )
    if args.json:
        result = {
            "redacted_text": redacted_text,
            "configured_detectors": sorted(configured_detectors),
            "used_detectors": used_detectors,
            "summary": body.get("summary", {}),
            "findings": findings,
        }
        if args.show_map:
            result["replacement_map"] = body.get("replacement_map", {})
        if generalization is not None:
            result["model_text"] = output_text
            result["amount_generalization"] = body.get("amount_generalization", {})
        sys.stdout.write(json.dumps(result, ensure_ascii=False, indent=2))
        sys.stdout.write("\n")
    else:
        sys.stdout.write(output_text)
        if not output_text.endswith("\n"):
            sys.stdout.write("\n")
    return 0


def main() -> int:
    args = build_parser().parse_args()
    try:
        return asyncio.run(_run(args))
    except (AttachmentTextError, OSError, RuntimeError, TypeError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
