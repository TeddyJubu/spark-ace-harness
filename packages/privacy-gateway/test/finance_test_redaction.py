"""Redact finance_test_1000.jsonl and export to Excel."""
import asyncio
import json
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from privacy_gateway.config import Settings
from privacy_gateway.runtime import build_service


async def main():
    input_file = Path(r"data/finance_test_1000.jsonl")
    output_file = Path(r"results/finance_test_1000_redacted.xlsx")

    if not input_file.exists():
        print(f"❌ 输入文件不存在: {input_file}")
        return

    print(f"📁 读取输入文件: {input_file}")

    # Load data
    records = []
    with open(input_file, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
                records.append(record)
            except json.JSONDecodeError as e:
                print(f"⚠️  行 {line_num} JSON 解析失败: {e}")

    print(f"✓ 已加载 {len(records)} 条记录")

    # Build service with optimized code
    print("\n🔧 初始化脱敏服务（使用优化后的代码）...")
    settings = Settings.load()
    dictionary_path = Path(__file__).resolve().parents[1] / "policies" / "dictionary.example.yaml"
    service, detectors = build_service(settings, dictionary_path=dictionary_path)
    print(f"✓ 已启用检测器: {', '.join(sorted(detectors))}")

    # Process records with concurrency
    print(f"\n🔄 开始脱敏处理（并发数: 10）...")
    results = [None] * len(records)  # Pre-allocate results list
    semaphore = asyncio.Semaphore(10)  # Limit to 10 concurrent requests
    processed_count = 0

    async def process_one(idx: int, record: dict):
        nonlocal processed_count
        sample_id = record.get("sample_id", idx + 1)
        input_text = record.get("input", "")

        if not input_text:
            results[idx] = {
                "id": sample_id,
                "original_text": "",
                "redacted_text": "",
            }
            return

        async with semaphore:
            try:
                result = await service.redact(
                    input_text,
                    tenant="default",
                    request_id=f"finance-test-{sample_id}",
                )

                redacted_text = result.body["redacted_text"]
                finding_count = result.body["summary"]["finding_count"]
                latency_ms = result.body["summary"]["latency_ms"]

                results[idx] = {
                    "id": sample_id,
                    "original_text": input_text,
                    "redacted_text": redacted_text,
                }

                processed_count += 1
                if processed_count % 10 == 0:
                    print(f"  进度: {processed_count}/{len(records)} ({processed_count*100//len(records)}%) | "
                          f"最后: {finding_count} 个敏感项, {latency_ms}ms")

            except Exception as e:
                print(f"⚠️  记录 {sample_id} 处理失败: {e}")
                results[idx] = {
                    "id": sample_id,
                    "original_text": input_text,
                    "redacted_text": f"[处理失败: {str(e)}]",
                }

    # Run all records concurrently with semaphore limit
    await asyncio.gather(*[process_one(idx, record) for idx, record in enumerate(records)])

    await service.close()
    print(f"✓ 脱敏处理完成，共 {len(results)} 条")

    # Export to Excel
    print(f"\n📊 导出到 Excel: {output_file}")
    try:
        import openpyxl
        from openpyxl.styles import Alignment, Font

        wb = openpyxl.Workbook()
        ws = wb.active
        ws.title = "脱敏结果"

        # Headers
        headers = ["ID", "原文本", "脱敏文本"]
        for col_idx, header in enumerate(headers, 1):
            cell = ws.cell(row=1, column=col_idx, value=header)
            cell.font = Font(bold=True)
            cell.alignment = Alignment(horizontal="center", vertical="top")

        # Data
        for row_idx, record in enumerate(results, 2):
            ws.cell(row=row_idx, column=1, value=record["id"])
            ws.cell(row=row_idx, column=2, value=record["original_text"])
            ws.cell(row=row_idx, column=3, value=record["redacted_text"])

            # Set alignment
            for col_idx in [2, 3]:
                ws.cell(row=row_idx, column=col_idx).alignment = Alignment(
                    wrap_text=True, vertical="top"
                )

        # Set column widths
        ws.column_dimensions["A"].width = 10
        ws.column_dimensions["B"].width = 60
        ws.column_dimensions["C"].width = 60

        wb.save(output_file)
        print(f"✓ Excel 文件已保存")

    except ImportError:
        print("❌ 缺少 openpyxl 库，尝试安装: pip install openpyxl")
        # Fallback to CSV
        import csv
        csv_file = output_file.with_suffix(".csv")
        with open(csv_file, "w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["id", "original_text", "redacted_text"])
            writer.writeheader()
            writer.writerows(results)
        print(f"✓ 已保存为 CSV: {csv_file}")

    print("\n" + "=" * 60)
    print("🎉 处理完成!")
    print(f"   输入: {len(records)} 条")
    print(f"   输出: {output_file}")
    print("=" * 60)


if __name__ == "__main__":
    asyncio.run(main())
