from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest


@pytest.fixture(scope="module")
def tables():
    path = Path(__file__).parents[1] / "test" / "attachment_tables.py"
    spec = importlib.util.spec_from_file_location("attachment_tables_test_module", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def values(tables, text: str, label: str, *, format_hint: str | None = None):
    findings = tables.parse_table_findings(text, format_hint=format_hint)
    assert all(finding.validate_for(text) for finding in findings)
    assert len({(f.label, f.start, f.end) for f in findings}) == len(findings)
    return [(text[f.start:f.end], f.start, f.end) for f in findings if f.label == label]


def test_sales_header_protects_bare_amounts_without_masking_dates_or_quantities(tables):
    text = (
        "[工作表: 销售记录]\n"
        "星辰科技 1月份销售记录（内部统计）\t\t\t\t\n"
        "日期\t部门\t产品\t销售额（元）\t数量\n"
        "2026/1/5\t市场部\t智能网关A款\t128000\t3\n"
        "2026/1/6\t技术部\t订阅服务\t0\t12\n"
    )
    found = values(tables, text, "amount")
    assert [value for value, _, _ in found] == ["128000", "0"]


def test_csv_preserves_quoted_thousands_and_exact_original_offsets(tables):
    text = '客户名称,合同金额,数量\r\n华东客户A,"1,280.50",2\r\n'
    found = values(tables, text, "amount", format_hint=".csv")
    start = text.index("1,280.50")
    assert found == [("1,280.50", start, start + len("1,280.50"))]


@pytest.mark.parametrize("delimiter", [";", "|"])
def test_csv_alternative_delimiters_keep_amount_column_and_quoted_source_spans(tables, delimiter):
    text = (
        delimiter.join(("姓名", "工资", "数量")) + "\r\n"
        + delimiter.join(("张三", '"8,500.25"', "3")) + "\r\n"
    )
    start = text.index("8,500.25")
    assert values(tables, text, "amount", format_hint=".csv") == [
        ("8,500.25", start, start + len("8,500.25")),
    ]


def test_simple_semicolon_csv_is_not_treated_as_single_column_narrative(tables):
    text = "姓名;工资;数量\n张三;8500;3\n"
    assert [v for v, _, _ in values(tables, text, "amount", format_hint=".csv")] == [
        "8500",
    ]


def test_quoted_tsv_embedded_tab_does_not_shift_amount_column(tables):
    text = '姓名\t备注\t工资\n张三\t"说明\t附注"\t8500\n'
    start = text.index("8500")
    assert values(tables, text, "amount", format_hint=".tsv") == [
        ("8500", start, start + len("8500")),
    ]


def test_one_column_narrative_csv_does_not_create_table_findings(tables):
    text = '"叙述"\n"工资和成本需要进一步核算，销售目标尚未确定"\n'
    assert tables.parse_table_findings(text, format_hint=".csv") == ()


def test_multilevel_payroll_protects_negative_and_zero_cells_and_final_column(tables):
    text = (
        "[工作表: 6月工资]\n"
        "序号\t姓名\t应计工资\t\t应扣费用\t\t实发工资\n"
        "\t\t基本工资\t绩效工资\t社保\t小计\t\n"
        "1\t张三\t6000\t-2000\t0\t300\t3700\n"
    )
    assert [v for v, _, _ in values(tables, text, "amount")] == [
        "6000", "-2000", "0", "300", "3700",
    ]
    people = values(tables, text, "person")
    assert [v for v, _, _ in people] == ["张三"]


def test_pipe_recovery_combines_balance_headers_and_excludes_accounting_codes(tables):
    text = (
        "-- SHEET: sheet1 rows: 4 cols: 6\n"
        "   r01 | 科目代码 | 科目名称 | 期初余额 |  | 本期发生额\n"
        "   r02 |  |  | 借方 | 贷方 | 借方 | 贷方\n"
        "   r03 | 1002 | 银行存款 | 696685.77 | 0 | -5945.93 | 12733.77\n"
    )
    assert [v for v, _, _ in values(tables, text, "amount")] == [
        "696685.77", "0", "-5945.93", "12733.77",
    ]


def test_python_list_recovery_keeps_unicode_character_offsets(tables):
    text = (
        "['工资表']\n===== 工资表 (4, 4)\n"
        "0 ['序号', '姓名', '基本工资', '个税']\n"
        "1 [1, '张三', 8500.25, -100]\n"
    )
    found = values(tables, text, "amount")
    for expected, actual in zip(("8500.25", "-100"), found, strict=True):
        start = text.index(expected)
        assert actual == (expected, start, start + len(expected))


def test_datetime_repr_is_opaque_and_does_not_shift_following_columns(tables):
    text = (
        "===== 凭证导入模板 (2, 4)\n"
        "0 ['日期', '凭证号', '行号', '借方本币']\n"
        "1 [datetime.datetime(2026, 7, 4, 0, 0), '记-1', 1, 84545.14]\n"
    )
    assert [v for v, _, _ in values(tables, text, "amount")] == ["84545.14"]


def test_recovered_source_calls_are_never_executed(tables, tmp_path):
    marker = tmp_path / "must_not_be_created.txt"
    call = f"__import__('pathlib').Path({str(marker)!r}).write_text('executed')"
    text = (
        "===== 工资表 (2, 3)\n"
        "0 ['姓名', '工资', '备注']\n"
        f"1 ['张三', 8500, {call}]\n"
    )
    tables.parse_table_findings(text)
    assert not marker.exists()


def test_new_worksheet_does_not_inherit_previous_sensitive_columns(tables):
    text = (
        "[工作表: 工资表]\n姓名\t工资\n张三\t3500\n\n"
        "[工作表: 库存]\n编号\t数量\n1001\t999\n"
    )
    assert [v for v, _, _ in values(tables, text, "amount")] == ["3500"]


def test_new_neutral_table_in_same_worksheet_clears_previous_sensitive_schema(tables):
    text = (
        "姓名\t工资\n张三\t3500\n\n"
        "序号\t数量\n1\t999\n"
    )
    assert [v for v, _, _ in values(tables, text, "amount")] == ["3500"]


def test_unknown_new_table_after_blank_line_clears_previous_sensitive_schema(tables):
    text = "姓名\t工资\n张三\t8500\n\n产品\t库存\nA款\t999\n"
    assert [v for v, _, _ in values(tables, text, "amount")] == ["8500"]
    assert [v for v, _, _ in values(tables, text, "person")] == ["张三"]


def test_counts_accounting_codes_rates_and_generic_subtotals_are_not_money(tables):
    text = (
        "科目代码\t科目名称\t数量\t汇率\t小计\n"
        "1002\t银行存款\t3\t6.8\t20\n"
    )
    assert values(tables, text, "amount") == []


def test_formulas_empty_cells_and_existing_placeholders_are_not_money(tables):
    text = (
        "姓名\t基本工资\t绩效工资\t实发工资\n"
        "张三\t<AMOUNT:1>\t\t=SUM(B2:C2)\n"
    )
    assert values(tables, text, "amount") == []


def test_internal_kpi_is_sensitive_content_and_not_currency(tables):
    text = (
        "[工作表: 客服引流目标]\n10月客服引流目标 · 个人维度\n"
        "序号\t小组\t姓名\t10月个人目标\n"
        "1\t生态服务组\t张三\t215\n"
        "\t\t合计\t19000\n"
    )
    assert [v for v, _, _ in values(tables, text, "sensitive_content")] == [
        "215", "19000",
    ]
    assert values(tables, text, "amount") == []


@pytest.mark.parametrize("header", ["绩效数量", "KPI数量", "个人目标数量"])
def test_explicit_kpi_counts_are_distinct_from_generic_inventory_quantity(tables, header):
    text = f"序号\t姓名\t{header}\t数量\n1\t张三\t215\t3\n"
    assert [v for v, _, _ in values(tables, text, "sensitive_content")] == ["215"]
    assert values(tables, text, "amount") == []


def test_numeric_metadata_and_formulas_in_code_are_not_inferred_as_table_data(tables):
    text = (
        'result = {"cell": "D26", "formula": "=IFERROR(INDEX(Sheet1!D:D,1),0)"}\n'
        "sample = [1001, 6000, 0, 2026]\n"
    )
    assert tables.parse_table_findings(text) == ()


@pytest.mark.parametrize("separator", ["\n", "\n\n"])
def test_new_inventory_table_does_not_inherit_payroll_subtotal_semantics(tables, separator):
    text = "姓名\t工资\n张三\t8500" + separator + "产品\t数量\t小计\nA款\t3\t999\n"
    assert [v for v, _, _ in values(tables, text, "amount")] == ["8500"]
    assert [v for v, _, _ in values(tables, text, "person")] == ["张三"]
