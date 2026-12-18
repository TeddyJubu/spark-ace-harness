---
name: edge-tables
display_name: Spreadsheet Analysis and Excel Generation
description: "Read Excel and CSV, use SQL to filter, join, deduplicate, aggregate, and calculate amounts or rates, and generate XLSX deliverables from Markdown tables or SQL query results."
version: 4.2.3
metadata:
  sparkaceharness-executor: operations.json
  sparkaceharness-route-inputs: ".xlsx .xlsm .csv .tsv"
  sparkaceharness-route-outputs: ".xlsx"
  sparkaceharness-route-words: "表格 台账 明细 统计 汇总 筛选 计算 核对 对账 合计 比率 完成率 金额 测算 清单 一览表 工作表 excel xlsx csv"
  sparkaceharness-route-english-words: "spreadsheet spreadsheets ledger detail statistics analyze summarise summarize filter calculate reconcile totals rates amounts worksheet"
---

# Spreadsheet Analysis and Excel Generation

Replace angle-bracket placeholders with the actual file, table, and column names.

## Inspect

Call `skills_op_edge_tables_inspect({"file":"<spreadsheet>"})` for sheet names, columns, row counts, and samples. Use next_offset to page through a long result, and blank_cells to identify missing cells. Worksheet names are SQL table names.

## Check and calculate

For a grand total, aggregate all source rows. Use WHERE, GROUP BY, or DISTINCT only if the task requests a filter, breakdown, or deduplication. `_source` records the input row for citations. Leave it out of the filter unless the user asked for specific source rows.

```
skills_op_edge_tables_calculate({"query":"SELECT SUM(amount) AS total FROM sales","output":"work/total.json"})
```

For a requested breakdown, group by the requested column. Add a WHERE clause only for a requested restriction.

```
skills_op_edge_tables_calculate({"query":"SELECT region, SUM(amount) AS total, COUNT(*) AS source_rows FROM sales GROUP BY region","output":"work/results.json"})
```

Read the computed values from `preview.rows`, using `columns` to identify each value. The outer `row_count` counts SQL result rows. To count input rows, add `COUNT(*)` to the SELECT.
- Use worksheet names or CSV file names directly. Use double quotes around column identifiers containing spaces or Chinese characters. Single quotes denote string values.
- Columns containing only numbers can be summed or compared directly. Percent signs, leading zeros, and mixed values can produce text. Cast date columns with `CAST(<date> AS DATE)`. Use `date_diff('day', ...)` for differences and `CAST(<time> AS TIMESTAMPTZ) AT TIME ZONE '<zone>'` for conversion.
- Express filters, joins, deduplication, and correction precedence in SQL. Use LEFT JOIN to apply signed-off corrections and CASE to evaluate thresholds.
- Calculate rates from aggregate numerators and denominators, for example `ROUND(SUM(<numerator>) * 100.0 / SUM(<denominator>), 2)`. Report zero denominators and missing values separately.
- Use the available table and column list in error messages to correct the query.

## Generate Excel

- In `skills_op_edge_tables_excel`, each `## Sheet name` heading can hold one Markdown table or one SQL block. For bulk rows, write one SQL block and let the tool export the full result. Use CASE to derive columns such as next steps or explanations.

````
skills_op_edge_tables_excel({"output":"output/<deliverable>.xlsx","spec":"## <sheet name>\n\n```sql\nSELECT <id>, <status>, CASE WHEN <condition> THEN '<step A>' ELSE '<step B>' END AS next_step FROM <source> WHERE <filter>\n```\n\n## Methodology\n\n| Item | Description |\n|---|---|\n| Scope | <scope> |"})
````

- Use a Markdown table for small hand-written datasets. Numbers and percentages become numeric cells, formulas start with `=`, escaped pipes use `\|`, and line breaks use `<br>`. Text outside tables goes into a notes sheet.
- Check the returned row counts against the intended totals. Regenerate at the same output path when revising a file made in this run.
