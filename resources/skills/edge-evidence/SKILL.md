---
name: edge-evidence
display_name: Evidence and Source Reading
description: "Read Word, PowerPoint, PDF, text, and spreadsheet sources with citable locations. Search literal terms, verify approvals and effective dates, and trace corrections and responsibility. Use edge-tables for spreadsheet filtering and computation."
version: 4.1.1
metadata:
  sparkaceharness-executor: operations.json
  sparkaceharness-route-inputs: ".docx .pptx .pdf .txt .md"
  sparkaceharness-route-words: "依据 引用 出处 原文 制度 规范 政策 口径 访谈 资料 材料 简报 汇报 docx pptx pdf"
  sparkaceharness-route-english-words: "evidence cite cited citation citations source sources policy policies procedure interview reference agreement"
---

# Evidence and Source Reading

## Read sources

- Use `read({"path":"inputs/policy.docx"})` to read Word, PDF, Excel, CSV, or text. Use locators such as `[body/7]`, `[page/2]`, and `[Orders!5]` when citing.
- Search literal terms with `skills_op_edge_evidence_read({"file":"inputs/policy.docx","terms":["effective"]})`. All terms must match. Pass the returned next_offset to continue when it is present.
- Cite the file name, locator, and relevant quotation.

## Verify facts

- Distinguish proposals, decisions, and completed actions. Processing is distinct from acceptance. A changed date alone does not establish that a decision took effect.
- Apply corrections, cancellations, and replacements only to the items named by the source. Keep other items as they are. Remove cancelled items from pending work.
- Use the source's stated owners and deadlines. Mark missing details as unspecified.
- Calculate elapsed days, deadlines, and time-zone conversions with SQL. Call `skills_load({"id":"edge-tables"})` first if needed.

```
skills_op_edge_tables_calculate({"query":"SELECT date_diff('day', DATE '<start>', DATE '<review>') AS days, TIMESTAMPTZ '<timestamp with offset>' AT TIME ZONE '<zone>' AS converted","output":"work/date-check.json"})
```

## Coverage

- Reads DOCX body text, tables, headers and footers, XLSX/XLSM cells, addresses, formulas and cached values, CSV/TSV, UTF-8 text, and text-based PDF.
- DOCX text boxes, images, comments, and tracked changes are unsupported. Scanned PDFs need OCR. Report any source limitations in the deliverable.
