---
name: edge-files
display_name: File Organization
description: "Delete, move, or rename files. Use direct commands for explicitly named files. Use a plan where per-file actions depend on rules or a register, or when the user requests a preview."
version: 4.0.0
metadata:
  sparkaceharness-executor: operations.json
  sparkaceharness-route-inputs: ".jpg .jpeg .png .webp .gif .bmp .heic .tif .tiff"
  sparkaceharness-route-words: "清理 删除 命名 改名 更名 重命名 名称 归档 整理文件 缓存 临时文件 目录整理"
  sparkaceharness-route-english-words: "cleanup clean delete rename renaming archive organize organise cache temporary"
---

# File Organization

For explicitly named files, use the authorized shell commands to delete, move, or rename them, then list the results. If the user asks to clear a folder, target its contents and keep the folder itself. Use a plan for rule-based actions or when the user requests a preview.

## Plan

1. Scan with `skills_op_edge_files_scan({"root":"<folder>"})` for paths, sizes, and modification times. Omit root to scan the workspace.
2. Create a plan with `skills_op_edge_files_plan`. Use one row per file. Paths in the table are relative to root. Omitted files stay in place. Apply creates missing target directories. The changes field describes the plan. Set preview to the requested path if a workbook is needed.

   ```
   skills_op_edge_files_plan({"root":"<folder>","spec":"| path | action | target | reason |\n|---|---|---|---|\n| <file A> | delete | | <rule> |\n| <folder>/<file B> | rename | <destination>/<new name> | <register row> |","preview":"output/plan.xlsx"})
   ```
3. Use a SQL block in spec for names derived from sorting, time-zone conversion, or sequence numbers. Return path, action, target, and reason. Use the actual register columns and table name. For example:

```sql
SELECT <path> AS path,
  CASE WHEN <logged_at> IS NULL THEN 'keep' ELSE 'rename' END AS action,
  regexp_replace(<path>, '[^/]+$', '') ||
    strftime(CAST(<logged_at> AS TIMESTAMPTZ) AT TIME ZONE '<zone>', '%Y%m%d_%H%M%S') ||
    '_' || lpad(CAST(row_number() OVER (ORDER BY CAST(<logged_at> AS TIMESTAMPTZ), <path>) AS VARCHAR), 3, '0') ||
    regexp_extract(<path>, '\.[^.]+$') AS target,
  CASE WHEN <logged_at> IS NULL THEN 'Missing time' ELSE 'Named by recorded time' END AS reason
FROM <register>
```

4. Pass the fenced query as spec to `skills_op_edge_files_plan`. Double quotes delimit identifiers and single quotes delimit text. Use row_number with PARTITION BY to number groups. The regexp_replace expression preserves the original subdirectory. To filter by time or size, use scan with `"output":"work/inventory.json"`, then query `FROM inventory`.
5. If a preview is requested, show the proposed changes and wait for confirmation.
6. Call `skills_op_edge_files_apply({})` to execute the latest plan. SparkACEHarness requests confirmation before applying it. Verify that apply succeeded before reporting that files changed.

## Rules

- Cite the user's rule or register in reason.
- Deletion is permanent. Restrict the plan to the requested files.
- If apply fails, follow its diagnostic and create a fresh plan when asked. Do not replay a failed plan unchanged.

## Renaming files in place

For renames inside the same folder, use action `rename` with the `name` column (the new file name). The parent folder is preserved automatically. Use `target` only when the user explicitly asked to move the file into another folder.
