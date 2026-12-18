export const builtinSkillChinese = {
  "edge-evidence": {
    "name": "资料读取与证据（端侧）",
    "description": "读取 Word/DOCX、PDF、文本和表格原文并给出可引用的位置，按字面词检索；附带判断签认、生效、更正和责任归属的口径。阅读文档材料、回答需要引用出处的问题、核对版本或更正时使用；表格数据的筛选和计算用 edge-tables。"
  },
  "edge-word": {
    "name": "Word 文档生成（端侧）",
    "description": "把已核实的内容生成 Word（.docx）交付文件，适用于报告、纪要、SOP、FAQ、交班说明等普通办公文档；正文写成 Markdown 即可。只负责生成，读取已有 Word 用 edge-evidence。"
  },
  "edge-tables": {
    "name": "表格读取、计算与 Excel 生成（端侧）",
    "description": "读取 Excel/CSV 表格，用 SQL 筛选、关联、去重、汇总、计算金额与比率，并生成 Excel（.xlsx）交付：Markdown 表格直接成表，```sql 块的查询结果整份写入。处理表格数据或要交付 Excel 时使用。"
  },
  "edge-workbook": {
    "name": "修改已有 Excel 工作簿（端侧）",
    "description": "按单元格位置查看和修改已有的 Excel 工作簿：某张表某一列求和、找公式、找引用了某个单元格的公式、清空或改写单元格、设数字格式、调列宽行高、把一块数据换位置复制。改完直接保存在原文件里，公式自动重算。"
  },
  "edge-files": {
    "name": "文件整理（端侧）",
    "description": "删除、移动、改名文件。用户点名的文件直接用 bash；每个文件怎么处理要按规则或登记表来定、或要先给用户看预览时，生成整理计划，确认后执行。清理缓存或临时文件、批量重命名、按登记时间归档时使用。"
  }
}
