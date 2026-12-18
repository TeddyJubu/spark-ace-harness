---
name: edge-word
display_name: Word Document Generation
description: "Generate DOCX files from verified Markdown content for reports, meeting notes, SOPs, FAQs, and handover notes. Use edge-evidence to read existing Word documents."
version: 4.3.0
metadata:
  sparkaceharness-executor: operations.json
  sparkaceharness-route-outputs: ".docx"
  sparkaceharness-route-words: "word docx 报告 纪要 总结 方案 答复 说明书 手册 sop faq 通知 汇报 文档"
  sparkaceharness-route-english-words: "report reports minutes summary proposal manual handbook notice handover document documents"
---

# Word Document Generation

## Generate

- For short documents, call `skills_op_edge_word_markdown({"spec":"# Title\n\nBody text.","output":"output/report.docx"})`.
- For long documents, write a Markdown file per person or section with `write`. Verify each section, then call `skills_op_edge_word_markdown({"files":["work/01_overview.md","work/02_details.md"],"output":"output/report.docx"})` in the intended order. If the tool reports repeated content, remove it and regenerate.
- To revise, update the content and regenerate at the same output path. For a file that predates the run, use the explicit replace option.
- The returned characters field counts the whole document and each heading's content, excluding spaces. Use it to check length requirements.

## Markdown

- Use headings, paragraphs, bold and italic text, nested lists, block quotes, tables, line breaks, inline code, and links. Write the body directly, without wrapping it in a code fence. Escape a pipe in a table cell as `\|`.
- Images, HTML, and tables nested inside lists or block quotes are unsupported.

## Delivery

- Separate conclusions, recommendations, and open questions. Cite file names and exact locations.
- Keep names, statuses, owners, and deadlines consistent across Word and Excel.
- Verify the content after structural validation passes.
