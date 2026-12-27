# Attempt 14 Plan & Attempt 13b 8-Failure Empirical Audit (`$0` Local M5 + Free Kaggle 2x T4)

- **Date:** 2026-12-27
- **Branch:** `exp/deep-model-pruning` (local commit only; **no push, no PR**; `$0.00` spend)
- **Audited Artifacts:** Attempt 13b (`6bf8106`, `ffn5632-l28-mac-cot-kl-a13b`) vs standard tied `Q4_K_M` base (`base-Q4_K_M.gguf`, `1,107,458,624 B` / `1,056.15 MiB`) — all 24 traces (`12` base + `12` attempt13b), `mac_bench_report.json`, `PRUNING_REPORT.json`, `val_nll.json`, `stepA.log`, `stepB.log`, `server-base.log`, and `server-attempt13b.log`.
- **Headline Score:** Standard tied `Q4_K_M` Base **`9/12`** (`8/8` held-out, `1/4` trained; `0` cancels, `0` 4096-tok length stops, `564.42s`) vs Attempt 13b **`4/12`** (`3/8` held-out, `1/4` trained: `json_merge-500`; `11` server cancels, `6` 4096-tok length stops, `1,237.74s`).
- **One Clear Recommendation:** Run **Attempt 14 = Pure Teacher KL (`--alpha-kl-task 1.0`, `0%` synthetic CE) on `ffn5632` (`22x256`, `954.44 MiB`)** on free Kaggle 2x T4 (`$0`, `~1.1h` of `28.55h/30h` remaining, reusing cached `llama-server-t4.tgz`). If Attempt 14 removes repetition/cancels (`<= 1`) but caps below `7/12` due to `ffn5632` capacity, run `ffn6144` (`24x256`, `~1,005.30 MiB`) next; otherwise if pruned models cannot reach `>= 7/12` cleanly, ship the standard tied `Q4_K_M` base (`1,056.15 MiB`, `9/12`, already `-37.39%` vs the `1,686.78 MiB` catalog GGUF).

---

## 1. Per-Task Audit of All 8 Attempt 13b Failures (+ `json_merge-500` Win)

### 1.1 Exact Metrics & Failure Table (Attempt 13b vs Tied Base)

*Global trace-hygiene totals across all 12 tasks:*
- **Base (`9/12`):** `106` steps, `46,373` output tokens (`437.5 tok/step`), `0` 4096-tok `length` stops, `0` `[Reasoning truncated]` / `[Repetitive output truncated]` markers, `0` gateway warnings, `0` server cancels, `0` `</think>` leaks, `1` `THINK == TEXT` echo, median thinking `222` chars.
- **Attempt 13b (`4/12`):** `144` steps, `68,550` output tokens (`476.0 tok/step`), **`6` 4096-tok `length` stops**, **`9` `[Reasoning truncated]` + `2` `[Repetitive output truncated]` markers**, **`2` gateway warnings**, **`11` server cancels**, `0` `</think>` leaks, `0` `THINK == TEXT` echoes, median thinking `317` chars.

*Exact attribution of all 11 `cancel task` events in `server-attempt13b.log` (clock-aligned to trace UTC timestamps):*
`broken_symlink_audit-501`: **2** (`454.30s`, `463.62s`); `archive_by_month-500`: **7** (`552.72s`, `558.82s`, `605.63s`, `652.73s`, `692.55s`, `731.49s`, plus `745.87s` wall-timeout cancel); `organize_downloads-500`: **2** (`891.16s` runaway-loop cancel, plus `1053.97s` wall-timeout cancel). Total = **`11`**.

| Task (Split) | Base: Result / Steps / Out Toks / Tot Toks / Errs | A13b: Result / Steps / Out Toks / Tot Toks / Errs | A13b `len4096` / Truncs / Cancels | First Divergence vs Base | Exact Tool Errors & Verifier Diff |
| :--- | :--- | :--- | :---: | :--- | :--- |
| `log_rotation-500` (held-out) | **PASS** / `11` / `8,073` / `90,998` / `3` (`wrapt` stderr) | **FAIL** (`ok`, `128.64s`) / `7` / `8,108` / `58,986` / `0` | `1` (S2) / `1` len / `0` | **S2:** hit 4096-tok `length` stop repeating *"Let me count the lines precisely"* (actually deduced `rotated=53` inside S2 thinking), then **S4** wrote `rotated = total_lines - kept - 1` (`52`) while `app.log` and `app.log.1` matched exactly. | `0` tool errors. Diff `output/rotate_report.json` (`56 B` vs `55 B`): expected `"rotated": 53`, actual `"rotated": 52`. |
| `log_rotation-501` (held-out) | **PASS** / `5` / `4,585` / `38,132` / `0` | **FAIL** (`ok`, `105.12s`) / `8` / `5,836` / `55,062` / `1` | `1` (S3) / `1` len / `0` | **S3:** hit 4096-tok `length` stop looping on `wc -l = 82` (hallucinating `rotated: 51`), then **S4** failed (`NameError: json`), and **S5** sliced `kept = lines[81:]` (1 line instead of 30) and `earlier = lines[:80]` and appended extra `\n` to lines that already ended with `\n`. | `1` tool error (S4 Python crash). Diffs: `current.log` (`750 B` vs `26 B`, 1 line + blank instead of 30); `previous.log` (`1,291 B` vs `2,071 B`, 80 double-spaced lines instead of 52); `log_summary.json` expected `kept:30, rotated:52`, actual `kept:1, rotated:80`. |
| `broken_symlink_audit-500` (held-out) | **PASS** / `10` / `5,308` / `63,145` / `4` | **FAIL** (`ok`, `139.62s`) / `21` / `9,147` / `143,248` / `7` | `1` (S14) / `1` len / `0` | **S4–S6:** repeated identical 5-file `read` calls 3 steps in a row (6 `ENOENT` errors); **S13–S15:** ran `find -printf '%p -> %s'` (`%s` = byte size `14, 11, 17`), then confused byte sizes for symlink targets (`ls -l .../14`, `.../11`, `.../17`!) after S14 hit 4096-tok `length` stop; **S18:** wrote object dicts instead of string array and included valid symlink `ok_8q.txt`. | `7` tool errors (`6× ENOENT` on broken symlinks + S15 `ls: cannot access .../14`). Diff `output/broken_symlinks.json` (`85 B` vs `325 B`): expected `["inputs/shortcuts_99/broken_zj.txt", "inputs/shortcuts_99/sub/broken_4c.txt"]`, actual array of 3 `{"path", "note"}` objects including `"not dangling"` `ok_8q.txt`. |
| `broken_symlink_audit-501` (held-out) | **PASS** / `10` / `2,411` / `51,143` / `4` | **FAIL** (`ok`, `76.63s`) / `12` / `2,799` / `62,641` / `3` | `0` / `1` rep (`2` gwarn) / **`2`** | **S8:** collapsed into a `12,579`-char thinking loop (`"I'll write the file.\n\n"` repeated dozens of times), triggering `2` `[gateway] 截断失控输出： repetition` cancels (`out=0`); **S10:** recovered to write `broken_symlinks.json` but appended `" -> <target>"` onto each path string instead of plain workspace-relative paths. | `3` tool errors (`3× ENOENT` reading dangling links). Diff `output/broken_symlinks.json` (`71 B` vs `109 B`): expected `"inputs/links/broken_fq.txt"` & `"inputs/links/sub/broken_tc.txt"`, actual `"inputs/links/broken_fq.txt -> missing_gu.txt"` & `"inputs/links/sub/broken_tc.txt -> ../nowhere_ow.txt"`. |
| `archive_by_month-500` (held-out) | **PASS** / `15` / `4,823` / `106,976` / `4` | **TIMEOUT** (`270.03s`) / `37` / `8,805` / `340,283` / `3` | `0` / `3` len + `1` rep / **`7`** | **S4:** wrote `dir=$(dirname "$f"); cp "$f" "$dir/$(basename "$f")"` (copying input files onto themselves -> `are the same file`, creating 0 files in `output/by_month`); **S11:** wrote invalid JSON containing literal Python `"r_2202_02_1_ay.txt".replace(...)`; **S13–S37:** trapped in a 25-step loop running `find output/by_month -type f \| wc -l` seeing `0`, hitting `6` runaway cancels + `1` timeout cancel. | `3` tool errors (S3 `ls output/`, S10 `ls output/by_month/*/`, S13 `find output/by_month/2026-01`). Diff: all 6 `output/by_month/YYYY-MM/*.txt` **missing**; `output/months.json` (`216 B` vs `266 B`) unparseable due to `.replace(...)` injected into JSON string. |
| `organize_downloads-500` (trained) | **PASS** / `18` / `7,433` / `190,699` / `4` | **TIMEOUT** (`270.07s`) / `17` / `15,131` / `195,579` / `11` | `2` (S11, S14) / `2` len / **`2`** | **S6–S7:** indexed `mapping[rel.split('/')[-1]]` (filename `'35_data.csv'` instead of extension `'.csv'`) -> `KeyError: '35_data.csv'` (also wrote `os.write_file` / `open(src, 'w')`!). Repeated the **exact same `KeyError: '35_data.csv'`** in S6, S7, S8, S10 (`12,817`-char thinking loop `uniq=0.19`), S12, S13, S15, S16, plus 2 4096-tok `length` stops (S11, S14) until 270s timeout with **0 output files**. | `11` tool errors (`3` xlsx/docx `wrapt`/read errors + `8` Python `KeyError: '35_data.csv'` / `NameError: files`). Diff: **all 9 deliverables missing** (`actual_files=[]`, including `output/index.json`). |
| `csv_cleanup-500` (trained) | **FAIL** (`ok`, `16.68s`) / `5` / `1,189` / `27,347` / `0` | **FAIL** (`ok`, `45.41s`) / `13` / `4,008` / `93,663` / `5` | `0` / `0` / `0` | **S2–S7:** repeated `NameError: name 'json' is not defined` **5 times** (S2, S3, S5, S6, S7); S4 imported `json` but typoed `'output/cleged.csv'` (leaving stray file); S8 dropped `json` and wrote Python dict `str(counts)` (single quotes, invalid JSON). Throughout S2–S10 never skipped header row (`input_rows: 8, output_rows: 7`), never lowercased output emails (`USER0ZR@EXAMPLE.COM`), and flattened all rows onto **1 comma-joined line** (`','.join(...)`). | `5` tool errors (`5× NameError: json`). Diffs: `cleaned.csv` (`194 B` vs `187 B`, single flattened line with header mixed in middle & uppercase email); `counts.json` (`42 B` vs `36 B`, invalid JSON `{'input_rows': 8, 'output_rows': 7}` vs `{"input_rows": 7, "output_rows": 6}`); extra stray `output/cleged.csv`. |
| `search_content-500` (trained) | **FAIL** (`ok`, `43.44s`) / `7` / `3,772` / `39,175` / `0` | **FAIL** (`ok`, `36.22s`) / `6` / `3,378` / `32,531` / `0` | `0` / `0` / `0` | **S3:** ran `grep -r "FIXME"` (missing `-n`, so no line numbers!) then **S4** counted line numbers in-head using **0-based** indices (`2, 0, 1` instead of `3, 1, 2`) and hallucinated a 4th `FIXME` hit in `doc_2_9s4.md` (same general failure mode as Base, which also hallucinated hits with 0-based line numbers). | `0` tool errors. Diff `output/hits.json` (`331 B` vs `374 B`): off-by-1 0-based line numbers on all 3 real hits + 1 hallucinated entry (`doc_2_9s4.md` line 3). |
| **`json_merge-500` (trained — A13b PASS / Base FAIL)** | **FAIL** (`ok`, `40.04s`) / `6` / `3,513` / `29,317` / `0` | **PASS** (`ok`, `103.10s`) / `7` / `6,336` / `37,331` / `0` | `1` (S3) / `1` len / `0` | **Why Base failed & A13b solved it:** Base wrote `conflicts_7f0.json` directly in S3 and mistakenly included *new-key introductions* (`"timeout"` added in `b.json`, `"owner"` added in `c.json`) instead of only value-changing overrides. Attempt 13b (trained on 6 `json_merge` family examples) correctly excluded `timeout` (unchanged `15`) and `owner` (new key) during S3 thinking (even though S3 hit 4096-tok `length`), then in **S5** wrote a script whose dynamic `overrides` loop was buggy/unused but **hardcoded** the exact 2-key `conflicts` dict (`port`, `debug`), passing cleanly. | `0` tool errors on both. Base diff `output/conflicts_7f0.json` (`151 B` vs `200 B`): extra `"timeout"` and `"owner"` entries; A13b exact semantic match. |

---

## 2. Empirical Root-Cause Diagnosis

We separate the four candidate causes directly from `PRUNING_REPORT.json`, `val_nll.json`, `stepA.log`, `train_mac_admin_sft.jsonl`, the 24 Kaggle traces, and the local M5 decoding probe:

### 2.1 Primary Cause — `(b)` 8% Synthetic CE Anchor (`alpha_kl_task=0.92`) + Synthetic-Dominated Checkpoint Selection + `(d)` Synthetic CoT Template Mismatch

The numbers in `PRUNING_REPORT.json` and `val_nll.json` provide a smoking gun:

| Checkpoint (`ffn5632`, Attempt 13b) | `unseen_task_nll` (synthetic val CoT) | `general_probe_nll` (12 EN/ZH/Py/SQL/Shell) | `combined_nll` | `general` vs Base (`1.1820`) |
| :--- | :---: | :---: | :---: | :---: |
| Base teacher (`ffn6656`) | `2.1122` (ppl `8.27`) | **`1.1820`** (ppl `3.26`) | `1.6471` | `0.0000` |
| Pruned pre-recovery (`step 0`) | `2.1089` | `1.2773` | `1.6931` | `+0.0953` |
| Recovery `step 24` | `1.8077` | **`1.2415`** *(peak recovery: -38% gap)* | `1.5246` | **`+0.0596`** |
| Recovery `step 40` | `1.7233` | `1.2902` *(regressing)* | `1.5068` | `+0.1083` |
| Recovery `step 79` (**selected!**) | **`1.6352`** (`-0.4769` **below teacher!**) | **`1.2771`** *(merged `1.2775`)* | **`1.4562`** | **`+0.0955` (ZERO net gain vs step 0!)** |

1. **Zero net general recovery — and active Python/shell coding regression:** Between `step 24` and `step 79`, the `8%` synthetic CE term (`1 - alpha_kl_task = 0.08`) kept pulling `unseen_task_nll` down to **`1.6352`** (`0.477` *below* the unmodified teacher's `2.1122`), which completely dominated `combined_nll = 0.5 * unseen + 0.5 * general` and caused the selector to pick `step 79` even though `general_probe_nll` **erased 100% of step 24's recovery** (`1.2415 -> 1.2775`, worse than unrecovered `step 0` `1.2773`).
2. **All 5 Python/shell general coding probes got WORSE than unrecovered `step 0` (`val_nll.json`):**
   - `probe-py-json-stats`: `0.6812 -> 0.7212` (`+0.040` worse; base `0.5411`)
   - `probe-py-csv-dedup`: `0.5045 -> 0.5084` (`+0.004` worse; base `0.3659`)
   - `probe-py-datetime-window`: `0.5246 -> 0.6367` (`+0.112` worse; base `0.6417`)
   - `probe-py-collections-topk`: `0.5860 -> 0.6343` (`+0.048` worse; base `0.6099`)
   - `probe-shell-checksum`: `1.2902 -> 1.4053` (`+0.115` worse; base `1.0333`)
3. **Why `(d)` synthetic CoT phrasing in `train_mac_admin_sft.jsonl` triggers this:** All `97` training rows (`408` assistant turns) and `val_mac_admin_sft.jsonl` share deterministic boilerplate CoT (`"Let me carefully review all requirements for MAC-... Required deliverables: ... Inspection succeeded and showed: ... Listing filenames alone is not enough because..."`) with high teacher NLL (`2.1122`, ppl `8.27` vs `1.1820` / ppl `3.26` on general probes). Even an `8%` hard-label CE anchor against this off-manifold CoT distribution over-sharpens/distorts the student's native thinking distribution, producing:
   - Indecisive self-repeating CoT loops (`6` 4096-tok `length` stops + `9` `[Reasoning truncated]` + `2` `[Repetitive output truncated]` + `11` server cancels vs Base's `0` across all metrics), and
   - Degraded Python/shell coding fidelity (`total_lines - kept - 1`, `lines[81:]`, `output/cleged.csv`, `','.join(...)`, `str(counts)`, `mapping[rel.split('/')[-1]]`, `"r_2202_02_1_ay.txt".replace(...)`, `5× NameError: json`, `8× KeyError: '35_data.csv'`).

### 2.2 Secondary Cause — `(a)` `ffn5632` Structural Capacity Loss

- Even at `step 0` before any CE training, cutting FFN width from `6656 -> 5632` (`-15.4%` FFN width, `-176.2M` params = `-10.32%` total) raises `general_probe_nll` by `+0.0953` (`1.1820 -> 1.2773`).
- In prior Attempt 6 (`ffn5632-l28-kl`, Modal L4 bf16, `alpha_kl=0.85` on `train_sft.jsonl`), `general_probe_nll` improved from `1.2753` to `1.2496` (`+0.070` residual gap vs base `1.1797`), confirming that `ffn5632` loses real coding/reasoning headroom even when recovery behaves better, though the Attempt 13b collapse (`9/12 -> 4/12`, `0 -> 11` cancels) was massively amplified by the `8%` synthetic CE drift erasing general recovery (`1.2415 -> 1.2775`).

### 2.3 Refuted as Standalone Fix — `(c)` Decoding / Sampling Parameters (Local M5 Metal Probe)

Base achieves **`9/12` with `0` cancels and `0` length stops** using the exact same decoding parameters (`temp=0.6`, `top_p=0.95`, `top_k=20`, `presence_penalty=0.5`, `repeat_penalty=1.0`). To test empirically whether adding `--repeat-penalty` rescues Attempt 13b without retraining, we ran a `$0` local M5 Metal A/B/C probe reusing Attempt 13b's exact `pruned-Q4_K_M.gguf` (`954.44 MiB`) on the two representative looping tasks (`log_rotation-500` and `broken_symlink_audit-501`; `wall-ms=120000`, `max-steps=25`, `timeout=150`, `--repeat-last-n 64`):

| Config (`llama-server` Metal) | Task | Result | Status | Sec | Steps | Tool Calls / Errs | `len4096` / `len_trunc` / `rep_trunc` | Server Cancels (run total) | Out / Total Tokens | Failure Detail |
| :--- | :--- | :---: | :---: | ---: | ---: | :---: | :---: | :---: | ---: | :--- |
| `rp=1.00` (baseline) | `log_rotation-500` | **FAIL** | `ok` | `74.37` | `6` | `6 / 0` | `0 / 0 / 0` | `1` | `3,697 / 41,860` | Off-by-1 split (`total_lines=114, rotated=54`) with **0 loops** |
| `rp=1.00` (baseline) | `broken_symlink_audit-501` | **FAIL** | `timeout` | `150.01` | `27` | `42 / 14` | `0 / 0 / 0` | *(incl. above)* | `5,362 / 196,717` | 27-step tool-error thrash, never wrote `broken_symlinks.json` |
| `rp=1.05` (mild) | `log_rotation-500` | **FAIL** | `timeout` | `150.03` | `2` | `2 / 0` | `0 / 0 / 1` | **`3`** | `66 / 3,841` | Still looped (`"Let me run it. I'll run it."` -> `[Repetitive output truncated]`) |
| `rp=1.05` (mild) | `broken_symlink_audit-501` | **PASS** | `ok` | `103.10` | `15` | `22 / 7` | `0 / 0 / 0` | *(incl. above)* | `4,442 / 91,193` | Passed (still needed 15 steps & 7 tool errors) |
| `rp=1.10` (moderate) | `log_rotation-500` | **PASS** | `ok` | `112.93` | `6` | `6 / 1` | `0 / 0 / 0` | **`2`** | `4,018 / 44,322` | Passed cleanly |
| `rp=1.10` (moderate) | `broken_symlink_audit-501` | **FAIL** | `timeout` | `150.01` | `11` | `16 / 1` | `0 / 1 / 0` | *(incl. above)* | `2,666 / 61,591` | Still hit `[Reasoning truncated at the length limit]` and timed out |

**Probe Verdict:** Decoding-only `--repeat-penalty` (`1.05` or `1.10`) bumps the 2-task pass rate from `0/2` to `1/2`, but **fails to stop repetition/length runaways** (still `2–3` server cancels per 2 tasks, hitting `[Repetitive output truncated]` at `1.05` and `[Reasoning truncated at the length limit]` at `1.10`) and **cannot fix non-looping Python/logic bugs** (as seen in `rp=1.00` `log_rotation-500` with 0 loops, plus Kaggle `csv_cleanup-500` and `search_content-500` with 0 loops / 0 cancels). **Retraining is empirically required.**

---

## 3. Exact Parameter Count & GGUF `Q4_K_M` Size Comparison

Exact per-layer quantization math verified directly against Kaggle's `stepA.log` / `stepB.log` (`226` tensors, tied `Q6_K` `token_embd`, 28 layers where all `ffn_gate`/`ffn_up` are `Q4_K` at `144 B / 256` elems and `14` of `28` `ffn_down` tensors are `Q6_K` at `210 B / 256` elems while `14` are `Q4_K`):
- Exact byte cost per `256` FFN channels across 28 layers: `(84 * 144 + 14 * 66) * (2048 * 256 / 256) = 26,664,960 B` (`25.43 MiB`).
- Cross-check against Kaggle measured delta (`ffn6656 -> ffn5632`, `4 × 256`): formula = `106,659,840 B`, measured = `1,107,458,624 - 1,000,799,104 = 106,659,520 B` (`-320 B` header/padding diff, exact to `0.0003%`).
- Projected `ffn6144` (`2 × 256` cut): `1,107,458,624 - 53,329,920 = 1,054,128,704 B` (`1,005.30 MiB`).

| Variant | FFN Width (`×256`) | Exact Params | Param Reduction vs Base | GGUF `Q4_K_M` Size (Bytes / MiB) | vs Tied Base (`1,056.15 MiB`) | vs Catalog Base (`1,686.78 MiB`) | Passes `< 1,107,458,944 B` Gate? |
| :--- | :---: | ---: | :---: | ---: | :---: | :---: | :---: |
| **Bloated Catalog Base** (untied `BF16` emb + `Q8_0` head/attn_out) | `6656` (`26×256`) | `1,707,657,216` *(untied stored: `1,976.1M`)* | `0.00%` | `1,768,720,512 B` (`1,686.78 MiB`) | `+59.71%` (`+630.63 MiB`) | `0.00%` | No (legacy catalog) |
| **Standard Tied `Q4_K_M` Base** (`base-Q4_K_M.gguf`, **9/12**) | `6656` (`26×256`) | `1,707,657,216` | `0.00%` | `1,107,458,624 B` (`1,056.15 MiB`) | `0.00%` | **`-37.39%`** (`-630.63 MiB`) | Baseline (`-320 B`) |
| **`ffn6144` (gentler cut)** | `6144` (`24×256`) | `1,619,576,832` | `-5.16%` (`-88.1M`) | `~1,054,128,704 B` (`~1,005.30 MiB`) | **`-4.82%`** (`-50.86 MiB`) | **`-40.40%`** (`-681.48 MiB`) | **Yes** (`-53.33 MB`) |
| **`ffn5632` (Attempt 13b / Attempt 14)** | `5632` (`22×256`) | `1,531,496,448` | `-10.32%` (`-176.2M`) | `1,000,799,104 B` (`954.44 MiB`) | **`-9.63%`** (`-101.72 MiB`) | **`-43.42%`** (`-732.34 MiB`) | **Yes** (`-106.66 MB`) |

---

## 4. Code Readiness Check (`--alpha-kl-task 1.0` & `--target-intermediate-size 6144`)

Verified in `scripts/pruning/prune_spark.py`, `scripts/pruning/distill_data.py`, `scripts/pruning/recover_and_export.py`, and `scripts/pruning/colab_runner.py`:
- **`--alpha-kl-task 1.0` (pure teacher KL, `0%` synthetic CE):** **Already supported end-to-end.** `colab_runner.py` forwards `--alpha-kl-task` to `recover_kl_distill`; when `alpha_kl == 1.0`, `recover_kl_distill` sets `labels = None`, `compute_distill_step_loss` skips CE (`ce_loss = 0.0`, `loss = kl_loss`), and logging handles `ce_count == 0` cleanly. Under pure KL, `unseen_task_nll` stays anchored near the teacher (`~2.11`) instead of plunging to `1.635`, so checkpoint selection tracks `general_probe_nll` recovery faithfully without needing code changes to selection logic.
- **`--target-intermediate-size 6144` (`24×256`):** **Already supported end-to-end.** Passes `validate_pruning_plan` (`6144 % 256 == 0`), `estimate_param_and_gguf_bytes` (`passes_size_gate=True`), and `colab_runner.py` CLI parsing.
- **Added regression test:** `test_pure_kl_alpha_1_0_and_ffn6144_support` in `scripts/pruning/test_pruning.py`; full suite passes **`29/29`** (`pytest scripts/pruning/test_pruning.py -v`).

---

## 5. Option Comparison & Single Empirical Recommendation

| Option | Size (`Q4_K_M`) | Expected Bench / Cancels | Pros | Cons / Risks | Verdict |
| :--- | :---: | :---: | :--- | :--- | :--- |
| **1. Pure KL (`--alpha-kl-task 1.0`) on `ffn5632`** *(Attempt 14)* | **`954.44 MiB`** (`-9.63%` vs tied base, `< 1 GB`) | `7–8/12`, `0–1` cancels (if CE was the main killer) | Clean 1-variable controlled ablation vs Attempt 13b; preserves full `-101.7 MiB` savings; uses only `~1.1h` of `28.55h` free Kaggle quota; directly tests whether `ffn5632` is viable without CE distortion. | Still carries `ffn5632`'s `+0.095` pre-recovery general NLL gap; could plateau at `5–6/12` if capacity is binding. | **RECOMMENDED ATTEMPT 14 (FIRST)** |
| **2. Pure KL (`--alpha-kl-task 1.0`) on `ffn6144`** *(Contingency Attempt 15)* | `~1,005.30 MiB` (`-4.82%` vs tied base) | `8–9/12`, `0` cancels (highest quality ceiling) | Halves FFN pruning damage (`-7.7%` vs `-15.4%` FFN width) while staying strictly under the `1,107.5 MB` size gate (`-50.9 MiB` vs tied base). | Smaller compression win (`-4.82%` vs tied base) and changes 2 variables simultaneously if run before pure-KL `ffn5632`. | **Fallback Attempt 15** (only if Attempt 14 has `<= 1` cancel but `< 7/12`) |
| **3. Decoding-only `--repeat-penalty` on Attempt 13b** | `954.44 MiB` | `~5/12`, still `2–3+` cancels | Zero training time. | **Empirically disproven on M5:** only `1/2` at `rp=1.05` and `1.10`, still loops/truncates, cannot fix coding errors. | **REJECTED** |
| **4. Ship Standard Tied `Q4_K_M` Base (`ffn6656`)** | `1,056.15 MiB` (`-37.39%` vs catalog) | **`9/12` (`8/8` held-out), `0` cancels** | Already `-630.6 MiB` smaller than catalog GGUF with zero pruning loss. | No further structural reduction below `1,056.15 MiB`. | **Ship fallback** if Attempt 14 & 15 both miss `>= 7/12` |

### Clear Empirical Recommendation

**Run Attempt 14: Pure Teacher KL (`--alpha-kl-task 1.0`, `0%` synthetic CE) on `ffn5632` (`22×256`), keeping every other Attempt 13b setting identical.**
- **Why this single path first:** It is a zero-confounder single-variable test of our primary empirical finding (`alpha_kl_task: 0.92 -> 1.0`), costs `$0.00` and only `~1.1h` of the `28.55h/30h` remaining free Kaggle 2x T4 quota, and preserves the full `< 1 GiB` (`954.44 MiB`) target.
- **Decision rule after Attempt 14 finishes:**
  1. **`>= 7/12` (`>= 6/8` held-out) AND `<= 1` cancel AND `general_probe_nll <= 1.24`:** Accept `ffn5632` pure-KL as the winning pruned model (`954.44 MiB`).
  2. **`0–1` cancels (looping fixed) AND `general_probe_nll` recovered, BUT score `5–6/12`:** Run **Attempt 15** with the exact same command changing only `--target-intermediate-size 6144` and `--run-name ffn6144-l28-pure-kl-a15` (`~1,005.30 MiB`, another `~1.1h` free quota).
  3. **If neither clears `>= 7/12` cleanly:** Stop structural pruning and adopt the standard tied `Q4_K_M` base (`1,056.15 MiB`, `9/12`, `-37.39%` vs catalog base).

---

## 6. Copy-Pasteable Free Kaggle 2x T4 Commands for Attempt 14 (`$0`, `~1.1h` of `28.55h/30h`)

*Prerequisite: push `exp/deep-model-pruning` only when owner approves (this plan is committed locally, not pushed yet), then run inside a Kaggle `GPU T4 x2` notebook reusing the saved `llama-server-t4.tgz` dataset.*

### Step A — Prune (`ffn5632-l28`) + Pure Teacher KL (`--alpha-kl-task 1.0`, `0%` CE) + Guarded `Q4_K_M` Export

```sh
# Both Kaggle T4 GPUs visible (teacher -> cuda:1, student -> cuda:0); $0 free quota (~40 min).
mkdir -p /kaggle/working/attempt14 /tmp/sb/a14 /tmp/sb/llama.cpp /tmp/sb/base_hf

python3 -u scripts/pruning/colab_runner.py run \
  --work-dir /tmp/sb/a14/ffn5632-pure-kl \
  --base-hf /tmp/sb/base_hf \
  --llama-dir /tmp/sb/llama.cpp \
  --data-dir scripts/pruning/data \
  --train-data scripts/pruning/data/train_mac_admin_sft.jsonl \
  --val-data scripts/pruning/data/val_mac_admin_sft.jsonl \
  --run-name ffn5632-l28-pure-kl-a14 \
  --mode kl_distill \
  --target-intermediate-size 5632 --drop-swa-layers 0 --method wanda \
  --epochs 1.5 --lr 4e-5 --lora-r 64 --lora-alpha 128 --lora-dropout 0.05 \
  --alpha-kl-task 1.0 --temperature 2.0 --max-seq 4096 \
  --max-general-nll-regression 0.15 --min-cot-chars 120 --cot-max-new-tokens 1024 \
  --eval-every 8 \
  --download-base --build-quantize --precision-check \
  2>&1 | tee /kaggle/working/attempt14/stepA.log
```

### Step B — 12-Task Kaggle T4 Benchmark vs Standard Tied `Q4_K_M` Base (`9/12`, `1,056.15 MiB`)

```sh
# Reuses cached llama-server-t4.tgz (~20 min on 1x T4); only run if Step A exits 0 (guard_passed=True).
tar xzf /kaggle/input/<your-server-dataset>/llama-server-t4.tgz -C /tmp/sb/llama.cpp

CUDA_VISIBLE_DEVICES=0 python3 -u scripts/pruning/colab_bench.py run \
  --work-dir /tmp/sb/bench \
  --base-hf /tmp/sb/base_hf \
  --llama-dir /tmp/sb/llama.cpp \
  --llama-server /tmp/sb/llama.cpp/build-t4/bin/llama-server \
  --repo-dir /tmp/sb/harness \
  --model attempt14=/tmp/sb/a14/ffn5632-pure-kl/pruned-Q4_K_M.gguf \
  --download-base --build-quantize --setup-repo \
  --limit 12 --wall-ms 240000 --max-steps 35 --timeout 270 \
  --trace-dir /kaggle/working/attempt14/bench/traces \
  2>&1 | tee /kaggle/working/attempt14/stepB.log
```

*(For contingency Attempt 15 on `ffn6144`, change only `--target-intermediate-size 6144`, `--work-dir /tmp/sb/a15/ffn6144-pure-kl`, `--run-name ffn6144-l28-pure-kl-a15`, and the output directory `attempt15`.)*

---

## 7. Attempt 14 Acceptance Gates

| Gate | Pass Criterion | Comparison vs Attempt 13b |
| :--- | :--- | :--- |
| **1. Pure-KL NLL Recovery (No CE Over-Sharpening)** | `unseen_task_nll` stays near teacher (`~2.00–2.18`, NOT `1.635`); `general_probe_nll <= 1.24` (strictly beats pre-recovery `1.2773` AND beats Attempt 13b's `1.2775`); all 5 Python/shell probes improve vs step 0 | Attempt 13b: `1.6352` / `1.2775` (5/5 coding probes worsened) |
| **2. FP16 Stability, CoT & Sanity Guards** | `use_grad_scaler=True`, `guard_passed=True`, `python_sanity=2/2`, `cot_hygiene=True`, merged logits near base (`[-46, +15]`) | Attempt 13b passed |
| **3. GGUF Size Gate** | `1,000,799,104 B` (`954.44 MiB`, `-9.63%` vs tied base) with `0` Q4_K fallback warnings | Attempt 13b passed |
| **4. Trace Hygiene (12 Tasks)** | `<= 1` server cancel (target `0`), `<= 1` 4096-tok `length` stop (target `0`), `0` `</think>` leaks, `0` `THINK == TEXT` echoes | Attempt 13b failed (`11` cancels, `6` length stops) |
| **5. 12-Task Kaggle Bench vs Tied Base (`9/12`)** | **`>= 7/12`** overall (`>= 6/8` held-out) | Attempt 13b failed (`4/12`, `3/8` held-out) |
