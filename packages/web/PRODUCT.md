# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Users

Two audiences share one local install. Developers run SparkACEHarness on their own machine to evaluate the on-device agent harness, connect MCP servers, write skills and tune instructions. Office colleagues use the same web UI day to day to hand it Word, Excel and PDF files and ask for a finished deliverable. The default view serves the office user; configuration depth is there for the developer but folded away until asked for.

## Product Purpose

An on-device agent for office files: a small local model (Spark-X2.6-1.7B, or any OpenAI-compatible server) reads, computes and writes documents through structured skills, and checks every deliverable on disk before calling a task done. Success is a correct file in the workspace without the files leaving the machine.

## Positioning

A 1.7B model that finishes multi-step office tasks, because the harness carries the load: decoding control, context mechanisms and execution checks around a pinned local runtime. Open source, local web UI on 127.0.0.1, no installer.

## Operating Context

Runs on a laptop (macOS Apple silicon, Windows x64), 16 GB memory is enough. Sessions are grouped by workspace folder. A run streams thinking, tool calls and deliverable cards; tool permissions are confirm / auto / full. Users extend the agent with their own Agent Skills, MCP servers, standing instructions (AGENTS.md) and `/name` prompt templates.

## Capabilities and Constraints

- Settings, extensions and history live in the local data directory (`~/.sparkaceharness`). Model storage can use a separate drive or a user-selected folder.
- Built-in structured skills: evidence reading, file organization, tables to Excel, Word documents, workbook edits.
- Extensions: user skills (SKILL.md folders), MCP servers (stdio or streamable HTTP, OAuth), standing instructions, prompt templates. None takes part in a run until configured.
- The composer's context ring opens a panel with the latest context usage and per-turn telemetry.
- The language menu on the home page and in conversations switches the interface between Simplified Chinese and English.

## Brand Commitments

- Name: SparkACEHarness. Tagline "Edge Models Need Edge-Native Agent Harnesses"; hero line 小模型，干大活。
- Mark: iFlytek-blue dual-bracket Spark S monogram (`components/SparkMark.jsx`).
- The interface reuses the deepseek-harness client's layout, tokens and components (MIT, `src/ui`) and keeps that skeleton; no DeepSeek branding.

## Evidence on Hand

No customer quotes, usage numbers or benchmarks belong in the UI. Measured mechanism results live in `docs/MECHANISMS.md`.

## Product Principles

1. The office user sees results, not machinery: defaults work, configuration is one click away and folded until then.
2. Every capability has one obvious home; the same thing is never managed in two places.
3. Show state, not explanations: a status, a count or a toggle says more than a paragraph.
4. Local and inspectable: anything the agent uses can be opened as a file.
