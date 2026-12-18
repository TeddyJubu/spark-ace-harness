# Releasing & Runtime Distribution

SparkACEHarness decouples **application releases** (`v*`) from **prebuilt inference runtime releases** (`runtime-*`) so TypeScript/UI updates never trigger expensive C++ rebuilds, while end users get zero-compile startup verified end to end by SHA-256.

---

## Application Releases (`v*`)

Application releases are cut from annotated or lightweight tags on `main`. `.github/workflows/release.yml` validates the repository and publishes a GitHub Release using the corresponding section of `CHANGELOG.md`.

1. Move `[Unreleased]` entries in `CHANGELOG.md` under `## [x.y.z] - YYYY-MM-DD`.
2. Bump `"version"` to `x.y.z` in both `packages/core/package.json` and `packages/web/package.json`.
3. Commit, tag, and push:
   ```sh
   git tag vx.y.z && git push origin vx.y.z
   ```

---

## Pinned Runtime Distribution (`runtime-*`)

Every checkout fetches its prebuilt native dependencies automatically on first launch (`pnpm web`) against pinned versions and SHA-256 digests committed in the repository:

| Target | Command | Verification | Pin File |
| --- | --- | --- | --- |
| **All runtimes (Quick Start)** | `pnpm runtime:fetch` | Archive SHA-256 + per-file `runtime-manifest.json` + `uv` SHA-256 | `resources/uv.json`, `resources/local-model/runtime.json` |
| **Inference runtime (prebuilt)** | `pnpm runtime:fetch:model` | Supports `SPARKACEHARNESS_RUNTIME_BASE_URL` mirrors, `--archive <path>` offline install, and `GITHUB_TOKEN` / `gh` CLI for private repos | `resources/local-model/runtime.json` |
| **Inference runtime (source)** | `pnpm runtime:build` | Verifies pinned source archive/commit, compiles Metal (macOS) or Vulkan (Windows), writes `runtime-manifest.json` | `resources/local-model/runtime.json` |
| **Skill runtime (`uv`)** | `pnpm runtime:fetch:uv` | Downloads pinned `uv` binary (with verified mirror fallback on Windows) and checks SHA-256 | `resources/uv.json` |

### Cutting a New Prebuilt Runtime Release

1. Update the pinned backend commit, `sourceArchive`, or `release.tag` in `resources/local-model/runtime.json`.
2. Push a matching tag (`git tag runtime-v1 && git push origin runtime-v1`) or trigger `.github/workflows/runtime-release.yml` via `workflow_dispatch`.
3. CI builds both targets natively—`darwin-arm64` on `macos-latest` and `win32-x64` on `windows-2025` (with pinned LunarG Vulkan SDK)—smoke-tests `llama-server`, packages archives via `pnpm runtime:package`, and publishes `SHA256SUMS.txt` (plus SLSA build provenance attestations on public repositories) to the GitHub Release.
4. Pin the published archive digests from `SHA256SUMS.txt` into `resources/local-model/runtime.json` and commit so `pnpm runtime:fetch` verifies downloads end to end.

Model weights are distributed separately through the web UI using the pinned revisions and SHA-256 digests in `resources/local-model/catalog.json`.

---

## Windows Engine Source Archive

The Windows Vulkan/DSpark runtime builds from a versioned engine source archive referenced under `targets.win32-x64.sourceArchive` in `resources/local-model/runtime.json`. To publish an updated engine baseline:

```powershell
$commit = '<pinned-engine-commit>'
$engine = '<path-to-llama.cpp>'
$asset = "llama-win32-x64-$commit.tar.gz"

git -C $engine archive --format=tar.gz --output="$PWD/$asset" $commit
Get-FileHash -Algorithm SHA256 $asset
pnpm runtime:build --source-archive $asset
```

Verify the local build, upload the archive under a dedicated `llama-win32-x64-*` tag (independent of `v*` and `runtime-*` tags), update `sourceArchive` in `resources/local-model/runtime.json`, and trigger `.github/workflows/runtime-release.yml` to publish updated prebuilt binaries.
