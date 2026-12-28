# Changelog

All notable changes to this project are documented in this file.
Versions follow [Semantic Versioning](https://semver.org/); dates are the
release dates.

## [0.1.0] - 2026-12-28

Portfolio release: the toolkit and its trained checkpoint, documented and
published with CI.

### Added

- **Dataset pipeline**: `scan` parses `.vital` presets (controls,
  modulations, labels, resources); `describe` generates musician-language
  captions with a local LLM through a resumable cache; `ml-embed` computes
  384-dim semantic embeddings; `ml-split` builds family-aware, leakage-free
  train/validation/test splits; `hierarchical-export` produces the per-block
  hierarchy used by the oracle.
- **Models**: flat text-conditioned CVAE (`ml-prepare`, `ml-resources`,
  `ml-resource-train`, `ml-train`, `generate`) and the block-wise oracle
  (`oracle-train`, `oracle-experiment`) with per-block heads, a discrete
  resource head and ranges clamped to the `train` split.
- **Assisted generation**: `assisted-generate` turns a prompt into movement,
  effects and resources over a preserved base preset, with random or
  explicit bases, `--seed` reproducibility and `--count` batch mode.
- **Evaluation tooling**: `render-vital`/`render-folder` (Vital VST3 via
  Pedalboard), `audio-report`, `clap-evaluate`, `listening-pack`,
  `benchmark`, `validate`, `rank-candidates`, `compare-baselines`,
  `caption-audit`, `strategy-pack`, `structure-audit`, `retrieve-bases`,
  `mutate`, `novelty`, `screen-mutations`, `audio-corpus`,
  `oracle-listening-pack`, `oracle-listening-report`.
- **Experiments and results**: baseline v9 listening, caption audit,
  structure audit, strategy comparison, baseline comparison and the oracle
  experiment, with blind packs, answer keys and frozen acceptance
  criteria; full narrative in [docs/EVALUATION.md](docs/EVALUATION.md).
- **Trained checkpoint**: `models/oracle-block-v1.pt` (452 MB, Git LFS),
  self-contained for inference — layout, ranges and resource catalog
  included, dataset-free.
- **CI**: GitHub Actions running ruff and the 73-test suite on Python
  3.11 and 3.13.

### Docs

- README rewritten from scratch (English) as a portfolio map.
- `docs/ARCHITECTURE.md` (English) and `docs/EVALUATION.md` (English)
  replace the working notes (`Architecture.md`, `BASELINE_V9.md`,
  `STRUCTURE_AUDIT.md`, `TASKS.md`, which stay local).
- Provenance template `data/sources.example.json` kept; the real
  `data/sources.json` describes local collections.

### Changed

- Repository published as `mandibulinha8/vital-preset-generator` with
  unified commit authorship and a conventional-commit history.
- `.gitignore` extended: local working documents, coverage, logs,
  environment files, build artifacts and OS junk.
