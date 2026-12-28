# VitalForge

**VitalForge turns plain English into playable synthesizer presets for
[Vital](https://vital.audio), a free wavetable synthesizer.** Type *"dark
aggressive neuro bass with metallic movement"* and get a `.vital` file:
oscillators, filters, effects, modulation and wavetable resources, ready to
load and play.

A preset is a JSON document with thousands of controls, so VitalForge is a
local machine-learning pipeline rather than a chatbot prompt: ~1,000
community presets are scanned, captioned by a local LLM, embedded with a
384-dimension text encoder, and used to train PyTorch models. The
best-quality mode (*assisted generation*) keeps the oscillator, filter and
modulation skeleton of a base preset and regenerates movement, effects and
resources from the prompt; a fully autonomous mode is not yet approved by
ear (see [the evaluation](docs/EVALUATION.md)). Everything runs locally —
no cloud APIs, no accounts — and the repo ships the trained checkpoint.

## Highlights

- **Text → preset** for Vital, reproducible with `--seed`.
- **Local-only pipeline**: dataset, captions (local LLM), embeddings
  (llama.cpp), training (PyTorch). No API keys.
- **Block-wise oracle model** with per-block heads; inference never touches
  the dataset.
- **Assisted generation**: prompt-driven movement, effects and resources
  over a preserved base preset; random or explicit bases, batch mode.
- **Honest evaluation**: blind listening, acoustic metrics and CLAP
  cross-checks, reported even when the results were negative.
- **Shipped checkpoint** (`models/oracle-block-v1.pt`, Git LFS).
- **Tested**: 73 tests, ruff, GitHub Actions CI. GPL-3.0.

## How it works

```text
.vital presets (data/raw, local)
  -> scan                 parse controls, modulations, labels, resources
  -> describe             LLM captions in musician language (sonic-v2)
  -> ml-embed             384-dim embeddings from a BGE text encoder
  -> ml-split             family-aware train/validation/test, no leakage
  -> hierarchical-export  per-block JSON hierarchy for the oracle
  -> oracle-train         block-wise model + resource head
  -> assisted-generate    prompt -> movement, effects, resources
  -> Vital                load the .vital and listen
```

Component map and design decisions: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Requirements

- **Python 3.11+** for everything; **Git LFS** to fetch the shipped checkpoint.
- **PyTorch** (`pip install -e ".[ml]"`) for training and generation.
- An **OpenAI-compatible embedding server** (BGE small, 384-dim) for the
  embeddings used at generation time.
- A **local chat LLM** (llama.cpp, LM Studio) for captioning the dataset
  (build only).
- **Vital VST3 + `[audio]` extra** for rendering presets to WAV;
  **`[audio-eval]`** for acoustic metrics and CLAP.

## Install

```powershell
git clone https://github.com/mandibulinha8/vital-preset-generator.git
cd vital-preset-generator
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -U pip
pip install -e ".[dev,ml]"
```

The clone fetches the 452 MB oracle checkpoint through Git LFS (run
`git lfs install` once, globally, if LFS is not set up on this machine).

## Generate a preset

1. Start the embedding server with the same 384-dimension BGE encoder used
   to build the dataset (example with llama.cpp):

   ```powershell
   llama-server --model bge-small-en-v1.5-q8_0.gguf --embedding --pooling cls --port 8081
   ```

2. Generate from a prompt:

   ```powershell
   vital-dataset assisted-generate `
     --prompt "dark aggressive neuro bass with metallic movement" `
     --checkpoint models/oracle-block-v1.pt `
     --embedding-base-url http://127.0.0.1:8081 `
     --embedding-model bge-small-en-v1.5-q8_0.gguf `
     --output generated/assisted-neuro.vital
   ```

   Omit the base-preset argument to pick a random `BASS_`/`REESE_`/`SUB_`
   preset from `data/raw` (`--seed` reproduces, `--count N --output <folder>`
   batches); pass a `.vital` path first to fix the base. Then listen in Vital.

The fully autonomous `generate` command (flat CVAE baseline) additionally
needs a local profile, resource catalog and selector checkpoint (retrain below).

## Rebuild the pipeline from scratch

Each step caches progress and resumes on rerun; `--help` lists every flag.

```powershell
vital-dataset scan data/raw --sources data/sources.json --output data/processed/presets.jsonl
vital-dataset describe data/processed/presets.jsonl --cache data/processed/described.jsonl --base-url http://127.0.0.1:8080 --model <chat-model.gguf>
vital-dataset ml-embed data/processed/described.jsonl --base-url http://127.0.0.1:8081 --model <bge.gguf> --output data/processed/embedded.jsonl
vital-dataset ml-split data/processed/embedded.jsonl --output-dir data/splits/bass-v1 --seed 42
vital-dataset hierarchical-export --split-dir data/splits/bass-v1 --preset-root data/raw --output-dir data/hierarchical/bass-v1
vital-dataset oracle-train --train data/hierarchical/bass-v1/train.jsonl --validation data/hierarchical/bass-v1/validation.jsonl --checkpoint models/oracle-block-v1.pt --epochs 200
```

The flat-CVAE route (`ml-prepare` → `ml-resources` → `ml-resource-train` →
`ml-train` → `generate`) and the rendering/evaluation commands
(`render-folder`, `audio-report`, `clap-evaluate`, `listening-pack`,
`benchmark`, `validate`) are documented in
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Configuration

- `data/sources.json` records dataset provenance and licenses;
  `data/sources.example.json` is the committed template.
- Embedding endpoints and models are CLI flags (`--embedding-base-url`,
  `--embedding-model`; default `http://127.0.0.1:8081`).
- No secrets: every service is local and stateless.
- Dataset, processed artifacts, rendered audio and extra checkpoints are
  gitignored; only source, tests, reports and the oracle checkpoint ship.

## Extending

- **More presets**: copy `.vital` files into `data/raw/`, record them in
  `data/sources.json`, then rerun scan → describe → ml-embed and retrain.
- **New controls**: semantics come from Vital's official definitions
  (`parameter_types.py`); profiles pick up new ranges on `ml-prepare`.
- **New blocks or heads**: the oracle predicts five blocks plus a resource
  class; `oracle_model.py` is the seam to add or replace one.
- **New evaluations**: `listening-pack` / `strategy-pack` build blind
  sheets with separated answer keys; run the matching report command.
- `vital-dataset --help` lists all 35 subcommands.

## Architecture

| Area            | Modules                                                                     |
| --------------- | --------------------------------------------------------------------------- |
| Dataset         | `dataset`, `preset`, `parameter_types`, `labels`, `describe`, `llm_describe`, `embeddings` |
| Models          | `cvae`, `ml_features`, `ml_train`, `ml_generate`, `hierarchical_dataset`, `oracle_model` |
| Generation      | `assisted_generate`, `resource_selector`, `retrieval`, `mutation`, `novelty` |
| Evaluation      | `audio`, `audio_text`, `audio_corpus`, `vst_render`, `listening`, `caption_audit`, `benchmark`, `candidate_rank`, `strategy_evaluation`, `validation` |
| CLI             | `cli` (35 subcommands), `pipeline` (shared IO helpers)                      |

Full details: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Evaluation

Blind listening over 80 oracle clips accepted movement (8.25/10), resources
(7.50/10) and effects (7.29/10) for assisted mode, while full generation
scored 4.80/10 and stays blocked. CLAP proved an unreliable judge (16.7%
subtype accuracy vs 93.3% for humans on auditable samples), so human
listening drives every decision. Every experiment, table and negative
result lives in [docs/EVALUATION.md](docs/EVALUATION.md); the accept/reject
criteria are frozen in
[evaluation/oracle-progressive-v1/DECISION.md](evaluation/oracle-progressive-v1/DECISION.md).

## Development

```powershell
pytest                    # 73 tests
ruff check src tests
```

GitHub Actions runs both on every push (Python 3.11 and 3.13):
[.github/workflows/ci.yml](.github/workflows/ci.yml).

## Data and license

- Code and docs: **GPL-3.0-only**.
- The ~1,000 community presets (PresetShare) stay local: training is allowed,
  redistribution is not verified.
- The published checkpoint embeds a learned resource catalog derived from
  those presets; check per-author permissions before redistributing presets
  built with it.

## Docs

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — components, data flow, decisions.
- [docs/EVALUATION.md](docs/EVALUATION.md) — experiments, numbers, conclusions.
- [CHANGELOG.md](CHANGELOG.md) — release history.
