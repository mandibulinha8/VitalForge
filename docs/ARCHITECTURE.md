# Architecture

## Goal

Train an autonomous model that generates new Vital bass presets conditioned on
a text description, and judge them by the sound they produce, not only by
their parameters. After training, inference consults neither the dataset nor
any existing preset.

The project is experimental. It writes valid presets that load in Vital VST3,
but no strategy yet produces new, good-quality presets consistently: the
flat CVAE and single-base perturbation were both rejected by ear, while the
block-wise oracle is accepted for *assisted* generation
([DECISION.md](../evaluation/oracle-progressive-v1/DECISION.md)).

## Components

### Dataset

The pipeline scans `.vital` presets and extracts their JSON, controls,
modulations, resources and metadata. Captions are generated with a local LLM
in musician language (timbre, weight, texture, movement, space, genre,
musical use) and turned into 384-dimension embeddings by an OpenAI-compatible
server (llama.cpp with a BGE encoder).

Rows are separated by family, content hash and parameter hash to prevent
leakage between train, validation and test. The original presets and their
resources are not published because their redistribution permission is not
verified; only the provenance record (`data/sources.json`) is committed.

### Vital representation

Parameter types follow the official Vital definitions
(`parameter_types.py`). The profile stores continuous, binary, categorical
and indexed controls, observed ranges, modules and modulation routes.

The preset writer preserves the full JSON structure of a real preset. For
rendering, the JSON is injected into a valid VST3 container and loaded in the
official Vital plugin through Pedalboard (`vst_render.py`).

### Generators

Three generation strategies exist; two are historical baselines and one is
current:

- **Flat CVAE** (`cvae.py`, `ml_train.py`, `ml_generate.py`): conditioned on
  embeddings, category and labels; trained only on the `train` split. A
  separate selector (`resource_selector.py`) assigns wavetables and LFOs.
  Kept as a baseline: its outputs degraded into noise in every blind test.
- **Retrieval + mutation** (`retrieval.py`, `mutation.py`, `novelty.py`):
  retrieves a compatible base from `train` with MMR diversity, then applies
  reproducible mutations to active modules at `soft`/`medium`/`strong`
  intensity, preserving structure, routes and embedded resources. Kept as a
  diagnostic reference: parameter distance did not translate into perceptual
  novelty.
- **Block-wise oracle** (`oracle_model.py`, `hierarchical_dataset.py`): the
  current model. A shared conditioned trunk predicts five block heads
  (oscillators, filters, movement, modulation, effects) plus a discrete
  resource head. Outputs are clamped to ranges observed in `train` and
  discrete decisions to observed values. The checkpoint stores the layout
  (ranges + resource catalog), so inference loads only the base preset, the
  checkpoint and the embedding server — never the dataset.

### Assisted generation

`assisted_generate.py` is the accepted high-quality mode. It embeds the
prompt, predicts the *weak* blocks (movement, effects, resources) and copies
the *stable* blocks (global structure, oscillators, filters, modulation) from
a base preset. The base can be passed explicitly, chosen randomly among
`BASS_`/`REESE_`/`SUB_` presets (`--seed` for reproducibility), or batched
(`--count N`), reusing the embedding and checkpoint for the whole batch.

### Evaluation

The project automates:

- structural validation of presets (`validation.py`);
- controlled MIDI rendering through Vital VST3 (`vst_render.py`,
  `audio_corpus.py`);
- silence, clipping, noise and whistle detection (`audio.py`);
- spectral, dynamic and stereo metrics;
- parametric distance to the base and diversity between candidates
  (`novelty.py`, `audio_selection.py`);
- blind listening packs with separated answer keys (`listening.py`,
  `oracle_listening.py`, `strategy_evaluation.py`);
- audio-text alignment with CLAP (`audio_text.py`) — secondary signal only.

## Data flow

```text
data/raw/*.vital
  └─ scan ────────────► data/processed/presets.jsonl
       └─ describe ───► described.jsonl   (LLM captions, resumable cache)
            └─ ml-embed ► embedded.jsonl  (384-dim vectors, resumable)
                 └─ ml-split ► data/splits/bass-v1/{train,validation,test}.jsonl
                      ├─ hierarchical-export ► data/hierarchical/bass-v1/
                      │    └─ oracle-train ► models/oracle-block-v1.pt
                      │         └─ assisted-generate ► generated/*.vital
                      └─ ml-prepare/ml-resources/ml-train ► CVAE baseline
                           └─ generate ► generated-v8/*.vital
```

Rendering and evaluation sit beside this flow: `render-folder`,
`audio-report`, `clap-evaluate`, `listening-pack`, `benchmark`, `validate`,
`rank-candidates`, `compare-baselines`, `structure-audit`.

## Design decisions

- **No RAG at inference.** The generator does not select existing presets by
  similarity; retrieval appears only in the (rejected) mutation baseline.
- **Ranges from `train` only.** Validation and test never widen the model's
  limits; the checkpoint embeds them so inference is dataset-free.
- **Absolute acceptance criteria**, frozen before measurement: ≥ 20 samples
  per condition, 100% loadable presets, mean quality and prompt match ≥
  6.5/10, ≤ 10% artifacts, 0% silence, ≤ 5% severe clipping. The originals'
  7.06/10 mean is context, not the bar.
- **Human listening is the judge.** CLAP correlates poorly with human scores
  and is only a secondary signal; it is not used for the hierarchical corpus
  or the oracle experiment.
- **Honest negative results.** Every experiment, including the failed ones,
  is recorded in [docs/EVALUATION.md](EVALUATION.md) with its artifacts.

## Roadmap

The autonomous `text → structure` model is blocked until filters,
oscillators and modulation improve: full generation scored 4.80/10 in the
preliminary oracle test. The plan is to fix the weak blocks, repeat the
absolute-criteria evaluation, and only then train the complete generator
with conditional factorization or shared state between dependent modules.
