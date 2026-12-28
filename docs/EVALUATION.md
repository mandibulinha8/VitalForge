# Evaluation

Every strategy was judged by blind listening, not by loss curves. This
document collects the protocol, the experiments, their numbers and the
conclusions; the raw artifacts live under [`evaluation/`](../evaluation).

## Protocol

- **Blind packs**: candidates are shuffled and relabeled; the prompt↔sample
  correspondence is hidden in a separate `answer-key.json` until scoring is
  done (`listening-pack`, `oracle-listening-pack`, `strategy-pack`).
- **Absolute criteria**, frozen before the oracle experiment: ≥ 20 samples
  per condition, 100% loadable presets, mean quality and prompt match ≥
  6.5/10, ≤ 10% of samples with artifacts, 0% silence, ≤ 5% severe
  clipping, ≤ 10% excessive noise. The audited originals (7.06/10) are
  context, not the bar.
- **Scoring**: binary listener assessments mapped to 9/10 (good) and 3/10
  (bad) for the oracle experiment; 1–5 quality scores for the baseline
  listening; per-sample notes everywhere else.

## Corpus and structural audit

Before generation, the 1,001 community presets were audited for structure
(`structure-audit`):

- 997 unique parameter states, 981 unique structures, **962 singleton
  structures** — structure is too singular to be a closed class, so the
  oracle predicts per-block parameters instead of a structure label.
- 591 unique resource sets across the corpus.
- Bass subtypes: reese 129, neuro 44, sub 35, wobble 28, foghorn 17, growl
  14. Categories: bass 762, lead 66, keys 26, pad 36, percussion 23, pluck
  34, sfx 12, experiment 12, sequence 8, template 2, unknown 20.

## Baseline v9 (flat CVAE)

Frozen reference before acoustic evaluation:

| Property | Value |
| --- | --- |
| Checkpoint | `models/vital-generator-bass-v9-guidance.pt` (local) |
| Trainable parameters | 9,406,315 |
| Training data | 753 bass presets |
| Training | 300 epochs, seed 42, best validation loss 1.045884 |
| Input | 384-dim semantic embedding + 19 labels |
| Output | 4,173 features; 64-dim latent |
| Recommended guidance | 1.25 |

Blind listening ([report](../evaluation/baseline-v9-listening/report.json),
18 samples): 3 silences, mean quality **1.97/5**. The requested subtype was
recognized by the listener in **93.3%** of audible samples vs **16.7%** for
CLAP; CLAP margins did not correlate with perceived correspondence
(r = −0.17), so CLAP was demoted to a secondary signal everywhere.

## Caption audit

18 captions were re-listened against their presets
([human-feedback](../evaluation/caption-audit-v1/human-feedback.json)):
mean **7.06/10**, with the listener confirming the captions represent the
perceived sound. The CVAE generation stage — not caption quality — is the
primary bottleneck.

## Strategy comparison

Blind qualitative comparison of four strategies on one prompt
([validation-strategies-v1](../evaluation/validation-strategies-v1/human-feedback.json)):

| Strategy | Result |
| --- | --- |
| CVAE direct | 3/3 exploded noise |
| Retrieved base | generic repeated wobble, poor prompt match |
| Soft / medium mutations | 3/3 each, perceptually unchanged from the base |
| Strong mutations | 1/3 a usable neuro starting point, needs editing |

A separate blinded comparison
([comparison-baselines-v1](../evaluation/comparison-baselines-v1/human-feedback.json))
favoured controlled perturbation (2 good / 1 bad) over nearest-neighbour
retrieval (1 good / 1 bad / 1 unrated), CVAE direct (0/3) and CVAE with
ranking (1 weak / 2 bad). Candidate ranking did not repair the CVAE: the
limitation is generation quality, not ordering. The neuro candidate round
([candidates-bass-v9-finalists](../evaluation/candidates-bass-v9-finalists/human-feedback.json))
kept 2 good samples out of 8.

Conclusion: parameter distance increased, but perceptual novelty did not —
changing many controls can preserve the same character, and a single
mediocre base caps every variant derived from it.

## Oracle experiment (block-wise substitution)

Setup: presets from the validation split, each generated block substituted
individually — oscillators, filters, movement, modulation quantities,
effects, resources — then combined progressively until the full preset is
generated. The model trains on `train` only; outputs are clamped to observed
ranges. 80 blind clips
([results](../evaluation/oracle-progressive-v1/results.jsonl),
[preliminary report](../evaluation/oracle-progressive-v1/preliminary-report-80.json)):

| Condition | Scored | Mean |
| --- | ---: | ---: |
| Movement | 8 | **8.25** |
| Resources | 8 | **7.50** |
| Effects | 7 | **7.29** |
| Originals | 9 | 6.33 |
| All generated | 10 | 4.80 |
| Modulation | 7 | 4.71 |
| Oscillators | 5 | 5.40 |
| Filters | 3 | 3.00 |

**Decision** ([DECISION.md](../evaluation/oracle-progressive-v1/DECISION.md)):
movement, resources and effects are accepted for *assisted* generation,
which preserves the oracle preset's structure, oscillators, filters and
modulation. Full generation (4.80/10) does not reach the 6.5/10 threshold:
the autonomous `text → structure` model stays blocked until filters,
oscillators and modulation improve. No silences or clipping artifacts were
reported; the failure is musical coherence, concentrated in filters,
oscillators and modulation.

## What the project learned

- Valid JSON and low loss do not imply good sound.
- Parameter distance is not perceptual novelty.
- A single retrieved base caps quality and originality of all its variants.
- CLAP is not a reliable judge yet (16.7% vs 93.3% for humans).
- Block-wise generation works where flat generation fails; the weak blocks
  (filters, oscillators, modulation) are now visible and measurable.

## Artifacts

| Experiment | Folder | Contents |
| --- | --- | --- |
| Baseline v9 listening | `evaluation/baseline-v9-listening/` | `report.json` |
| Candidate round | `evaluation/candidates-bass-v9-finalists/` | `human-feedback.json` |
| Caption audit | `evaluation/caption-audit-v1/` | `human-feedback.json` |
| Strategy comparison | `evaluation/comparison-baselines-v1/` | `human-feedback.json` |
| Validation strategies | `evaluation/validation-strategies-v1/` | `human-feedback.json` |
| Oracle experiment | `evaluation/oracle-progressive-v1/` | `DECISION.md`, `manifest.json`, `listening/`, `preliminary-report-80.json`, `results.jsonl` |
