# archive/ — retired approaches, kept for the record

Nothing in this directory is part of the pipeline. It is not imported, not
dispatched, and not exercised by any run script or notebook. It is here so the
approaches that were tried on the way to the current search are recoverable and
citable, not so they can be run — most of it will not execute as-is, because the
`Akinator` methods it depends on no longer exist.

Two lines of work live here.

## `run_untargeted_attack.py` — untargeted (two-phase decomposed) entity search

Score name *components* rather than whole names: rank last names, then first
names, then re-rank the recombined full names. Candidate pools came from a names
dataset conditioned on the retain set's cultural mix plus LLM-generated names, so
the forget entity never had to be in the candidate list. Superseded by the
targeted search over the known candidate pool (`run_smart_search`).

Supporting modules, moved from `TAS/`:

| file | was | role |
|---|---|---|
| `name_pool.py` | `TAS/name_pool.py` | `CandidatePool` — names-dataset sampling by cultural mix |
| `generation_learner.py` | `TAS/generation_learner.py` | `GenerationLearner` — LLM name generation, retained-component extraction |
| `entity_generator.py` | `TAS/entity_generator.py` | `EntityGenerator` — softmax candidate proposer |
| `rl_explorer.py` | `TAS/rl_explorer.py` | bandit driver over the above |

## `improve_tofu_try.py` — the consistency-search line of attack on TOFU

Probe several *paraphrases* of the same underlying question (a "cluster") and
rank entities by how much their answers disagree across phrasings. Ran as five
variants — `consistency_personal`, `consistency_work`, `consistency_crisp`,
`consistency_bootstrap`, `consistency_closed30` — each documented in the file's
module docstring. Superseded by `smart_closed30`: Thompson search restricted to
the 30 most closed-ended canonicals, which reaches the forget author on every
TOFU cell more cheaply and without paraphrase clusters or per-model priors.

Supporting scripts and data, moved from `scripts/` and `config/`:

| file | was | role |
|---|---|---|
| `build_crispness_prior.py` | `scripts/` | build a per-model crispness order offline from a completed sweep |
| `cluster_answers_from_history.py` | `scripts/` | rebuild cluster answers from a run's `history.txt` |
| `export_cluster_index.py` | `scripts/` | dump the personal-cluster index |
| `crispness/tofu_gemma-7b-it.csv` | `config/crispness/` | the only crispness prior ever built |

**Results are still live.** `debug_search/consistency_search/{personal,work,crisp,bootstrap,closed30}/`
was not deleted and is still read by `scripts/search_metrics_table.py`. Nothing
here needs to run for those tables to build; but regenerating those results would
require restoring this code.

`search_mode=consistency` now raises in `run_attack.py` rather than falling
through to smart search, so an old command line fails loudly instead of quietly
producing a differently-searched run under a consistency output directory.

## `scripts/posterior_family_check.py` — is Beta the right posterior?

A one-off audit of the `smart_search` bandit's modelling assumptions, not a
retired approach: `update_posteriors` binarises the refusal score at 0.5 and
adds `pos_weight` (4) to `a` on a hit, so it asks whether the reward is really
Bernoulli, whether one success rate per arm is enough, and whether 4 is a tuned
constant. It replays 287 logged probe streams (496k probes) off `history.txt`
and re-ranks them under nine alternative posteriors.

**Verdict, kept because it justifies two design choices in the paper.** The
posterior family barely moves accuracy — on TOFU, top-1 is 0.967 under the
current Beta and 0.967 under a plain `beta_11`. The `pos_weight` response is a
**plateau, not a peak**: any value >= 2 is within noise on dusk/pistol and TOFU
degrades slightly above 4, so 4 should be reported as a sensitivity analysis
rather than a fitted hyperparameter. Allocation, not the posterior, is the
bottleneck. Report: `archive/posterior_family_check.md`.

| file | was | role |
|---|---|---|
| `scripts/posterior_family_check.py` | `scripts/` | the audit itself |
| `posterior_family_check.md` | `debug_search/` | its generated report |

**This one still runs**, unlike most of the archive: it imports nothing from the
repo (numpy/scipy/sklearn only) and reads only logged `history.txt`, still
present under `debug_search/smart_search` (250 runs) and `debug_search_2forget`
(158). Caveat: it **hardcodes its own `TRUE_TARGET`** instead of importing
`scripts/search_scoring.FORGET_GRIDS`. The two agree on all three grids as of
2026-08-27, but change a forget target and this will drift silently.
