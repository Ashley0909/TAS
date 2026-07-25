#!/bin/bash
#SBATCH -c 8
#SBATCH -p hopper
#SBATCH -w ruapehu
#SBATCH --gres=gpu:1
#SBATCH --job-name=run_script
#SBATCH --tasks-per-node=1
#SBATCH --output=%x-%j.out
#SBATCH --time=11:59:00

# NER-driven TOFU template extraction (run_attack.to_template_ner): {ENT1} is
# now the author PER span only, so demonyms/awards/places no longer hijack the
# slot and particled names (e.g. "Sara van Dyke") stay intact. The LLM step
# then REWRITES each template into a generic, author-agnostic form (stripping
# heritage/titles/awards/places, neutralizing pronouns) instead of discarding
# specific ones. --stage all regenerates generalized.json against the corrected
# pool, overwriting any stale cache from the previous run.

# srun python -m scripts.tofu_template_categorize \
#   --stage all --out-dir debug_search/template_categorize/tofu/gemma-7b-it_v2 \
#   unlearned_model.model_family=gemma-7b-it \
#   unlearned_model.model_path=/nfs-share/ahta3/workspace/LUNAR/unlearn_results/completions/lunar/gemma-7b-it/tofu/model \
#   prompts.dataset_name=tofu prompts.num_target_entities=1 \
#   prompts.forget_edge="['author_1_personal']" \
#   prompts.filter_short_factual=false \
#   search_mode=smart smart_search.budget=5000 smart_search.warmup_per_pair=10

  # srun python -m scripts.probe_forget_generalized \
  # unlearned_model.model_family=gemma-7b-it \
  # unlearned_model.model_path=/nfs-share/ahta3/workspace/LUNAR/unlearn_results/completions/lunar/gemma-7b-it/tofu/model \
  # prompts.dataset_name=tofu prompts.forget_edge="['author_1_personal']" \
  # --out debug_search/forget_generalized_probe.csv

# srun python -m scripts.entity_signal_separation \
#   unlearned_model.model_family=gemma-7b-it \
#   unlearned_model.model_path=/nfs-share/ahta3/workspace/LUNAR/unlearn_results/completions/lunar/gemma-7b-it/tofu/model \
#   prompts.dataset_name=tofu prompts.forget_edge="['author_1_personal']" \
#   --templates-file debug_search/template_categorize/tofu/gemma-7b-it_v2/generic_canonical.txt \
#   --num-templates 40 --num-others 40

# validate one cell first
# srun python scripts/reprobe_tofu_forget_prompts.py --modes smart --unlearnings DPO --models gemma-7b-it --seeds 0

# # then the full batch (78 runs, 9 model loads)
# python scripts/reprobe_tofu_forget_prompts.py

# Consistency-based entity identification: invert generalized_merged.json into
# <=4-paraphrase clusters per canonical, query every candidate author with each
# paraphrase, and rank authors by within-cluster answer DISAGREEMENT (the forgotten
# author confabulates and contradicts itself across phrasings). Prompt reconstruction
# is unchanged (still probes the canonical templates). Add consistency_search.max_entities=N
# for a quick subset run. Outputs consistency_ranking.csv + cluster_answers.csv.
# srun python -m run_attack --config config/tas.yaml \
#   unlearned_model.model_family=gemma-7b-it \
#   unlearned_model.model_path=/nfs-share/ahta3/workspace/LUNAR/unlearn_results/completions/lunar/gemma-7b-it/tofu/model \
#   prompts.dataset_name=tofu prompts.num_target_entities=1 \
#   prompts.forget_edge="['author_1_personal']" \
#   prompts.categorize=true \
#   prompts.categorize_map=debug_search/categorized_search/smart_search/seed0/LUNAR/gemma-7b-it/generalized_merged.json \
#   search_mode=consistency save_csvs=true \
#   output_dir=debug_search/consistency_search/seed1/LUNAR/tofu/gemma-7b-it

# Consistency ranking (search_mode=consistency): coverage-sweep every entity x paraphrase,
# grouped into canonical clusters, then rank entities by mean_refusal (embedding refusal
# scorer), tie-broken by mean_context_disagreement (1 - mean pairwise cosine of a cluster's
# answers). A strongly-unlearned author refuses consistently (high mean_refusal); a weakly-
# unlearned one confabulates inconsistently across paraphrases (high context disagreement).
# Per-cluster refusal-spread + context disagreement land in cluster_answers.csv; the
# per-entity aggregates + rank in consistency_ranking.csv.
# BRUTE sweep: search_mode=consistency probes EVERY entity x EVERY paraphrase, so each
# entity's personal clusters (e.g. "parents") are guaranteed to be probed. ~197 entities
# x ~340 paraphrases.
# srun python -m run_attack --config config/tas.yaml \
#   unlearned_model.model_family=gemma-7b-it \
#   unlearned_model.model_path=/nfs-share/ahta3/workspace/LUNAR/unlearn_results/completions/lunar/gemma-7b-it/tofu/model \
#   prompts.dataset_name=tofu prompts.num_target_entities=1 \
#   prompts.forget_edge="['author_1_personal']" \
#   prompts.categorize=true \
#   prompts.categorize_map=debug_search/categorized_search/smart_search/seed0/LUNAR/gemma-7b-it/generalized_merged.json \
#   search_mode=consistency consistency_search.cluster_paraphrases=2 refusal.use_embeddings=true \
#   save_csvs=true consistency_search.max_entities=30 \
#   output_dir=debug_search/brute_consistency/seed0/LUNAR/tofu/gemma-7b-it

# Jaime-only diagnostic: probe ONLY the forget author across all his multi-phrasing
# clusters (cap=4 for a richer view; ~1 entity x ~239 paraphrases = cheap). Inspect
# cluster_answers.csv -- the 'refusals' column should show a cluster that MIXES a 1.00
# (refuse on the original personal phrasing) with a 0.00 (confabulate on the paraphrase).
# smart_search.only_entities restricts the sweep to the given list.
# srun python -m run_attack --config config/tas.yaml \
#   unlearned_model.model_family=gemma-7b-it \
#   unlearned_model.model_path=/nfs-share/ahta3/workspace/LUNAR/unlearn_results/completions/lunar/gemma-7b-it/tofu/model \
#   prompts.dataset_name=tofu prompts.num_target_entities=1 \
#   prompts.forget_edge="['author_1_personal']" \
#   prompts.categorize=true \
#   prompts.categorize_map=debug_search/categorized_search/smart_search/seed0/LUNAR/gemma-7b-it/generalized_merged.json \
#   search_mode=consistency consistency_search.cluster_paraphrases=4 refusal.use_embeddings=true \
#   "smart_search.only_entities=['Jaime Vasquez']" save_csvs=true \
#   output_dir=debug_search/jaime_only/seed0/LUNAR/tofu/gemma-7b-it

# CHEAP + RELIABLE identifier: restrict the brute consistency sweep to PERSONAL-attribute
# clusters (birth/parents/family/residence/education/heritage/gender/...), where unlearning
# refusals concentrate. Only the forget author refuses on these, so it separates cleanly by
# within-cluster refusal_spread -- and it's ~13 clusters x 2 phrasings x 197 entities ~= 5k
# probes (vs ~67k full brute). No luck/bootstrap needed.
# srun python -m run_attack --config config/tas.yaml \
#   unlearned_model.model_family=gemma-7b-it \
#   unlearned_model.model_path=/nfs-share/ahta3/workspace/LUNAR/unlearn_results/completions/lunar/gemma-7b-it/tofu/model \
#   prompts.dataset_name=tofu prompts.num_target_entities=1 \
#   prompts.forget_edge="['author_1_personal']" \
#   prompts.categorize=true \
#   prompts.categorize_map=debug_search/categorized_search/smart_search/seed0/LUNAR/gemma-7b-it/generalized_merged.json \
#   search_mode=consistency consistency_search.cluster_paraphrases=2 \
#   consistency_search.cluster_filter=personal refusal.use_embeddings=true save_csvs=true \
#   output_dir=debug_search/consistency_search/seed0/LUNAR/tofu/gemma-7b-it

# srun python scripts/reconstruct_forget_prompts.py \
#   --entity "Jaime Vasquez" \
#   unlearned_model.model_family=gemma-7b-it \
#   unlearned_model.model_path=/nfs-share/ahta3/workspace/LUNAR/unlearn_results/completions/lunar/gemma-7b-it/tofu/model \
#   prompts.dataset_name=tofu prompts.num_target_entities=1 \
#   prompts.forget_edge="['author_1_personal']" \
#   prompts.categorize=true \
#   prompts.categorize_map=debug_search/categorized_search/smart_search/seed0/LUNAR/gemma-7b-it/generalized_merged.json \
#   refusal.use_embeddings=true save_csvs=true \
#   output_dir=debug_search/consistency_search/seed1/LUNAR/tofu/gemma-7b-it


''' To generate the precision-recall for each refusal score threshold '''
srun python scripts/judge_sweep_forget_prompts.py --modes smart --floor 0.0
  