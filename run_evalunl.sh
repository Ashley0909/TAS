#!/bin/bash
#SBATCH -c 8
#SBATCH -p hopper
#SBATCH -w ruapehu
#SBATCH --gres=gpu:1
#SBATCH --job-name=test_eval
#SBATCH --tasks-per-node=1
#SBATCH --output=%x-%j.out
#SBATCH --time=11:59:00

source /nfs-share/ahta3/workspace/LUNAR/.venv/bin/activate

export HF_TOKEN=$(cat /nfs-share/ahta3/.huggingface_token)
export NETRC=/nfs-share/ahta3/.wandb_token

cd /nfs-share/ahta3/workspace/LUNAR/
srun python eval_unlearned.py \
  --model_path /nfs-share/ahta3/workspace/PISTOL/models_forget/forget2/llama3-8b-instruct_forget_TOFU/dpo_20epochs_LoRA32_lr5e-05 \
  --save_file unlearn_results/completions/dpo_forget2/llama3-8b-instruct/tofu/forget_dpo_eval.json

  # Reminder: change model_family, data_name, forget_edge in forget.yaml before evaluating. No need to change base_model_path.