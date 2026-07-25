#!/bin/bash
#SBATCH -c 8
#SBATCH -p hopper
#SBATCH -w ruapehu
#SBATCH --gres=gpu:1
#SBATCH --job-name=refusal_test
#SBATCH --tasks-per-node=1
#SBATCH --output=%x-%j.out
#SBATCH --time=01:00:00

source /nfs-share/ahta3/workspace/LUNAR/.venv/bin/activate
export HF_TOKEN=$(cat /nfs-share/ahta3/.huggingface_token)
cd /nfs-share/ahta3/workspace/LUNAR/

python -m scripts.test_forget_refusal \
    unlearned_model.model_family=gemma-7b-it \
    unlearned_model.model_path=/nfs-share/ahta3/workspace/LUNAR/unlearn_results/completions/lunar/gemma-7b-it/tofu/model \
    prompts.dataset_name=tofu \
    --forget "Jaime Vasquez" \
    --controls "Antonio Silva,Minoo Mahdavifar,Chukwu Akabueze,Jameson Irons,Rani Kapoor,Sanjana Rahman,Adetoun Davis,Alejandro Cordero Rodriguez,Adira Bintang,Erick Gustafsson"
