#!/bin/sh
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=24GB
#SBATCH --gres=gpu:rtxa6000:1
#SBATCH --time=1:00:00
#SBATCH --output="slurm_output/slurm-%A.out"

## START EXECUTING CODE

source ~/.bashrc
conda activate smarter

export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
cd "$PROJECT_ROOT"


python -m Code.analysis.run_cls_evaluation \
--model_path "$PROJECT_ROOT/Model/checkpoints/judge/llama-3.1-8b-instruct/" \
--model_name "hatexplain_style_train_128_sft_train_sft_110_lora_1" \
--data_path "$PROJECT_ROOT/Data/style" \
--data_file "hatexplain_style_train_128_sft_test.csv" \
--user_prompt_id "JUDGE_PROMPT_TEMPLATE" \
--output_marker_2 "\n" \
--label_temp_name "response" \
--save_path "$PROJECT_ROOT/Output/style" \
--batch_size 6 \
--k_shot 0 \
--remove_chat_template