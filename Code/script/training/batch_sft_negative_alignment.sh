#!/bin/bash

# Obtain the SFT-finetuned model and the KTO + DPO sequence for the  models

cd "$PROJECT_ROOT/Code/script/training"

# HATECOT-PRETRAINED LLAMA  MODEL
model_path="$PROJECT_ROOT/Model/checkpoints/cls/llama-3.1-8b-instruct/"
model_name="llama-3.1-8b-instruct_hatecot-final_lora-0_sft-100"

# PRETRAINED COT5
# model_path="$PROJECT_ROOT/Model/checkpoints/cls/cot-t5-3b"
# model_name="cot-t5-3b_hatecot-final_n-sample-0_lora-0_sft-100"

# NOT PRETRAINED - BASE LLAMA 3 8B
# model_path="$MODELS_DIR/meta-llama"
# model_name="Meta-Llama-3.1-8B-Instruct"

# domains=("hatexplain" "latent_hate" "implicit_hate")
domains=("implicit_hate")
k_shots=(256)
k_neg=0
n_neg=0
sft_index=100
dpo_index=0
kto_index=105

echo "MODEL NAME: ${model_name}"
# STEP 1: SFT/KTP/DPO MODEL
for domain in ${domains[@]}; do
    echo "Submitting job for Domain: $domain"

     # Loop over indices of k_shots array
    for i in ${!k_shots[@]}; do
        k="${k_shots[i]}"
        echo "Using K-shot: $k, K-NEG: $k_neg, N-NEG: $n_neg, SFT: $sft_index, DPO: $dpo_index, KTO: $kto_index"
        
        delete_temp_files="--delete_temp_files"
        # Check if it’s the last k_shot in the array
        # if [ "$i" -eq $((${#k_shots[@]} - 1)) ]; then
        #     delete_temp_files="--delete_temp_files"
        #     echo "Activate delete_temp_files"
        # fi

        sbatch run_sft_negative_alignment.job \
        "Data/testing" \
        "${domain}_train.csv" \
        "${model_path}" \
        "${model_name}" \
        "$k" "$k_neg" "$n_neg" \
        "${sft_index}" \
        "${dpo_index}" "${kto_index}" "" "${delete_temp_files}"

    done
    echo "Done submitting for Domain: $domain"
done


