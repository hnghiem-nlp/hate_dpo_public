#!/bin/bash
#SBATCH --qos=<qos>
#SBATCH --partition=<partition>
#SBATCH --account=<account>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=24GB
#SBATCH --time=5:00:00
#SBATCH --output="slurm_output/slurm-%A.out"


# META SCRIPT TO OBTAIN THE OUTPUTS OF CLS MODULE CONDITIONED ON 
# POSITIVE AND NEGATIVE LABELS

####################################################################################
# RETRIEVE ARGUMENTS FOR ALL SUBSEQUENT STEPS
wait_time="${1:-200}"  # Default wait time to 5 minutes if not provided
model_path="${2:-"$PROJECT_ROOT/Model/checkpoints/cls/llama-3.1-8b-instruct"}"
model_name="${3:-"llama-3.1-8b-instruct_hatecot-train_n-sample-0_lora-0_sft-100"}"          
data_path="${4:-"$PROJECT_ROOT/Data/training"}"    
data_file="${5:-"hatecot_val_1.csv"}"        
config_index="${6:-1}"
config_index_2="${7:-2}"      
cls_prompt_option="${8:-"all"}" 
batch_size="${9:-18}"  
n_sample="${10:-0}" # Number of samples to generate for each prompt type, 0 means all samples       

# Set wait time to 2 hours if n_sample is 0
if [[ "$n_sample" == "0" ]]; then
    wait_time=3000  
fi

# Define cls_prompt_types based on the value of cls_prompt_type
if [[ "$cls_prompt_option" == "all" ]]; then
    cls_prompt_types=("positive" "negative")  # Set both prompt types if 'all' is specified
else
    cls_prompt_types=("$cls_prompt_option")  # Otherwise, use the single provided prompt type
fi

source ~/.bashrc
conda activate smarter

####################################################################################
# STEP 1`: Run the inference for each cls_prompt_type`
# cd "$PROJECT_ROOT/Code/script/inferencing"

# # # ! Submit jobs for each cls_prompt_type
# for cls_prompt_type in "${cls_prompt_types[@]}"; do
#     echo "Runnign inference for cls_prompt type: $cls_prompt_type with generation config $config_index"
#     sbatch run_pos_neg_cls.job "$cls_prompt_type" "$model_path" "$model_name" \
#             "$batch_size" "$data_path" "$data_file" "$n_sample" "$config_index"
# done


# echo "Runnign inference for cls_prompt type: POSITIVE with generation config $config_index_2"
# sbatch run_pos_neg_cls.job "positive" "$model_path" "$model_name" \
#             "$batch_size" "$data_path" "$data_file" "$n_sample" "$config_index_2"

# echo "Waiting for $wait_time seconds..."
# sleep "$wait_time"
# echo "Wait completed."
# # exit 0 

####################################################################################
# STEP 2: AFTER WAIT, RETRIEVE THE OUTPUT FILES AND COMBINE TO GET READY FOR JUDGES
# Format the directory to retrieve the output files from inference
short_model_name="${model_name%%_*}"
output_dir="$PROJECT_ROOT/Output/cls/${model_name}"
data_name="${data_file%.*}"

export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
cd "$PROJECT_ROOT"

# echo "Compiling positive and negative examples for judge..."
# python -m Code.inference.compile_data_for_judge \
#     --data_path "$output_dir" \
#     --data_name "$data_name" \
#     --n_sample "$n_sample" \
#     --config_index "$n_sample" \
#     --extension "csv" \
#     --config_index $config_index

# # echo "Compiled ONLY positive examples with diffrent generation_configs..."
# python -m Code.inference.compile_data_for_judge \
#     --data_path "$output_dir" \
#     --data_name "$data_name" \
#     --n_sample "$n_sample" \
#     --config_index "$n_sample" \
#     --extension "csv" \
#     --config_index 1 $config_index_2

# echo "Finishing compiling data for judge."
# exit 0

####################################################################################
# STEP 3: GET JUDGE'S EVALUATION 
output_dir="$PROJECT_ROOT/Output/cls/${model_name}"
data_name="${data_file%.*}"
judge_data_path="$output_dir"
formatted_data_name="${data_name//_/-}"

judge_model_path="$MODELS_DIR/meta-llama"
judge_model_name="Meta-Llama-3.1-8B-Instruct"


cd $PROJECT_ROOT/Code/script/inferencing

judge_config_indices=("$config_index" "$config_index_2")

judge_data_file="${formatted_data_name}_n-${n_sample}_cls-all_gen-config-${config_index}.csv"

echo "Judge Data Path: $judge_data_path"
echo "Judge Data File: $judge_data_file"
# exit 0 

# # # Loop through each config index
# for judge_config_index in "${judge_config_indices[@]}"; do
#     judge_data_file="${formatted_data_name}_n-${n_sample}_cls-all_gen-config-${judge_config_index}.csv"
    
#     sbatch run_judge_inference.job \
#         "$judge_data_path" \
#         "$judge_data_file" \
#         "$judge_model_path" \
#         "$judge_model_name" \
#         "$batch_size"
# done


####################################################################################
# STEP 4: MERGE DATA FOR JUDGE 
kto_gen_config=1
kto_n_sample=100

kto_data_path="$PROJECT_ROOT/Output/judge/${judge_model_name}"
# #NOTE: The kto file has format that appends from the previosu filename
kto_data_file="${formatted_data_name}-n-${n_sample}-cls-all-gen-config-${config_index}"

if [[ "$kto_n_sample" == "0" ]]; then
    kto_data_file="${kto_data_file}_prompt-JUDGE_gen-config-${kto_gen_config}.csv"
else
    kto_data_file="${kto_data_file}_n-${kto_n_sample}_prompt-JUDGE_gen-config-${kto_gen_config}.csv"
fi

./run_prepare_judge_kto.job "$kto_data_path" "$kto_data_file"

echo "FINISHING OBTAIN_CLS_POS_NEG SCRIPT"
conda deactivate
