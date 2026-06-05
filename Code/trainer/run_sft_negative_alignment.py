"""Script to sequentially run SFT_model, then KTO/DPO using negative samples"""

import random, argparse, time, sys
import pandas as pd 
from time import time

import torch
from trl import KTOConfig, KTOTrainer, DPOConfig, DPOTrainer

import Code.utils.prompt_templates as prompt_templates
from Code.utils.generation_util import reformat_explanation
from Code.utils.data_util import  * 
from Code.utils.prompt_util import  * 
from Code.utils.model_util import *
from Code.utils.helpers import * 

logger = setup_logger(__name__)


def argumentParser():
    parser = argparse.ArgumentParser()

    parser.add_argument('--task', type=str, default='kto', help="Type of trainer to run: 'kto' or 'dpo'")
    # Data 
    parser.add_argument('--data_path', type=str, default='Data/testing', help='Path to data')
    parser.add_argument('--data_file', type=str, default='', help='Training data filename')
    parser.add_argument('--def_path',  type=str, default='Data/training',
                        help='Path to file with definitions and labels')
    parser.add_argument('--def_file',  type=str, default='definition_config.json', help='Name of definition .json file')
    parser.add_argument('--end_char',  type=str, default='<END>', help='Special characters as signal stopping of prompts')
    parser.add_argument('--k_shot',  type=int, default=128, 
                        help='Number of samples to take from each class. If 0, no sampling is done')
    parser.add_argument('--n_neg',  type=int, default=0,
                        help='Number of samples to take when creating negative samples.')
    parser.add_argument('--k_neg',  type=int, default=0,
                        help='K-shot sampling when creating negative samples.')
    parser.add_argument('--temp_path', type=str, default='Data/temp', 
                        help='Path to save intermediate data files when constructing DPO/KTO')
    # Model
    parser.add_argument('--model_path', type=str,
                        default="./Model/checkpoints/cls/llama-3.1-8b-instruct",
                        help='Folder directory of HF models if local, otherwise blank indicates HF hub')
    parser.add_argument('--model_name', type=str,
                        default="Meta-Llama-3.1-8B-Instruct",
                        help='Name of the model')
    parser.add_argument('--cache_dir', type=str, default=None,
                        help='Path to cache directory of model')
    parser.add_argument('--quantize_bit', type=int, default=4,
                        help='Quantize 4 or 8 bit when loading model')
    parser.add_argument('--tokenizer_path', type=str,
                        default=None, help='Path to tokenizer')
    parser.add_argument('--save_total_limit', type=int,
                        default=1, help='Maximum number of checkpoints to save')
    parser.add_argument('--trainable', action='store_true',
                        help='Set parameters to trainable for fine-tuning')
    # Prompt
    parser.add_argument('--user_prompt_id', type=str, default='CLS_PROMPT_TEMPLATE',
                        help='The name of the prompt template to use here')
    # Config files
    parser.add_argument('--config_path', type=str, default='Config',
                        help='Path to config files for SFTTrainer') 
    parser.add_argument('--lora_config_file', type=str,
                        default='lora_config.json', help='Name of LORA config file')
    parser.add_argument('--lora_index', type=str, default=None,
                        help='Index of LORA config in config file')
    parser.add_argument('--sft_index', type=str, default='100',
                        help='Index of LORA config in config file')
    parser.add_argument('--dpo_index', type=str, default='100',
                        help='Index of DPO config in config file')
    parser.add_argument('--kto_index', type=str, default='100',
                        help='Index of KTO config in config file')
    # Training
    parser.add_argument('--batch_size', type=int, default=None,
                        help='Batch size that will override values for all trainers')
    parser.add_argument('--delete_temp_files', action='store_true',
                        help='Delete temp files after training')
    parser.add_argument('--skip_reformat_output', action='store_true',
                        help='Skip reformatting of the SFT completion')
    # Seed
    parser.add_argument('--seed', type=int, default=123, help='Seed to ensure reproducibility')

    return parser.parse_args()


if __name__ == '__main__': 
    args = argumentParser()
    seed = args.seed
    task = args.task
    assert task in ['kto', 'dpo'], f"Task must be either 'kto' or 'dpo'. Got {task}"
    logger.info(
        f"INITIATE RUN_SFT_NEGATIVE_ALIGNMENT SCRIPT WITH TASK: {task.upper()} AND SEED {seed}"
        )

    start_time = time()
    # STEP 1: RUN THE SFT TRAINER ON LIMITED IN-DOMAIN TRAINING SIZE 
    # Load data
    data_path = concat_path(args.data_path, args.data_file)
    data = pd.read_csv(data_path)
    domain = data.domain.unique()[0]
    base_data_filename = strip_extension(args.data_file)

    # K-shot sample the data for training
    if args.k_shot > 0: 
        data = k_shot_sample(
            df=data, 
            group_var='label',
            key_var='uid',
            k=args.k_shot,
            replace_to_meet_k=False, 
            random_state=seed
        )
        logger.info(f'Perform {args.k_shot}-shot sample on data. Sampled data has shape: {data.shape}')
    orig_shape = data.shape
    
    sft_temp_name = f'{base_data_filename}_{args.k_shot}shot'
    sft_temp_path = concat_path(args.temp_path, sft_temp_name)
    logger.info(f"Save temp K_SHOT data to:\n\t{sft_temp_path}")
    data.to_csv(f'{sft_temp_path}.csv', index=False)

    # Run SFT trainer on in-domain data                      
    end_char = modify_end_char_for_model(args.end_char, args.model_name)

    # Assume that all models here are additionally trained on LORA-modules.
    model_name = get_model_short_name(concat_path(args.model_path, args.model_name))
    sft_model_path = f'Model/checkpoints/cls/'

    # If base model not a PEFT/LORA model, then save in different directory
    if 'lora' not in args.model_name.lower():
        sft_model_path = f'{sft_model_path}/orig/'

    sft_model_name = f'{sft_temp_name}_sft-{args.sft_index}'
    model_full_save_path = concat_path(sft_model_path, model_name)

    lora_args = []
    if args.lora_index is not None: 
        lora_args = ['--lora_index', args.lora_index]

    if directory_exists(concat_path(model_full_save_path, sft_model_name)):
        logger.info(f"\nMODEL {sft_model_name} ALREADY EXISTS. SKIPPING SFT TRAINING !")
    else:
        sft_trainer_args = [
            sys.executable, '-m', 'Code.trainer.sft_trainer',
            '--data_path', args.temp_path,
            '--data_file', f'{sft_temp_name}.csv',
            '--model_path', args.model_path,
            '--model_name', args.model_name,
            *lora_args,
            '--lora_index', args.lora_index,
            '--sft_index', args.sft_index,
            '--saving_dir', sft_model_path,
            '--save_name', sft_model_name,
            '--end_char', end_char,
            '--trainable'
        ]
        # Change batch size if specified
        if args.batch_size and args.batch_size > 0:
            sft_trainer_args.extend(['--batch_size', str(args.batch_size)])

        logger.info("RUNNING SFT TRAINER...")
        run_subprocess_real_time(sft_trainer_args)
        logger.info("COMPLETE SFT TRAINER.")

    # STEP 2A: GENERATE NEGATIVE LABELS AND TRAIN USING KTO/DPO
    # Load definition dict
    def_path = concat_path(args.def_path, args.def_file)
    dfn_dict = load_json(def_path)

    # Append negative labels to data
    # Take appropriate sample to reduce the negative file size
    align_size_suffix = ''
    sft_neg_inference_filename = \
        f'{model_name}_sft-{args.sft_index}_{sft_temp_name}_neg_inferece'
    logger.info(f"Use all negative data...")

    if args.k_neg > 0:
        assert args.k_neg < args.k_shot, \
            "K-shot negative sampling must be less than K-shot of the SFT data"
        data = k_shot_sample(
            df=data, 
            group_var='label',
            key_var='uid',
            k=args.k_neg,
            replace_to_meet_k=False, 
            random_state=seed
        )
        align_size_suffix = f'_kneg-{args.k_neg}'
        sft_neg_inference_filename = \
        f'{model_name}_sft-{args.sft_index}_{sft_temp_name}_kneg-{args.k_neg}_neg_inferece'
        logger.info(f"K-shot sampling {args.k_neg} from the negative data")

    data_neg = mass_append_negative_label_to_df(data, dfn_dict, 'label',  'uid' )
    new_shape = data_neg.shape
    logger.info(f"Data shape with negative labels: {orig_shape} -> {new_shape}")

    # STEP 2B: GET COMPLETION USING IN-DOMAIN SFT MODEL
    if check_file_exist_no_ext(args.temp_path, f'{sft_neg_inference_filename}.csv'):
        logger.info(f"\nFILE {sft_neg_inference_filename} ALREADY EXISTS ! SKIPPING INFERENCE")
    else:
        temp_filename = f'{sft_temp_name}'
        temp_filename += align_size_suffix
        temp_filename = f'{temp_filename}_temp.csv'
        
        temp_filepath = concat_path(args.temp_path, temp_filename)
        data_neg.to_csv(temp_filepath, index=False)
        assert len(data_neg) == new_shape[0], "The size of negative data read in not matching the original size"
        logger.info(f"Save sampled data to {temp_filepath}")

        logger.info("RUNNING INFERENCE FOR NEGATIVE LABELS...")
        sft_inference_args = [
            sys.executable, '-m', 'Code.inference.model_inference',
            '--model_path', f'{sft_model_path}/{model_name}',
            '--model_name', sft_model_name,
            '--data_path', args.temp_path,
            '--data_file', temp_filename,
            '--n_sample', '0',
            '--output_marker_2',  "EXPLANATION:",
            '--save_path', args.temp_path,
            '--save_filename', f'{sft_neg_inference_filename}.csv',
            '--new_column_name', 'completion',
            '--end_char', end_char,
            '--cls_prompt_type', 'positive' # force using the given label only
        ]

        run_subprocess_real_time(sft_inference_args)
        logger.info(
            f"COMPLETE INFERENCE FOR {sft_temp_name}_temp.csv' WITH NEGATIVE VALUES USING MODEL {sft_model_name}"
        )

    # STEP 3: RUN KTO/DPO TRAINER
    align_df = pd.read_csv(f'{args.temp_path}/{sft_neg_inference_filename}.csv')
    align_df['completion'] = align_df['completion'].fillna('')

    # Reformat the completion output to standard style
    if not args.skip_reformat_output: 
        align_df['edited'] = align_df['completion'].apply(reformat_explanation)
        del align_df['completion']
        align_df.rename(columns={'edited': 'completion'}, inplace=True)
        logger.info("Reformatted completion output to standard format...")

    align_df = append_stopping_characters_to_df(align_df, ['completion'], end_char)

    def random_sample_alignment_data(d, n_neg, k_neg, align_suffix, seed) -> pd.DataFrame:
        """Get random samples from the negative data for aligment training"""
        if n_neg > 0 and k_neg == 0:
            assert n_neg < d.shape[0], \
                "N-NEG value must be less than the total data size"
            d = d.sample(n=n_neg, random_state=seed)
            logger.info(f"Randomly sample {len(d)} data points from negative data for Alignment training")
            align_suffix = f'_nneg-{n_neg}'

        # if conditions not satisfied, return orignal dataframe
        return d, align_suffix

    if task == 'kto': 
        align_df = format_df_for_kto(align_df, 'completion', 'positive_yn')
        align_df, align_size_suffix = \
            random_sample_alignment_data(align_df, args.n_neg, args.k_neg, align_size_suffix, seed)
        align_config_name = '--kto_index'
        align_config_index = args.kto_index
        undesireable_weight = ['--undesireable_weight',
                               str(get_negative_kto_undesirable_weight(domain))]
    else: # DPO
        align_df = format_df_for_dpo(align_df, 'uid', 'completion', 'positive_yn')
        align_df = filter_dpo_df(align_df, markers='LABEL:', end_char=end_char)
        align_df, align_size_suffix = \
            random_sample_alignment_data(align_df, args.n_neg, args.k_neg, align_size_suffix, seed)
        align_config_name = '--dpo_index'  
        align_config_index = args.dpo_index
        undesireable_weight = []

    align_filename = f'{sft_neg_inference_filename}_{task}.csv'
    align_df.to_csv(f'{args.temp_path}/{align_filename}', index=False)

    align_model_savename = \
            f'{sft_model_name}_{task}-{args.dpo_index if task == "dpo" else args.kto_index}'
    align_model_savename += align_size_suffix

    align_trainer_args = [
        sys.executable, '-m', f'Code.trainer.{task}_trainer',
        '--data_path', args.temp_path,
        '--data_file', align_filename,
        '--model_path', f'{sft_model_path}/{model_name}',
        '--model_name', sft_model_name,
        '--saving_dir', sft_model_path,
        '--save_name', align_model_savename,
        '--end_char', end_char,
        '--user_prompt_id', args.user_prompt_id,
        align_config_name, align_config_index,
        *undesireable_weight,
        '--shuffle_data',
        '--trainable'
    ]   

    logger.info(f"Initiating {task.upper()} training...")
    run_subprocess_real_time(align_trainer_args)
    logger.info(f"COMPLETE IN-DOMAIN SFT-{task.upper()} TRAINING SEQUENCE")

    if args.delete_temp_files:
        logger.info(f"Deleting temp files in {args.temp_path}")
        # delete_files_with_prefix(args.temp_path, base_data_filename, verbose=True)
        # delete_files_with_prefix(args.temp_path, model_name, verbose=True)
        delete_files_with_prefix(args.temp_path, f'{sft_neg_inference_filename}_dpo', verbose=True)
        delete_files_with_prefix(args.temp_path, f'{sft_neg_inference_filename}_kto', verbose=True)

    end_time = time()
    logger.info(f"COMPLETE RUN_SFT_NEGATIVE_ALIGNMENT SCRIPT IN {end_time-start_time:.2f} SECONDS")
    logger.info("##################################################################################")