"""Script to sequentially run SFT_model, then KTO/DPO using negative samples"""

import argparse, time, sys
import pandas as pd 
from time import time


import Code.utils.prompt_templates as prompt_templates
from Code.utils.data_util import  * 
from Code.utils.prompt_util import  * 
from Code.utils.model_util import *
from Code.utils.helpers import * 

logger = setup_logger(__name__)


def argumentParser():
    parser = argparse.ArgumentParser()

    # Data 
    parser.add_argument('--data_path', type=str, default='Data/testing', help='Path to data')
    parser.add_argument('--data_file', type=str, default='', help='Training data filename')

    parser.add_argument('--end_char',  type=str, default='<END>', help='Special characters as signal stopping of prompts')
    parser.add_argument('--k_shot',  type=int, default=0, 
                        help='Number of samples to take from each class. If 0, no sampling is done')
    # Model
    parser.add_argument('--model_path', type=str,
                        default="",
                        help='Folder directory of HF models if local, otherwise blank indicates HF hub')
    parser.add_argument('--model_name', type=str,
                        default="",
                        help='Name of the model')
    parser.add_argument('--quantize_bit', type=int, default=4,
                        help='Quantize 4 or 8 bit when loading model')
    # parser.add_argument('--tokenizer_path', type=str,
    #                     default=None, help='Path to tokenizer')
    # Prompt
    parser.add_argument('--user_prompt_id', type=str, default='CLS_PROMPT_TEMPLATE',
                        help='The name of the prompt template to use here')
    # Generation Config
    parser.add_argument('--config_path', type=str, default='Config',
                        help='Path to config files for Trainer configurations')
    parser.add_argument('--config_file', type=str, default='generation_config.json',
                        help='Name of generationn config file')
    parser.add_argument('--config_index', type=str, default='1',
                        help='Index of the generation config to use in the config file')
    # Inference
    parser.add_argument('--batch_size', type=int, default=None,
                        help='Batch size that will override values for all trainers')
    parser.add_argument('--new_column_name', type=str, default='output', 
                        help='Name of new column in dataset')
    parser.add_argument('--output_marker', type=str, default='### Response:',
                        help='Marker to extract response from generated output')
    parser.add_argument('--output_marker_2', type=str, default='EXPLANATION',
                        help='Secondary marker to further filter response from generated outputs')
    parser.add_argument('--choose_random_answer', action='store_true',
                        help='Choose random answer when processing prediction if True')
    parser.add_argument('--label_temp_name', type=str, default='',
                        help='Temporary name for the label column')
    parser.add_argument('--cls_prompt_type', type=str, default=None,
                        help='Prompt type to inference model [positive, negative, neutral]')
    parser.add_argument('--remove_chat_template', action='store_true',
                        help='Remove chat template from prompt format')
    # Saving
    parser.add_argument('--save_path', type=str,
                        default='./Output/cls', help='Path to save outputs')
    parser.add_argument('--save_filename', type=str, default=None,
                        help='Name of the file to save the outputs')
    parser.add_argument('--skip_inference', action='store_true',
                        help='Skip inference for result and only compile the result')
    parser.add_argument('--save_prediction_file', action='store_true',
                        help='Save the prediction answer to the output file')
    # Seed
    parser.add_argument('--seed', type=int, default=123,
                        help='Seed to ensure reproducibility')
    return parser.parse_args()


if __name__ == '__main__': 
    args = argumentParser()
    seed = args.seed

    logger.info(f"INITIATE RUN_CLS_EVALUATION SCRIPT\n\tMODEL: {args.model_name}\n\tDATA: {args.data_file}")

    start_time = time()
    # STEP 1: RUN THE SFT TRAINER ON LIMITED IN-DOMAIN TRAINING SIZE 
    # Assume that all models here are additionally trained on LORA-modules.
    data = pd.read_csv(f'{args.data_path}/{args.data_file}')
    domain = data['domain'].unique()[0]
    del data 
    model_name = get_model_short_name(args.model_path)


    # INFERENCING
    output_savename = args.model_name.replace(f'{domain}_train', '')
    output_savename = output_savename.replace(f'{domain}_val', '')
    output_savename = output_savename.replace(f'{domain}_test', '')
    output_savename = f'{model_name}{output_savename}_{args.data_file}'

    inference_args = [
        sys.executable, '-m', 'Code.inference.model_inference',
        '--model_path', args.model_path,
        '--model_name', args.model_name,
        '--data_path', args.data_path,
        '--data_file', args.data_file,
        '--quantize_bit', str(args.quantize_bit),
        '--config_index', args.config_index,
        '--k_shot', str(args.k_shot),
        '--batch_size', str(args.batch_size),
        '--output_marker', args.output_marker,
        '--output_marker_2', args.output_marker_2,
        '--new_column_name', args.new_column_name,
        '--save_path', f'{args.save_path}/{domain}',
        '--save_filename', output_savename,
        '--label_temp_name', args.label_temp_name,
        '--user_prompt_id', args.user_prompt_id,
    ] 

    if args.cls_prompt_type:
        inference_args.extend(['--cls_prompt_type', args.cls_prompt_type])
        logger.info(f"...Using propmpt type for model inference: {args.cls_prompt_type}")
    
    if args.remove_chat_template:
        inference_args.append('--remove_chat_template')
        logger.info("...Removing chat template from prompt")

    if args.skip_inference:
        logger.info("skip_inference flag enable. Skipping inference.")
    elif check_file_exists(f'{args.save_path}/{domain}/{output_savename}.csv'): 
        logger.info("Output file already exists. Skipping inference.")
    else: 
        logger.info("Running inferencing ")
        run_subprocess_real_time(inference_args)
    logger.info(f"FINISH INFERENCE PIPELINE.")

   # STEP 2: COLLECTING RESULTS
    compile_args = [
        sys.executable, '-m', 'Code.analysis.compile_cls_result',
        '--data_path', f'{args.save_path}/{domain}',
        '--data_file', output_savename, 
        '--verbose'
    ]
    if args.choose_random_answer:
        compile_args.append('--choose_random_answer')
    if args.save_prediction_file: 
        compile_args.append('--save_prediction_file')
    run_subprocess_real_time(compile_args)

    logger.info(f"FINISH VALIDATION PIPELINE")

