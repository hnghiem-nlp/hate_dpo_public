"Script to perform model inference"

import random, argparse
import numpy as np
import pandas as pd 

from time import time
 
import torch

import Code.utils.prompt_templates as prompt_templates
from Code.utils.data_util import  k_shot_sample
from Code.utils.prompt_util import  * 
from Code.utils.model_util import *
from Code.utils.generation_util import *
from Code.utils.helpers import * 

logger = setup_logger(__name__)


def argumentParser():
    parser = argparse.ArgumentParser()
    # Data
    parser.add_argument('--data_path', type=str, default='Data/training', help='Path to data')
    parser.add_argument('--data_file', type=str, default='hatecot_val.csv', help='Training data filename')
    parser.add_argument('--def_path',  type=str, default='Data/training', 
                        help='Path to file with definitions and labels')
    parser.add_argument('--def_file',  type=str, default='definition_config.json', 
                        help='Name of definition .json file')
    parser.add_argument('--new_column_name', type=str, default='prompt', help='Name of new column in dataset')
    parser.add_argument('--end_char',  type=str, default='<END>', 
                        help='Special characters as signal stopping of prompts')
    parser.add_argument('--n_sample',  type=int, default=0, 
                        help='Number of random samples from train dataset to check ')
    parser.add_argument('--k_shot',  type=int, default=0,
                        help='Number of samples to take from each class. If 0, no sampling is done')
    # Prompt
    parser.add_argument('--user_prompt_id', type=str, default='CLS_PROMPT_TEMPLATE',
                        help='The name of the prompt template to use here')
    parser.add_argument('--cls_prompt_type', type=str, default='default', 
                        help="How to format the CLS prompt: positive, negative, default")
    parser.add_argument('--insert_end_char_to_sample', action='store_true', 
                        help='Insert end_char to the end of the prompt sample format block')
    parser.add_argument('--system_prompt_id', type=str, default='',
                        help='The name of the system prompt template to use here')
    parser.add_argument('--remove_chat_template', action="store_true", 
                        help='Remove model template to the prompt')
    # Model
    parser.add_argument('--model_path', type=str, 
                        default="./Model/checkpoints/cls/llama-3.1-8b-instruct",
                        help='Folder directory of HF models if local, otherwise blank indicates HF hub')
    parser.add_argument('--model_name', type=str, 
                        default="hatecot-train_n-sample-5000_lora-0_sft-100",
                        help='Name of the model')
    parser.add_argument('--cache_dir', type=str, default=None, help='Path to cache directory of model')
    parser.add_argument('--quantize_bit', type=int, default=4,
                        help='Quantize 4 or 8 bit when loading model')
    parser.add_argument('--tokenizer_path', type=str, default=None, help='Path to tokenizer')
    # Generation Config
    parser.add_argument('--config_path', type=str, default='Config', 
                        help='Path to config files for Trainer configurations')
    parser.add_argument('--config_file', type=str, default='generation_config.json', 
                        help='Name of generationn config file')
    parser.add_argument('--config_index', type=str, default='1', 
                        help='Index of the generation config to use in the config file')
    parser.add_argument('--stop_strings', type=list, 
                        default=['<END>', '<END>\n', '#END#', '#END#\n', '\n\n\n'], nargs='+',
                        help='List of strings to stop generation')
    # Inference
    parser.add_argument('--batch_size', type=int, default=16, help='Batch size for inference')
    parser.add_argument('--max_length', type=int, default=1024, help='Max length to batch the tokenizer')
    parser.add_argument('--output_marker', type=str, default=['### Response:'], nargs='+',
                        help='Marker to extract response from generated output')
    parser.add_argument('--output_marker_2', type=str, default='', 
                        help='Secondary marker to further filter response from generated outputs')
    parser.add_argument('--show_mem', action='store_true', help='Show GPU memory usage')
    parser.add_argument('--label_temp_name', type=str, default=None, 
                        help='Rename label column to this name while inferencing')
    # Saving 
    parser.add_argument('--save_path', type=str,
                        default='./Output', help='Path to save outputs')
    parser.add_argument('--save_filename', type=str, default=None, help='Name of the file to save the outputs')
    # Seed 
    parser.add_argument('--seed', type=int, default=42, help='Random seed')

    return parser.parse_args()
 

if __name__ == '__main__': 
    logger.info("STARTING MODEL INFERENCE SCRIPT...")
    cuda_available = torch.cuda.is_available()
    logger.info(f" Is CUDA available: {cuda_available}")
    if cuda_available:
        torch.cuda.empty_cache()
        device = torch.device("cuda")
    else: 
        device = torch.device("cpu")

    args = argumentParser()
    seed = args.seed

    # Load prompt templates
    prompt_to_use = getattr(prompt_templates, args.user_prompt_id, None)
    if not prompt_to_use:
        raise ValueError(f"Prompt template {args.prompt_to_use} not found in prompt_templates.py")
    logger.info(f"Using prompt template: {args.user_prompt_id}")
    
    # Modify sample block format in the template if specified
    end_char = modify_end_char_for_model(args.end_char, args.model_name)
    if args.insert_end_char_to_sample:
        sample_block = 'EXPLANATION: [text]\nLABEL: [text]'
        prompt_to_use = prompt_to_use.replace(sample_block, f'{sample_block} {end_char}')

    system_prompt = getattr(prompt_templates, args.system_prompt_id, '')
    prompt_function = get_prompt_format_function(args.user_prompt_id, cls_type=args.cls_prompt_type)

    # Load data
    data_filepath = concat_path(args.data_path, args.data_file)
    data = pd.read_csv(data_filepath) 
    # del data['explanation']  # !!!!!!!!!!!!!!!!!!!!! DELET THIS LINE !
    orig_variables = data.columns.tolist()
    # verify_sft_data_format(data) # might need to delete this 

    if  args.k_shot > 0:
        data = k_shot_sample(
            df=data,
            group_var='label',
            key_var='uid',
            k=args.k_shot,
            replace_to_meet_k=False,
            random_state=seed
        )
        logger.info(
            f'Perform {args.k_shot}-shot sample on data. Sampled data has shape: {data.shape}')
    elif args.n_sample > 0: 
        data = data.sample(args.n_sample, random_state=seed)
        logger.info(f"Randomly sample {args.n_sample} from the data. Sampled data has shape: {data.shape}")
    else: 
        logger.info(f'The training data has {len(data):,} samples.')

    # Change label to another name if requested 
    if args.label_temp_name and 'label' in data.columns:
        data.rename(columns={'label': args.label_temp_name}, inplace=True)
        logger.info(f"Label column has been renamed to {args.label_temp_name}")

    # Load definitions
    if file_exist_in_path(args.def_path, args.def_file): 
        def_filepath = concat_path(args.def_path, args.def_file) 
        dfn_dict = load_json(def_filepath)
    else:
        logger.warning(f"Definition file not found in {args.def_path}")
        dn_dict = {} 
    
    # Format prompt template
    data = construct_prompt_from_dataset(
        df=data,
        prompt_template=prompt_to_use,
        prompt_function=prompt_function,
        dfn_dict=dfn_dict,
        new_col_name='full_prompt',
    )

    # Apply model template format to the obtain final prompt
    full_model_path = concat_path(args.model_path, args.model_name)
    # Load tokenizer
    tokenizer = load_tokenizer(args.tokenizer_path, full_model_path, padding_side='left')
    if not tokenizer.pad_token: 
        tokenizer.pad_token = tokenizer.eos_token

    # Optional: apply the chat template (default)
    data = apply_chat_template_to_dataframe(
        tokenizer=None if args.remove_chat_template else tokenizer,
        df=data,
        prompt_var='full_prompt',
        system_prompt=system_prompt,
        add_generation_prompt=True
    )
    prompts = data['full_prompt'].tolist()
    
    # Print out a random sample to spot check
    random_index = random.randint(0, len(prompts)-1)
    logger.info(
        f"A sample formated prompt:\n{prompts[random_index]}\n"
    )
   
    # Load model
    model = load_llm(
        full_model_path,
        cache_dir=args.cache_dir,
        quantize_bit=args.quantize_bit
    )
    model = model.to(device)

    # Load generation configurations
    gen_config_filepath = concat_path(args.config_path, args.config_file)
    generation_config = load_json(gen_config_filepath)[args.config_index]
    
    # Add stop_strings if specified
    if 'stop_strings' in generation_config:
        generation_config['stop_strings'] += args.stop_strings
    else: 
        generation_config['stop_strings'] = args.stop_strings

    logger.info(f"Using the following generation configuration:\n{generation_config}")
 
    # Inference in batch
    torch.manual_seed(seed)
    batch_generate_args = {
        'model': model, 
        'tokenizer': tokenizer, 
        'generation_config': generation_config, 
        'verbose': False,
        'tokenizer_args': {
            'padding': True,
            'max_length': args.max_length, 
            'truncation': True
        }
    }
    start = time()
    outputs = apply_in_batch(
        prompts, 
        args.batch_size, 
        batch_generate, 
        batch_generate_args, 
        'texts', 
        show_gpu_memory=args.show_mem
    )
    end = time()

    # Extract response from output
    outputs = [extract_substring_from_markers(output, args.output_marker) for output in outputs]
    # Further filter response if specified
    if args.output_marker_2: 
        outputs = [
            extract_substring_from_markers(
                remove_stopping_characters(output, args.stop_strings), 
                args.output_marker_2, 
                inclusive=True
                ) for output in outputs
            ]
        
    logger.info(f"Sample output:\n{outputs[random_index]}")
    logger.info(f"\nTotal time for inference: {end-start:.2f} seconds")

    # Save outputs to directory
    data[args.new_column_name] = outputs
    prompt_type = args.user_prompt_id.replace("_PROMPT_TEMPLATE", "")

    if not args.save_filename:
        save_filename = get_checkpoint_name(
            model_name='',
            data_name=strip_extension(args.data_file),
            n=args.n_sample if args.n_sample > 0 else '',
            prompt=prompt_type if prompt_type.lower() not in ('cls') else '', 
            cls=args.cls_prompt_type if prompt_type.lower() in ('cls') else '',
            gen_config=args.config_index, 
        )
    else: 
        save_filename = args.save_filename

    # Creating saving directory
    check_and_create_directory(args.save_path)
    save_filename = f'{args.save_path}/{save_filename}'

    # Change the label column back to original
    if args.label_temp_name and args.label_temp_name in data.columns:
        data.rename(columns={args.label_temp_name: 'label'}, inplace=True)
        logger.info(f"NOTE: Label column has been renamed back to 'label'")

    data = data[orig_variables + [args.new_column_name]]
    data.to_csv(f'{strip_extension(save_filename)}.csv', index=False)
    logger.info(f"SAVING DIRECTORY:\n{args.save_path}\nFILENAME:\n{save_filename}")

    logger.info("INFERENCE COMPLETE!")
    