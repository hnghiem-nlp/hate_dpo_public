"""Script to run SFT_trainer to train a model."""
import os 
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import random, argparse, time
import pandas as pd 
from time import time

import wandb

import torch
from trl import SFTTrainer, SFTConfig

import Code.utils.prompt_templates as prompt_templates
from Code.utils.data_util import  * 
from Code.utils.prompt_util import  * 
from Code.utils.model_util import *
from Code.utils.helpers import * 

logger = setup_logger(__name__)


def argumentParser():
    parser = argparse.ArgumentParser()
    # Data
    parser.add_argument('--data_path', type=str, default='Data/training', help='Path to data')
    parser.add_argument('--data_file', type=str, default='hatecot_train.csv', help='Training data filename')
    parser.add_argument('--def_path',  type=str, default='Data/training', 
                        help='Path to file with definitions and labels')
    parser.add_argument('--def_file',  type=str, default='definition_config.json', help='Name of definition .json file')
    parser.add_argument('--new_column_name', type=str, default='prompt', help='Name of new column in dataset')
    parser.add_argument('--end_char',  type=str, default='<END>', help='Special characters as signal stopping of prompts')
    parser.add_argument('--n_sample',  type=int, default=None, 
                        help='Number of random samples from train dataset to check ')
    # Prompt
    parser.add_argument('--user_prompt_id', type=str, default='CLS_PROMPT_TEMPLATE',
                        help='The name of the prompt template to use here')
    parser.add_argument('--system_prompt_id', type=str, default='',
                        help='The name of the system prompt template to use here')
    parser.add_argument('--remove_chat_template', action="store_true", 
                        help='Disable the model template to the prompt')
    # Models
    parser.add_argument('--model_path', type=str,
                        default="# UPDATE: set your model path here -> meta-llama",
                        help='Folder directory of HF models if local, otherwise blank indicates HF hub')
    parser.add_argument('--model_name', type=str,
                        default="Meta-Llama-3.1-8B-Instruct",
                        help='Name of the model')
    parser.add_argument('--cache_dir', type=str, default=None, help='Path to cache directory of model')
    parser.add_argument('--quantize_bit', type=int, default=4,
                        help='Quantize 4 or 8 bit when loading model')
    parser.add_argument('--tokenizer_path', type=str, default=None, help='Path to tokenizer')
    parser.add_argument('--save_total_limit', type=int, default=1, help='Maximum number of checkpoints to save')
    parser.add_argument('--trainable', action='store_true', help='Set parameters to trainable for fine-tuning')
    # Config files
    parser.add_argument('--config_path', type=str, default='Config', 
                        help='Path to config files for SFTTrainer')
    parser.add_argument('--output_dir', type=str, default='Model/cache', help='Path to save model checkpoints')
    parser.add_argument('--sft_config_file', type=str, default='sft_config.json', help='Name of SFT config file')
    parser.add_argument('--sft_index', type=str, default='100', help='Index of LORA config in config file')
    parser.add_argument('--lora_config_file', type=str, default='lora_config.json', help='Name of LORA config file')
    parser.add_argument('--lora_index', type=str, default=None, help='Index of LORA config in config file')
    # Training
    parser.add_argument('--batch_size', type=int, default=None, 
                        help='Batch size, will overwrite value in config file if specified')
    parser.add_argument('--wandb', type=str, default='disabled',
                        help='Enable logging and tracking to wandb. Must be [disabled|offline|online]')

    # Saving directory 
    parser.add_argument('--saving_dir', type=str, default='Model/checkpoints/cls', 
                        help='Path to save model checkpoints')
    parser.add_argument('--save_name', type=str, default='',
                        help='Name of the saved model. If not specified, will use default funcitons')
    # Seed
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    return parser


if __name__ == '__main__':
    logger.info("RUNNING SFT_TRAINER.PY SCRIPT")
    logger.info(f" Is CUDA available: {torch.cuda.is_available()}")

    args = argumentParser().parse_args()
    seed = args.seed
    task = 'sft'

    wandb.init(mode=args.wandb)

    # Load prompt templates
    prompt_to_use = getattr(prompt_templates, args.user_prompt_id, None)
    if not prompt_to_use:
        raise ValueError(
            f"Prompt template {args.prompt_to_use} not found in prompt_templates.py")

    system_prompt = getattr(prompt_templates, args.system_prompt_id, '')
    prompt_function = get_prompt_format_function(args.user_prompt_id)

    # Load tokenizer
    full_model_path = concat_path(args.model_path, args.model_name)
    model_name = get_model_short_name(full_model_path)
    logger.info(f"Model name: {model_name}")

    tokenizer = load_tokenizer(args.tokenizer_path, full_model_path)
    if not tokenizer.pad_token:
        tokenizer.pad_token = tokenizer.eos_token

    # Load data
    data_filepath = concat_path(args.data_path, args.data_file)
    data = pd.read_csv(data_filepath) 
    verify_data_format(data, task='sft')
    
    if args.n_sample: 
        data = data.sample(args.n_sample, random_state=seed)
    logger.info(f'The training data has {len(data):,} samples.')

    # Load definitions
    dfn_dict = load_definition_dict(args.def_path, args.def_file)

    end_char = modify_end_char_for_model(args.end_char, model_name)
    # Format the prompt to comply with the model's requirements
    dataset = construct_prompt_from_dataset(
        df=data,
        prompt_template=prompt_to_use,
        prompt_function=prompt_function,
        dfn_dict=dfn_dict,
        new_col_name='text',
        end_char=end_char, 
        return_hf_dataset=True
    )

    ## process dataset for T5 here
    random_index = random.randint(0, len(dataset)-1)
    if 't5' in model_name:
        logger.info("Reconfigure dataset for T5-class model...")
        remove_column_names = dataset.column_names
        dataset = dataset.map(lambda x: process_t5_text(x, tokenizer), remove_columns=remove_column_names)
        print_sample_data(dataset, random_index, 'sft')
    else:
        # Format final prompt template
        dataset = apply_chat_template_to_dataset(
            tokenizer=None if args.remove_chat_template else tokenizer,
            dataset=dataset,
            new_col_name=args.new_column_name
        )

        logger.info(
            f"A sample formated prompt:\n{dataset[args.new_column_name][random_index]}\n"
        )

    # Load model
    model = load_llm(
        full_model_path,
        cache_dir=args.cache_dir,
        quantize_bit=args.quantize_bit,
        is_trainable=args.trainable
    )
     # Load LORA config
    if args.lora_index: 
        lora_config = load_lora_config(
            args.config_path, 
            args.lora_config_file, 
            args.lora_index, 
            args.model_name
        )
    else: 
        lora_config = None
    logger.info(f"Loaded LORA config:\n{lora_config}")

    # Load training configurations
    sft_config_filepath = concat_path(args.config_path, args.sft_config_file)
    sft_config_dict = load_json(sft_config_filepath)[args.sft_index] 
    if args.batch_size:
        logger.info(f"Overwriting batch size in config file with {args.batch_size}.")
        sft_config_dict['per_device_train_batch_size'] = args.batch_size

    logger.info(f"Loaded SFT config:\n{sft_config_dict}")

    sft_config = SFTConfig(
        output_dir = args.output_dir,
        save_total_limit = args.save_total_limit,
        dataset_text_field=args.new_column_name, 
        logging_strategy="epoch",
        report_to="wandb" if args.wandb == 'online' else 'none',
        **sft_config_dict
        )

    # Construct SFTTrainer
    torch.cuda.empty_cache()
    torch.manual_seed(seed)

    trainer = SFTTrainer(
        model=model, 
        tokenizer=tokenizer, 
        train_dataset=dataset,
        eval_dataset=None, 
        peft_config=lora_config,
        args=sft_config, 
        data_collator=get_data_collator(model, tokenizer)
    )
    print_trainable_parameters(trainer.model)

    # Train
    start = time()
    trainer.train()
    end = time()

    # Save model checkpoints 
    if args.save_name: 
        checkpoint_name = args.save_name
    else:
        checkpoint_name = get_checkpoint_name(
            model_name=model_name,
            data_name=strip_extension(args.data_file), 
            n_sample=args.n_sample,
            lora=args.lora_index,
            sft=args.sft_index, 
        )
    
    checkpoint_path = f"{concat_path(args.saving_dir, model_name)}/{checkpoint_name}"
    trainer.save_model(checkpoint_path) 
    trainer.model.config.to_json_file(checkpoint_path + '/config.json')
    logger.info(f"SAVING MODEL CHECK POINT AT:\n{checkpoint_path}")

    duration = end - start
    logger.info(f'FINISHED SFT_TRAINER TRAINING IN {duration:.2f} SECONDS.')