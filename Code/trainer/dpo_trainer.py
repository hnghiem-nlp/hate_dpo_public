"""Script to run DPO_trainer to train a model."""

import random, argparse, time
import pandas as pd 
from time import time

import torch
from trl import DPOConfig, DPOTrainer

import wandb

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
    parser.add_argument('--data_file', type=str, default='hatecot_trainer.csv', help='Training data filename')
    parser.add_argument('--def_path',  type=str, default='Data/training', 
                        help='Path to file with definitions and labels')
    parser.add_argument('--def_file',  type=str, default='definition_config.json', help='Name of definition .json file')
    parser.add_argument('--new_column_name', type=str, default='prompt', help='Name of new column in dataset')
    parser.add_argument('--end_char',  type=str, default='', help='Special characters as signal stopping of prompts')
    parser.add_argument('--n_sample',  type=int, default=None, 
                        help='Number of random samples from train dataset to check ')
    parser.add_argument('--max_field_length', type=int, default=512, 
                        help='Maximum length of the field to truncate to')
    # Prompt
    parser.add_argument('--user_prompt_id', type=str, default='JUDGE_PROMPT_TEMPLATE',
                        help='The name of the prompt template to use here')
    parser.add_argument('--system_prompt_id', type=str, default='',
                        help='The name of the system prompt template to use here')
    parser.add_argument('--remove_chat_template', action="store_true", 
                        help='Disable the model template to the prompt')
    parser.add_argument('--max_prompt_length', type=int, default=1280, 
                        help='Maximum length of the prompt')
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
    parser.add_argument('--config_path', type=str, default='./Config',
                        help='Path to config files for Trainer configurations')
    parser.add_argument('--output_dir', type=str, default='Model/cache', 
                        help='Path to save model checkpoints')
    parser.add_argument('--dpo_config_file', type=str, default='dpo_config.json', 
                        help='Name of the DTO config file')
    parser.add_argument('--dpo_index', type=str, default='100', help='Index of LORA config in config file')
    parser.add_argument('--lora_config_file', type=str, default='lora_config.json', 
                        help='Name of LORA config file')
    parser.add_argument('--lora_index', type=str, default=None, help='Index of LORA config in config file')

    # Training
    parser.add_argument('--batch_size', type=int, default=None,
                        help='Batch size, will overwrite value in config file if specified')
    parser.add_argument('--shuffle_data', action='store_true', help='Shuffle the data before training')
    # Saving directory 
    parser.add_argument('--saving_dir', type=str, default='Model/checkpoints/judge', 
                        help='Path to save model checkpoints')
    parser.add_argument('--save_name', type=str, default=None, 
                        help='Name to save the checkpoint. If None, will be generated automatically')
    parser.add_argument('--wandb', type=str, default='disabled',
                        help='Enable logging and tracking to wandb. Must be [disabled|offline|online]')

    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    return parser


if __name__ == '__main__':
    logger.info(
        f"###############################INITIALIZING DPO_TRAINER SCRIPT ###############################")
    logger.info(f" Is CUDA available: {torch.cuda.is_available()}")

    args = argumentParser().parse_args()
    seed = args.seed
    task = 'dpo'

    wandb.init(mode=args.wandb)

    # Load prompt templates
    prompt_to_use = getattr(prompt_templates, args.user_prompt_id, None)
    if not prompt_to_use:
        raise ValueError(
            f"Prompt template {args.prompt_to_use} not found in prompt_templates.py")
    system_prompt = getattr(prompt_templates, args.system_prompt_id, '')
    prompt_function = get_prompt_format_function(args.user_prompt_id)

    # Load data
    data_filepath = concat_path(args.data_path, args.data_file)
    data = pd.read_csv(data_filepath) 

    # Standardize some variables if need be 
    data = data.fillna('')
    data = truncate_df_columns(
            df=data, 
            vars=['post', 'exp_a', 'exp_b', 'accepted', 'rejected', 'chosen'],
            length=args.max_field_length
    )

    if args.n_sample: 
        data = data.sample(args.n_sample, random_state=seed)
    if args.shuffle_data: 
        logger.info("Shuffling the dataset before training.")
        data = data.sample(frac=1, random_state=seed)
    logger.info(f'The training data has {len(data):,} samples.')

    # Append end_char if specified
    if args.end_char: 
        end_char = modify_end_char_for_model(args.end_char, f"{args.model_path}/{args.model_name}")
        for col in ['accepted', 'rejected', 'chosen']:
            if col in data.columns:
                data[col] = data[col].apply(lambda x: x + ' ' + end_char)

    # Load definitions
    dfn_dict = load_definition_dict(args.def_path, args.def_file)

    # Format prompt template
    # logger.info(f"Data has columns: {data.columns}")
    data = construct_prompt_from_dataset(
        df=data,
        prompt_template=prompt_to_use,
        prompt_function=prompt_function,
        dfn_dict=dfn_dict,
        new_col_name=args.new_column_name,
    )

    # Load tokenizer
    full_model_path = concat_path(args.model_path, args.model_name)
    tokenizer = load_tokenizer(args.tokenizer_path, full_model_path)
    if not tokenizer.pad_token: 
        tokenizer.pad_token = tokenizer.eos_token

    # Optional: apply the chat template (default)
    data = apply_chat_template_to_dataframe(
        tokenizer=None if args.remove_chat_template else tokenizer,
        df=data,
        prompt_var=args.new_column_name,
        system_prompt=system_prompt,
        add_generation_prompt=False 
    )

    # Construct dataset
    required_columns = get_required_columns(task)
    dataset = Dataset.from_pandas(data[required_columns])
    verify_data_format(dataset, task=task)
    # dataset = dataset.select_columns(required_columns)

    # Print out a random sample to spot check
    random_index = random.randint(0, len(dataset)-1)
    logger.info(
        f"A sample formated prompt:\n{dataset[args.new_column_name][random_index]}\n"
    )
    logger.info(
        (
            f"A CHOSEN response:\n{dataset['chosen'][random_index]}\n"
            f"A REJECTED response:\n{dataset['rejected'][random_index]}\n"
        )
    )

    # Load model
    model = load_llm(
        full_model_path,
        cache_dir=args.cache_dir,
        quantize_bit=args.quantize_bit,
        is_trainable=args.trainable
    )

    # Load LORA config if specified, otherwise set to None
    if args.lora_index:
        lora_config = load_lora_config(
            args.config_path, 
            args.lora_config_file, 
            args.lora_index, 
            args.model_name
        )

        if file_exist_in_path(args.model_path, 'adapter_config.json'):
            logger.warning(f"Model already has LORA config. New config will OVERRIDE this !.")
    else:
        lora_config = None
    logger.info(f"LOADED LORA CONFIG:\n{lora_config}") 

    # Load training configurations
    logger.info(args.dpo_config_file)
    dpo_config_filepath = concat_path(args.config_path, args.dpo_config_file)
    dpo_config_dict = load_json(dpo_config_filepath)[args.dpo_index]
    if args.batch_size:
        logger.info(f"Overwriting batch size in config file with {args.batch_size}.")
        dpo_config_dict['per_device_train_batch_size'] = args.batch_size
    logger.info(f"LOADED DPO CONFIG:\n{dpo_config_dict}")

    dpo_config = DPOConfig(
        output_dir=args.output_dir,
        save_total_limit=args.save_total_limit,
        remove_unused_columns=False,
        # logging_strategy='epoch',
        logging_strategy='steps',
        logging_steps=50,
        max_prompt_length=args.max_prompt_length,
        report_to="wandb" if args.wandb == 'online' else 'none',
        **dpo_config_dict
    )

    # Construct trainer
    torch.cuda.empty_cache()
    torch.manual_seed(seed)

    trainer = DPOTrainer(
        model=model, 
        tokenizer=tokenizer, 
        train_dataset=dataset,
        eval_dataset=None, 
        peft_config=lora_config,
        args=dpo_config, 
    )

    # Train
    start = time()
    trainer.train()
    end = time()

    # Save model checkpoints 
    model_name = get_model_short_name(model.name_or_path)
    if args.save_name:
        checkpoint_name = args.save_name
    else: 
        data_name = shorten_filename(
            strip_extension(args.data_file), XTO_SHORTEN_MAP)
        assert strip_extension(args.data_file) == expand_filename(data_name, XTO_EXPAND_MAP), \
            "Shorten and expand filename not consistent with original name."
        
        checkpoint_name = get_checkpoint_name(
            model_name='',
            data_name=data_name, 
            n_sample=args.n_sample,
            lora=args.lora_index,
            dpo=args.dpo_index,
        )

    checkpoint_path = f"{concat_path(args.saving_dir, model_name)}/{checkpoint_name}"
    trainer.save_model(checkpoint_path)
    trainer.model.config.to_json_file(checkpoint_path + '/config.json')
    logger.info(f"SAVING MODEL CHECK POINT AT:\n{checkpoint_path}")

    duration = end - start
    logger.info(f'FINISHED TRAINING IN {duration:.2f} SECONDS.')