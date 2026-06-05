"Script to perform use commmercial models for inference via API/vLLM"

import random
import argparse
import numpy as np
import pandas as pd

from time import time

from sklearn.metrics import classification_report

import torch

import Code.utils.prompt_templates as prompt_templates
from Code.utils.data_util import k_shot_sample
from Code.utils.prompt_util import *
from Code.utils.model_util import *
from Code.utils.generation_util import *
from Code.utils.helpers import *
from Code.utils.judge_model import JudgeModel  

logger = setup_logger(__name__)

def standardize_pred_label(text: str, label_space: list):
    text = text.lower().strip()
    for label in label_space:
        if label in text:
            return label
    return None

def argumentParser():
    parser = argparse.ArgumentParser(description="Inference with commercial models")
    # model 
    parser.add_argument('--model_name', type=str, default='gpt-3.5-turbo',
                        help='Model name or path')
    # prompt
    parser.add_argument('--prompt_template_id', type=str, default='CLS_PROMPT_NO_EXP', 
                        help='Prompt template ID defined in prompt_templates.py')
    # data 
    parser.add_argument('--data_path', type=str, default='Data/testing', help='Path to data')
    parser.add_argument('--data_file', type=str, default='hatexplain_test.csv', help='Testing data filename')
    # config
    parser.add_argument('--def_path',  type=str, default='Data/training', 
                        help='Path to file with definitions and labels')
    parser.add_argument('--def_file',  type=str, default='definition_config.json', 
                        help='Name of definition .json file')

    # sample 
    parser.add_argument('--k_shot', type=int, default=0,
                        help='Number of examples for k-shot learning. 0 for zero-shot.')
    parser.add_argument('--n_sample', type=int, default=0,
                        help='Number of samples to draw from the data. 0 to use all data.')
    parser.add_argument('--batch_size', type=int, default=8, help='Batch size for inference')
    # save 
    parser.add_argument('--save_path', type=str, default='Result', 
                        help='Path to save results')

    # seed 
    parser.add_argument('--seed', type=int, default=42, help='Random seed for reproducibility')

    return parser.parse_args()


if __name__ == "__main__":
    args = argumentParser()
    seed = args.seed

    # Load data dictionary
    def_filepath = concat_path(args.def_path, args.def_file) 
    dfn_dict = load_json(def_filepath)

    # Load data
    data_filepath = concat_path(args.data_path, args.data_file)
    data = pd.read_csv(data_filepath)
    orig_variables =['uid', 'domain', 'label', 'output']

    domain = data['domain'].iloc[0] if 'domain' in data.columns else args.data_file.split('_')[0]
    # LABEL SPACE is under NLI Space
    label_space = ["entail", "contradict", "neutral", "undefined"]

    if args.k_shot > 0:
        data = k_shot_sample(
            df=data,
            group_var='label',
            key_var='uid',
            k=args.k_shot,
            replace_to_meet_k=False,
            random_state=seed
        )
        sample_size = args.k_shot
        logger.info(
            f'Perform {args.k_shot}-shot sample on data. Sampled data has shape: {data.shape}')
    elif args.n_sample > 0: 
        data = data.sample(args.n_sample, random_state=seed)
        sample_size = args.n_sample
        logger.info(f"Randomly sample {args.n_sample} from the data. Sampled data has shape: {data.shape}")
    else: 
        sample_size = 0
        logger.info(f'The training data has {len(data):,} samples.')

    # Load the prompt template
    prompt_template = getattr(prompt_templates, args.prompt_template_id, None)
    prompt_function = get_prompt_format_function(
        prompt_template=args.prompt_template_id, 
        cls_type='default'
    )
    prompt_suffix = format_prompt_suffix(args.prompt_template_id)
    logger.info(f'Using prompt template {args.prompt_template_id} with suffix {prompt_suffix}')

    # Standardize text depending on the prompt_suffix 
    ## IF NLI PROMPT
    if args.prompt_template_id == 'LABEL_NLI_TEMPLATE':
        explanations, pred_labels = format_data_for_nli(
            df=data,
            exp_var='output'
        )
        data['explanation'] = explanations
        data['pred_label'] = pred_labels
        data_suffix = 'xstyle' if 'refine' in args.data_file else 'dpo'

        print(data[['explanation', 'pred_label']].head(5))

        model_suffix = 't5' if 'cot' in args.data_file[:20] else 'llama'
    ## IF DEF NLI SUPPORT
    elif args.prompt_template_id == 'DEF_NLI_TEMPLATE': 
        dfn_dict = dfn_dict.get(domain, None)  
        if dfn_dict is None:
            raise ValueError(f"No definition found for domain '{domain}' in the definition file.")

        # Keep only rows with ENTAIL from task 1 already 
        orig_shape = data.shape
        data = data[(data.nli_label == 'entail') & (~data.pred_label.isna())]
        data = data[data.pred_label.isin(dfn_dict.keys())]
        logger.info(
            f"Filtered data from {orig_shape} to {data.shape} by keeping only rows with nli_label == 'entail'."
        )

        assert set(['explanation', 'pred_label']).issubset(set(data.columns)), \
            "Data must contain 'explanation' and 'pred_label' columns for DEF_NLI_TEMPLATE." 
    
        data_suffix = 'xstyle' if 'xstyle' in args.data_file else 'dpo'
        # Remove existing nli_label if present
        if 'nli_label' in data.columns:
            data = data.drop(columns=['nli_label'])  
            logger.info("Dropped existing 'nli_label' column from data.")

        model_suffix = 't5' if 't5' in args.data_file[:20] else 'llama'

    # Format prompt template
    data = construct_prompt_from_dataset(
        df=data,
        prompt_template=prompt_template,
        prompt_function=prompt_function,
        dfn_dict=dfn_dict,
        new_col_name='full_prompt',
    )

    # Show an example prompt
    logger.info(data.full_prompt.iloc[0]) 
    model_path = args.model_name

    api_key = os.getenv("OPENAI_API_KEY", "not-needed")
    base_url = None if is_openai_model(model_path) else "http://0.0.0.0:8000/v1"

    if not api_key and not (api_key == 'not-needed'):
        raise ValueError("API key is required for OPENAI JudgeModel . Set OPENAI_API_KEY environment variable.")

    # Set up judge model
    generation_kwargs = {
        "temperature": 0.0
    }
    if args.model_name in ['gpt-5-chat-latest']:
        generation_kwargs["max_completion_tokens"] = 512 if prompt_suffix == 'wexp' else 10
    else: 
        generation_kwargs["max_tokens"] = 512 if prompt_suffix == 'wexp' else 10

    judge_model = JudgeModel(
        model_name=model_path,
        api_key=api_key,
        base_url=base_url,
        lora_name=None,
        async_mode=True,
        generation_kwargs=generation_kwargs
    )

    # Load the VLLM model for inference in batch
    prompts = data.full_prompt.tolist()
    batch_size = args.batch_size
    n_batch = int(np.ceil(len(prompts) / batch_size))
    logger.info(f"Total {len(prompts)} samples, running in {n_batch} batches of size {batch_size}")


    outputs = []
    explanations = []
    for i in range(n_batch):
        logger.info(f"Processing batch {i+1}/{n_batch} ...")
        batch_prompts = prompts[i*batch_size:(i+1)*batch_size]
        messages = [[{"role": "user", "content": prompt}] for prompt in batch_prompts]

        responses = judge_model.batch_complete(messages) 
        responses = [response.lower().strip() for response in responses]
        responses = [standardize_pred_label(response, label_space) for response in responses]

        # Collect outputs
        outputs.extend(responses)

    # Save results
    data['nli_label'] = outputs

    print(data[[ 'label', 'pred_label', 'nli_label']].head(20))

    # Savename : [data_name]_[model_name]_[k-shot]_results.csv
    save_path = concat_path(
                f'{args.save_path}/{prompt_suffix}',
                f"{model_suffix}_{domain}_{args.model_name.replace('/', '-')}_{sample_size}_{data_suffix}_results.csv"
            )
    if prompt_suffix == 'label_nli':
        data = data[orig_variables + ['pred_label', 'explanation', 'nli_label']]
    else:
        data = data[orig_variables + ['pred_label', 'nli_label']]

    data.to_csv(save_path, index=False)
    logger.info(f"Results saved to {save_path}")

  