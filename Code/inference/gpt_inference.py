"Script to perform use commmercial models for inference via API/vLLM primarily for the CLASSIFICATION task"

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
    orig_variables = data.columns.tolist()

    domain = data['domain'].iloc[0] if 'domain' in data.columns else args.data_file.split('_')[0]
    label_space = data['label'].unique().tolist()
    label_space = [label.lower().strip() for label in label_space]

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

    # raise Exception("Temporarily disabled for safety")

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
        # print(responses)

        # Extract explanation if the prompt asks for
        if prompt_suffix == 'wexp':
            exps = [extract_explanation(response)for response in responses]
            exps = [exp if exp else "No explanation found" for exp in exps]
            explanations.extend(exps)

        # Format the responses to extract LABEL only
        responses = [
            extract_substring_from_markers(
                    response, 
                    markers="LABEL:"
                ) for response in responses
            ]
        responses = [response.lower().strip() if response else "No LABEL found" for response in responses]
        responses = [standardize_pred_label(response, label_space) for response in responses]

        # Collect outputs
        outputs.extend(responses)

    # Save results
    data['pred_label'] = outputs
    logger.info(f"Predicted label value counts: {data.pred_label.value_counts()}")
    # Fill the na with some random label from the label space
    n_na = data['pred_label'].isna().sum()
    if n_na > 0:
        logger.warning(f"Found {n_na} samples with no valid predicted label. Fill them with random labels from the label space.")
        random.seed(seed)
        random_labels = random.choices(label_space, k=n_na)
        data.loc[data['pred_label'].isna(), 'pred_label'] = random_labels

    if explanations:
        data['explanation'] = explanations

    # Savename : [data_name]_[model_name]_[k-shot]_results.csv
    save_path = concat_path(
                f'{args.save_path}/api',
                f"{args.data_file.replace('.csv', '')}_{args.model_name.replace('/', '-')}_{sample_size}_{prompt_suffix}_results.csv"
            )
    if prompt_suffix == 'wexp':
        data = data[orig_variables + ['pred_label', 'explanation']]
    else:
        data = data[orig_variables + ['pred_label']]

    data.to_csv(save_path, index=False)
    logger.info(f"Results saved to {save_path}")

    # Process classfication report
    data['label'] = data['label'].astype(str).str.lower().str.strip()

    cls_report = classification_report(
        y_true=data['label'],
        y_pred=data['pred_label'],
        output_dict=True,
        zero_division=0
    )
    logger.info(f"Classification report: {cls_report}")

    # Save classification report as json
    report_path = concat_path(
        f'{args.save_path}/{domain}/',
        f"{args.model_name.replace('/', '-')}_{sample_size}_{prompt_suffix}_report.json"
        )

    save_dict_as_json(cls_report, report_path, verbose=True)
