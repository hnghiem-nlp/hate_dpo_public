"""Test script for format_kshot_examples function"""

import os
import random
import argparse
import numpy as np
import pandas as pd

from sklearn.metrics import classification_report

from Code.utils.data_util import k_shot_sample
from Code.utils.prompt_util import format_kshot_examples, format_label_block, format_definition_block, format_prompt_suffix
from Code.utils.prompt_templates import EXAMPLE_FORMAT, CLS_PROMPT_FEW_SHOT
from Code.utils.helpers import concat_path, setup_logger, load_json, save_dict_as_json
from Code.utils.model_util import is_openai_model
from Code.utils.generation_util import extract_substring_from_markers
from Code.utils.judge_model import JudgeModel

logger = setup_logger(__name__)


def argumentParser():
    parser = argparse.ArgumentParser(description="Test k-shot example formatting")
    parser.add_argument('--data_dir', type=str, default='Data/testing',
                       help='Directory path containing the training data')
    parser.add_argument('--domain', type=str, required=True,
                       help='Domain of the data')
    parser.add_argument('--def_path', type=str, default='Data/training',
                       help='Path to file with definitions and labels')
    parser.add_argument('--def_file', type=str, default='definition_config.json',
                       help='Name of definition .json file')
    parser.add_argument('--order', type=str, default='random',
                       choices=['random', 'label', 'interleave'],
                       help='Order of the k-shot samples: random, label, interleave')
    # Sampling
    parser.add_argument('--k_shot', type=int, default=8,
                       help='Number of k-shot samples to extract (default: 8)')
    parser.add_argument('--n_sample', type=int, default=0,
                       help='Number of samples to draw from the data. 0 to use all data.')
    # Seed
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed for reproducibility (default: 42)')
    # batch size
    parser.add_argument('--batch_size', type=int, default=8, 
                        help='Batch size for formatting examples (default: 8)')
    # model
    parser.add_argument('--model_name', type=str, default='gpt-3.5-turbo',
                        help='Model name or path')
    # port
    parser.add_argument('--port', type=int, default=8500,
                        help='Port number for local API server (default: 8500)')
    # save 
    parser.add_argument('--save_path', type=str, default='Result/kshot', 
                        help='Path to save results')
    return parser.parse_args()


def standardize_pred_label(text: str, label_space: list):
    """Standardize predicted label to match label space"""
    text = text.lower().strip()
    for label in label_space:
        if label in text:
            return label
    return None


if __name__ == "__main__":
    args = argumentParser()
    seed = args.seed
    domain = args.domain
    
    # Read definition file
    def_filepath = concat_path(args.def_path, args.def_file)
    dfn_dict = load_json(def_filepath)
    
    if domain not in dfn_dict:
        raise ValueError(f"Domain '{domain}' not found in definition file")
    
    interleave_order = dfn_dict[domain].keys()
    
    # Load training data
    train_data_filepath = concat_path(args.data_dir, f"{domain}_train.csv")
    train_data = pd.read_csv(train_data_filepath)
    logger.info(f"Loaded training data from {train_data_filepath}. Shape: {train_data.shape}")
    
    # Load test data
    test_data_filepath = concat_path(args.data_dir, f"{domain}_test.csv")
    test_data = pd.read_csv(test_data_filepath)
    logger.info(f"Loaded test data from {test_data_filepath}. Shape: {test_data.shape}")
    
    # Sample test data if n_sample > 0
    orig_variables = test_data.columns.tolist()
    if args.n_sample > 0:
        test_data = test_data.sample(args.n_sample, random_state=seed)
        sample_size = args.n_sample
        logger.info(f"Randomly sampled {args.n_sample} from test data. Sampled data has shape: {test_data.shape}")
    else:
        sample_size = len(test_data)
        logger.info(f'Using all {len(test_data):,} test samples.')
    
    label_space = test_data['label'].unique().tolist()
    label_space = [label.lower().strip() for label in label_space]
    
    # Sample k-shot examples from training data
    if args.k_shot > 0:
        k_shot_data = k_shot_sample(
            df=train_data,
            group_var='label',
            key_var='uid',
            k=args.k_shot,
            replace_to_meet_k=False,
            random_state=seed
        )
        logger.info(f"Sampled {args.k_shot}-shot examples from training data. Shape: {k_shot_data.shape}")
    else:
        logger.warning("k_shot is 0, using all training data")
        k_shot_data = train_data
    
    # Convert dataframe to list of dicts with 'post' and 'label' keys
    examples = []
    for _, row in k_shot_data.iterrows():
        examples.append({
            'post': row['post'],
            'label': row['label']
        })
    
    logger.info(f"Converted {len(examples)} examples to dict format")
    logger.info(f"Label distribution: {k_shot_data['label'].value_counts().to_dict()}")
    
    # Format examples with the specified ordering strategy
    format_kwargs = {
        'examples': examples,
        'exp_template': EXAMPLE_FORMAT,
        'order': args.order,
        'seed': seed
    }
    
    # Add interleave_order only if order is 'interleave'
    if args.order == 'interleave':
        format_kwargs['interleave_order'] = list(interleave_order)
        logger.info(f"Interleave order: {list(interleave_order)}")
    
    formatted_examples = format_kshot_examples(**format_kwargs)
    
    # Format prompts for all test data rows
    def_dict = dfn_dict[domain]
    definitions = format_definition_block(def_dict)
    labels = format_label_block(def_dict)
    
    # Format prompts for each test row
    prompts = []
    for _, row in test_data.iterrows():
        test_post = row['post']
        full_prompt = CLS_PROMPT_FEW_SHOT.format(
            categories=labels,
            definitions=definitions,
            examples=formatted_examples,
            post=test_post
        )
        prompts.append(full_prompt)
    
    # Show an example prompt
    logger.info("Example prompt:")
    logger.info(prompts[0])
    
    # Set up model client
    model_path = args.model_name
    prompt_suffix = format_prompt_suffix('CLS_PROMPT_FEW_SHOT')
    
    api_key = os.getenv("OPENAI_API_KEY", "not-needed")
    base_url = None if is_openai_model(model_path) else f"http://0.0.0.0:{args.port}/v1"
    
    if not api_key and not (api_key == 'not-needed'):
        raise ValueError("API key is required for OPENAI JudgeModel. Set OPENAI_API_KEY environment variable.")
    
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
    
    # Process prompts in batches
    batch_size = args.batch_size
    n_batch = int(np.ceil(len(prompts) / batch_size))
    logger.info(f"Total {len(prompts)} samples, running in {n_batch} batches of size {batch_size}")
    
    outputs = []
    raw_responses_list = []  # Track raw responses before standardization
    for i in range(n_batch):
        logger.info(f"Processing batch {i+1}/{n_batch} ...")
        batch_prompts = prompts[i*batch_size:(i+1)*batch_size]
        messages = [[{"role": "user", "content": prompt}] for prompt in batch_prompts]
        
        responses = judge_model.batch_complete(messages)
        
        # Format the responses to extract LABEL only
        responses = [
            extract_substring_from_markers(
                response, 
                markers="LABEL:"
            ) for response in responses
        ]
        # Track raw responses before standardization
        raw_responses = [response.lower().strip() if response else "No LABEL found" for response in responses]
        raw_responses_list.extend(raw_responses)
        
        responses = [standardize_pred_label(response, label_space) for response in raw_responses]
        
        # Collect outputs
        outputs.extend(responses)
    
    # Save results
    test_data['pred_label'] = outputs
    total_samples = len(test_data)
    
    # Count ineligible predictions
    n_no_label_found = sum(1 for r in raw_responses_list if r == "No LABEL found")
    n_na = test_data['pred_label'].isna().sum()
    n_ineligible = n_na  # This is the final count after standardization
    
    # Print statistics about ineligible predictions
    print("\n" + "="*80)
    print("PREDICTION QUALITY STATISTICS")
    print("="*80)
    print(f"Total test samples: {total_samples}")
    print(f"Responses with 'No LABEL found': {n_no_label_found} ({n_no_label_found/total_samples*100:.2f}%)")
    print(f"Ineligible predicted labels (after standardization): {n_ineligible} ({n_ineligible/total_samples*100:.2f}%)")
    print("="*80)
    
    logger.info(f"Predicted label value counts: {test_data.pred_label.value_counts()}")
    
    # Fill the na with some random label from the label space
    if n_na > 0:
        logger.warning(f"Found {n_na} samples with no valid predicted label. Fill them with random labels from the label space.")
        random.seed(seed)
        random_labels = random.choices(label_space, k=n_na)
        test_data.loc[test_data['pred_label'].isna(), 'pred_label'] = random_labels
    
    # Save results with naming convention
    # Format: [domain]_k-[kshot]_n-[n_sample]_[order]_[model_name]_results.csv
    # Replace underscores within components with dashes, use underscores as separators
    domain_clean = domain.replace('_', '-')
    model_name_clean = args.model_name.replace('/', '-').replace('_', '-')
    order_clean = args.order.replace('_', '-')
    n_sample_value = args.n_sample if args.n_sample > 0 else sample_size
    
    save_path = concat_path(
        args.save_path,
        f"{domain_clean}_k-{args.k_shot}_n-{n_sample_value}_{order_clean}_{model_name_clean}_s-{args.seed}.csv"
    )
    
    # Ensure save directory exists
    os.makedirs(args.save_path, exist_ok=True)
    
    # Save with original variables + pred_label
    save_data = test_data[orig_variables + ['pred_label']]
    save_data.to_csv(save_path, index=False)
    logger.info(f"Results saved to {save_path}")
    
    # Process classification report
    test_data['label'] = test_data['label'].astype(str).str.lower().str.strip()
    
    cls_report = classification_report(
        y_true=test_data['label'],
        y_pred=test_data['pred_label'],
        output_dict=True,
        zero_division=0
    )
    
    # Print classification report
    print("\n" + "="*80)
    print("CLASSIFICATION REPORT")
    print("="*80)
    print(classification_report(
        y_true=test_data['label'],
        y_pred=test_data['pred_label'],
        zero_division=0
    ))
    print("="*80)
    
    # Save classification report as json to Result/Report/kshot/
    # Format: [domain]_k-[kshot]_n-[n_sample]_[order]_[model_name].json
    # Use underscores as separators, replace underscores within components with dashes
    report_filename = f"{domain_clean}_k-{args.k_shot}_n-{n_sample_value}_{order_clean}_{model_name_clean}_s-{args.seed}.json"
    report_dir = concat_path('Result/Report', 'kshot')
    os.makedirs(report_dir, exist_ok=True)
    report_path = concat_path(report_dir, report_filename)
    
    save_dict_as_json(cls_report, report_path, verbose=True)
    logger.info(f"Classification report saved to {report_path}")
    
    print("\n" + "="*80)
    print("INFERENCE COMPLETE")
    print("="*80)

