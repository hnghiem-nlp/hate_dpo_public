"""Script to run KTO trainer to train a model."""

import random, argparse, time
import pandas as pd 

from Code.utils.generation_util import (
    remove_characters_between_markers, 
    extract_substring_from_markers, 
    check_all_substrings_in_text
)
from Code.utils.prompt_util import  * 
from Code.utils.model_util import *
from Code.utils.helpers import * 

logger = setup_logger(__name__)


def argumentParser():
    parser = argparse.ArgumentParser()
    # Data
    parser.add_argument('--data_path', type=str, default='', help='Path to data')
    parser.add_argument('--data_file', type=str, default='', help='Training data filename')
    # Criteria
    parser.add_argument('--required_components', type=str, nargs='+',
                        default=[
                            'EVALUATION:',
                            'Fluency:',
                            'Informativeness:',
                            'Persuasiveness:',
                            'Soundness:',
                            'PREFERRED EXPLANATION:'
                        ],
                        help='List of required strings to show in judge output')
    return parser


if __name__ == "__main__":
    parser = argumentParser()
    args = parser.parse_args()
    
    logger.info(f"REQUIRED COMPONENTS:\n{args.required_components}")
   
    data_path = concat_path(args.data_path, args.data_file)

    # remvoe this 
    # data_path = "./Output/judge/Meta-Llama-3.1-8B-Instruct/hatecot-val-1-n-200-cls-all-gen-config-1_prompt-JUDGE_gen-config-1.csv"
    data = pd.read_csv(data_path)

    assert 'judge' in data.columns, "No column 'judge' in the dataset"

    data['judge'] = data['judge'].fillna('')

    # Standardize judge output
    data['judge_edited'] = data['judge'].apply(
        lambda x: remove_characters_between_markers(
            x,
            start_marker='\n',
            end_marker='PREFERRED EXPLANATION:'
        )
    )

    # Extract the preferred explanation and use lower case for later comparison
    data['exp_judge'] = data['judge_edited'].apply(
        lambda x: extract_substring_from_markers(
            x, ['PREFERRED EXPLANATION:'], False
            ).strip().lower()
    )

    # Check for all necessary component
    data['components_yn'] = data['judge_edited'].apply(
        lambda x: check_all_substrings_in_text(
            x, 
            args.required_components
        )
    )

    # Is the judge's preferred answer matching the ground truth
    data['match_yn'] = data['correct'] == data['exp_judge']

    # Must meet all conditions to make consider good for KTO
    data['kto_label'] = data[['components_yn', 'match_yn']].apply(
        lambda x: all(x), axis=1
    )

    ## Rename variables for final versions
    # if 'label' in data.columns:
    #     data.rename(columns={'label': 'true_label'}, inplace=True)
    
    # data.rename(columns={'kto_label': 'label'}, inplace=True)
    data.rename(columns={'judge_edited': 'completion'}, inplace=True)

    select_variables = ['uid', 'domain', 'label', 'post', 'exp_a', 'exp_b', 'completion', 'correct', 'kto_label']
    data = data[select_variables]
    # Save file
    save_name = data_path.replace('.csv', '_kto.csv')
    data.to_csv(save_name, index=False)
    logger.info(f"Data saved to:\n{save_name}")

