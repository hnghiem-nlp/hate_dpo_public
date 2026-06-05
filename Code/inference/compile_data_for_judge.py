"""Script to retrieve and combine inference outputs into a single file for the judge."""

import argparse
import numpy as np
import pandas as pd

from Code.utils.model_util import get_checkpoint_name
from Code.utils.data_util import deduplicate_by_variable
from Code.utils.helpers import * 

logger = setup_logger(__name__)

def swap_variables(a, b, swap: int) -> list:
    """Swap the variables a and b based on the swap indicator."""
    if swap: 
        return [b, a]
    else:
        return [a, b]
    

def argumentParser():
    parser = argparse.ArgumentParser()
    # Data
    parser.add_argument('--data_path', type=str, default='', required=True,
                        help='Path to data directory where the positive/negative files are.')
    # parser.add_argument('--model_name', type=str, default='', required=True,
    #                     help='Name of the model used for inference.')
    parser.add_argument('--data_name', type=str, default='', required=True,
                        help='Name of the dataset whose inference was done on.')
    parser.add_argument('--n_sample', type=int, default=None, required=True,
                        help='Path to the directory where the output file should be saved.')
    # parser.add_argument('--cls_type', type=str, default='', required=True,
    #                     help='Type of classification model used, either positive or negative.')
    parser.add_argument('--extension', type=str, default='csv', 
                        help='The file type extension of the output files')
    parser.add_argument('--config_index', type=str, default=['1'], required=True, nargs='+',
                        help='Index of the config to be used.')
    # parser.add_argument('--positive_only', action='store_true',
    #                     help='Whether to only compile positive data with negative config.')

    parser.add_argument('--seed', type=int, default=123, 
                        help='Seed for random number generation.')
                    
    return parser


if __name__ == '__main__': 

    # Parse the arguments to assemble the file structures
    args = argumentParser().parse_args()
    logger.info(f"CHECKING DIRECTORY:\n\t{args.data_path}")

    data_dict = {}
    positive_only = False

    assert isinstance(args.config_index, list), \
        "Config index must be a list of strings."
    
    config_indices = args.config_index
    if len(args.config_index) == 2:
        assert '1' in args.config_index, \
            "Config index must contain '1' for positive data."
        
        config_indices.sort()
        cls_types = ['positive']
        positive_only = True # only compile positive data
    else: 
        cls_types = ['positive', 'negative']

    logger.info(args.config_index)

    # Read in and modify data if necessary
    for config_index in config_indices:
        for cls_type in cls_types:
            file_prefix = get_checkpoint_name(
                model_name='',
                data_name=args.data_name,
                n=args.n_sample,
                cls=cls_type,
                gen_config=config_index
            )

            filename = f'{file_prefix}.{args.extension}'
            file_exist = file_exist_in_path(args.data_path, filename)

            if not file_exist: 
                raise FileNotFoundError(f"File not found: {filename}")
            else:
                logger.info(f"File found:\n{filename}")
                
            temp = pd.read_csv(f'{args.data_path}/{filename}')
            temp = deduplicate_by_variable(temp, 'uid')

            if positive_only and config_index != '1':
                temp.rename(columns={'positive': 'negative'}, inplace=True)
                data_dict['negative'] = temp # the latter config is default to negative``
                continue
        
            data_dict[cls_type] = temp

    # Combine the data  
    merge_key = ['uid']
    kept_columns = merge_key + ['domain', 'label', 'post', 'target']

    positive_columns = kept_columns + ['positive']
    negative_columns = merge_key + ['negative']
    logger.info(f"Columns kept: {kept_columns}")

    # Merge into a single DF
    data = pd.merge(
        left=data_dict['positive'][positive_columns] ,
        left_on=merge_key,
        right=data_dict['negative'][negative_columns],
        right_on=merge_key,
        how='inner',
    )

    assert data.shape[0] == data_dict['positive'].shape[0], \
        f"""Mismatched data shape:
        Merged data: {data.shape}
        Positive data: {data_dict['positive'].shape}"""
    
    # Create a randomized variable to keep track of swaping expla
    np.random.seed(args.seed)
    data['swap'] = np.random.choice([0, 1], size=len(data))
    if not positive_only:
        data['correct'] = data.swap.apply(lambda x: 'exp_a' if x == 0 else 'exp_b')
    else:  
        data['correct'] = ''

    data[['exp_a', 'exp_b']] = data.apply(
        lambda x: swap_variables(x['positive'], x['negative'], x['swap']),
        axis=1,
        result_type='expand'
    )
    
    # Select samples if specified
    if args.n_sample > 0:
        data = data.sample(n=args.n_sample, random_state=args.seed)

    save_filename = get_checkpoint_name(
        model_name='',
        data_name=args.data_name,
        n=args.n_sample,
        cls='all',
        gen_config=config_indices[-1] 
    )

    final_columns = merge_key + \
        ['domain', 'label', 'post', 'target', 'swap', 'exp_a', 'exp_b', 'correct']
    save_path = f'{args.data_path}/{save_filename}.{args.extension}'
    data[final_columns].to_csv(save_path, index=False)
    logger.info(f"Data saved to:\n{save_path}")