"""Script to get performance metrics of the model from the inference task."""

import argparse, time, sys
import random
import pandas as pd 
from time import time

from sklearn.metrics import classification_report

from Code.utils.data_util import *
from Code.utils.generation_util import reformat_explanation
from Code.utils.helpers import *

logger = setup_logger(__name__)


def argumentParser():
    parser = argparse.ArgumentParser()
    # Data
    parser.add_argument('--data_path', type=str,
                        default='Data/testing', help='Path to data')
    parser.add_argument('--data_file', type=str, default='',
                        help='Training data filename')
    parser.add_argument('--output_column',  type=str, default='output',
                        help='Name of the column to extract the prediction')
    parser.add_argument('--end_marker',  type=str, default='label:',
                        help='Special characters to extract the label')
    parser.add_argument('--choose_random_answer', action='store_true',
                        help='Choose random answer when processing prediction if True')
    parser.add_argument('--skip_reformat_output', action='store_true',
                        help='Skip reformatting output if True')
    # Saving
    parser.add_argument('--save_path', type=str,
                        default='./Result', 
                        help='Path to save outputs')
    parser.add_argument('--save_filename', type=str, default=None,
                        help='Name of the file to save the outputs')
    parser.add_argument('--save_prediction_file', action='store_true',
                        help='Save the prediction to a file if turned on')
    parser.add_argument('--seed', type=int, default=123, help='Random seed')
    # Verbosity
    parser.add_argument('--verbose',  action='store_true',
                        help='Print out results if True')


    return parser.parse_args()


if __name__ == '__main__':
    logger.info("INITIATING CLASSIFICATION EVALUATION")
    args = argumentParser()
    data_path = concat_path(args.data_path, args.data_file)

    data = pd.read_csv(data_path)
    logger.info(f'Dataset to collect result has shape: {data.shape}')

    assert 'label' in data.columns, "No 'label' column in the dataset"
    assert args.output_column in data.columns, f"No '{args.output_column}' column in the dataset"
    assert 'domain' in data.columns, "No 'domain' column in the dataset"

    label_space = data['label'].unique().tolist()
    domain = data['domain'].unique()[0]

    # Standardize output before obtaining prediction
    data[args.output_column].fillna('', inplace=True)
    if not args.skip_reformat_output: 
        data['edited'] = data[args.output_column].apply(
            lambda x: reformat_explanation(x, label_space=label_space)
        )
        data.rename(columns={args.output_column: 'orig_output'}, inplace=True)
        data.rename(columns={'edited': args.output_column}, inplace=True)
        logger.info("...Reformatted completion output to standard format...")

    # Get the performance metrics
    if args.choose_random_answer:
        logger.info("PROCESS PREDICTION:\tChoosing random answer if no legal answer found!")

    data['pred'] = data[args.output_column].apply(lambda x: process_prediction(
        x,  
        label_space, 
        end_marker=args.end_marker, 
        choose_random_answer=args.choose_random_answer
        )
    ) 
    logger.info("...Extracted prediction from the output...")

    #  Also create the raw prediciton without random answer
    random.seed(args.seed)
    data['raw_pred'] = data[args.output_column].apply(lambda x: process_prediction(
        x,  
        label_space, 
        end_marker=args.end_marker, 
        choose_random_answer=False
        )
    )
    data['empty_pred'] = data['raw_pred'].apply(lambda x: 0 if x else 1)

    num_empty_pred = data[data['raw_pred'] == ''].shape[0]
    num_empty_pct = round(num_empty_pred / data.shape[0] * 100, 2)
    logger.info(f"NOTE: There are {num_empty_pred} ({num_empty_pct}%) samples with empty prediction...")

    del data['raw_pred']
    
    # DISBALE WHEN DONE: Save the prediction to csv
    # if True or args.save_prediction_file:
    if args.save_prediction_file:
        prediction_filename = f'{args.save_path}/{domain}/{strip_extension(args.data_file)}_pred.csv'
        data.to_csv(prediction_filename, index=False)
        logger.info(f"...Saved prediction to {prediction_filename}!")


    result = classification_report(
        data.label.str.lower(), data.pred, output_dict=True, zero_division=1)
    
    if args.verbose:
        print(classification_report(
            data.label.str.lower(), data.pred, zero_division=1))
    
    result_savepath = f'{args.save_path}/{domain}/'
    check_and_create_directory(result_savepath)

    # If save_filename is specified in the argument, use it, else default to dataname
    if args.save_filename:
        save_filename = strip_extension(args.save_filename)
    else:
        save_filename = strip_extension(args.data_file)
        
    result_savepath += save_filename
    save_dict_as_json(result, result_savepath, True)
    
