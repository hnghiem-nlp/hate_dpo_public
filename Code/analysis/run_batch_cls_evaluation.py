"""Script to batch process the cls evaluation."""

import argparse, os, sys, time

from Code.utils.data_util import *
from Code.utils.helpers import *
from Code.utils.model_util import run_subprocess_real_time


logger = setup_logger(__name__)

def argumentParser():
    parser = argparse.ArgumentParser()
    # Data
    parser.add_argument('--model_path', type=str,
                        default="./Model/checkpoints/cls/",
                        help='Path to data')
    parser.add_argument('--model_type', type=str,
                        default='', help='Type of model (short name)')
    parser.add_argument('--data_path', type=str,
                        default="./Data/testing", 
                        help='Path to the data to evaluate on.')
    parser.add_argument('--data_partition', type=str, default='val',
                        help="Type of evaluation data (e.g. 'val', 'test')")
    parser.add_argument('--domain', type=str, default=['hatexplain', 'implicit_hate', 'latent_hate'], nargs='+',
                        help='List of the domains to evaluate')
    parser.add_argument('--batch_size', type=str, default='6',
                        help='Batch size to performn inference')
    parser.add_argument('--k_shot', type=str, default='0',
                        help='Number of samples to take from each class. If 0, no sampling is done')
    parser.add_argument('--model_limit', type=int, default=100,
                        help='Number of models to process. Stop if exceed this limit')
    parser.add_argument('--choose_random_answer', action='store_true',
                        help='Choose random answer when processing prediction if True')
    # Saving
    parser.add_argument('--skip_inference', action='store_true',
                        help='Skip inference for result and only compile the result')
    
    parser.add_argument('--verbose',  action='store_true',
                        help='Print out results if True')


    return parser.parse_args()


if __name__ == '__main__':
    args = argumentParser()
    model_path = concat_path(args.model_path, args.model_type)
    data_partition = args.data_partition
    assert data_partition in ['val', 'test'], "Data partition must be either 'val' or 'test'"

    domains = args.domain

    start = time.time()

    counter = 0 
    for model_name in os.listdir(model_path): 
        for domain in domains: 
            if domain in model_name: 
                if args.verbose:
                    logger.info(f"Processing model: {model_name}")

                data_file = f"{domain}_{data_partition}.csv"
                command_args = [
                    sys.executable, '-m', 'Code.analysis.run_cls_evaluation',
                    '--model_path', model_path,
                    '--model_name', model_name,
                    '--data_path', args.data_path,
                    '--data_file', data_file,
                    '--batch_size', args.batch_size,
                    '--k_shot', args.k_shot,
                ]

                if args.skip_inference: 
                    command_args.append('--skip_inference')
                if args.choose_random_answer:
                    command_args.append('--choose_random_answer')

                try: 
                    run_subprocess_real_time(command_args)
                except: 
                    logger.error(f"Error processing model {model_name}")
                    continue

                counter += 1
                if counter > args.model_limit: 
                    raise ValueError("Too many models to process. Exiting...")

    end = time.time()
    logger.info(f"FINISH BATCH EVALUATION. Time taken: {end - start} seconds")
                
            
        