"""Synsthesize all the result json file and parse into single report"""

import argparse, os 
import pandas as pd

from Code.utils.helpers import *
from Code.utils.data_util import parse_result_component, extract_metrics_from_result

logger = setup_logger(__name__)

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--result_path', type=str, default='./Result',
                        help='Path to result files')
    parser.add_argument('--domain', type=str, default='',
                        help='Name of the domain (folder) to compile the results')
    parser.add_argument('--output_path', type=str, default='./Result',
                        help='Path to save the compiled report')
    parser.add_argument('--verbose', action='store_true',
                        help='Print out the result if True')

    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()
    domain = args.domain
    result_path = concat_path(args.result_path, domain)

    report = []
    print(f"Looking for files in directory:\n{result_path}")
    for filename in os.listdir(result_path):
        if filename.endswith('.json') and domain in filename:
            file_path = os.path.join(result_path, filename)

            try: 
                components = parse_result_component(filename)
            except:
                print(f"Error while parsing file:\n{filename}")
                continue

            if args.verbose: 
                logger.info(f"Parsing file: {components}")

            try: 
                result = load_json(file_path)
                metrics = extract_metrics_from_result(result)
                # merge the result
                all_result = components | metrics
                report.append(all_result)
            except: 
                logger.error(f"Cannot load result file {file_path}")
                continue
            
    # Compile reports
    report_df = pd.DataFrame(report)
    report_df = report_df.fillna('--')

   # Save the report
    if args.output_path:
        result_path = concat_path(args.output_path, 'Report')
    else: 
        result_path = concat_path(args.result_path, 'Report')
    check_and_create_directory(result_path)

    report_filename = f'{domain}_report.csv'
    report_df.to_csv(f'{result_path}/{report_filename}', index=False)

    logger.info(f"Report saved at: {result_path}/{report_filename}")