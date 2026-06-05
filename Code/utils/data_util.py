"""Functions to help manipuate data"""

import re
import random
from typing import List, Dict

import numpy as np 
import pandas as pd
from datasets import Dataset
from sklearn.model_selection import train_test_split

from Code.utils.helpers import (
    setup_logger, load_json, file_exist_in_path, concat_path
)
from Code.utils.generation_util import (
    extract_substring_from_markers
)
logger = setup_logger("DATA_UTIL")

############################################ DATA HELPERS #########################################
REQUIRED_COLUMN_DICT = {
    'sft': ['post', 'domain'],
    'dpo': ['prompt', 'chosen', 'rejected'],
    'kto': ['prompt', 'completion', 'label']
}


def split_train_test(
        df: pd.DataFrame, 
        split_size: List[float], 
        shuffle: bool = True,
        seed: int = 123,
    ) -> List[pd.DataFrame]: 
    """Split the data into train and test sets

    Parameters: 
    split_size List[float]: 
        The proportion of the data to be split into train, val, and test sets in that order
        Must sum to 1

    Returns:
        List[pd.DataFrame]: 
            The train, val, and test sets in that order
    """
    assert sum(split_size) == 1, "The split sizes must sum to 1"

    if len(split_size) == 2:
        train, test = train_test_split(
            df, 
            test_size=split_size[1], 
            random_state=seed,
            shuffle=shuffle
            )
        
        logger.info(
            f"Slit dataframe into:\nTrain: {train.shape}\nTest: {test.shape}"
            )
        
        return train, test

    # If 3 way portion is provided, split to train, val, test
    _, val_size, test_size = split_size
    train, test = train_test_split(
        df, 
        test_size=val_size + test_size, 
        random_state=seed,
        shuffle=shuffle
        )
    
    val, test = train_test_split(
        test, 
        test_size=test_size/(val_size + test_size), 
        random_state=seed, 
        shuffle=shuffle
    )

    logger.info(
        f"Slit dataframe into:\nTrain: {train.shape}\nVal: {val.shape}\nTest: {test.shape}"
        )

    return train, val, test


def deduplicate_by_variable(df: pd.DataFrame, var: str) -> pd.DataFrame:
    """
    Remove duplicate rows from the DataFrame based on the given variable.
    Keeps only the first occurrence of each unique value in the `var` column.

    Parameters:
    df: pd.DataFrame
        The input pandas DataFrame.
    var: str 
        The column name by which to deduplicate.

    Returns:
    pd.DataFrame: A DataFrame with duplicates removed based on `var`.
    """

    return df.drop_duplicates(subset=var, keep='first').reset_index(drop=True)


def get_required_columns(task: str) -> List[str]:
    """Get the required columns for the task

    Parameters:
    task: str
        The task for which to get the required columns

    Returns:
    List[str]: The required columns for the task
    """
    assert task in REQUIRED_COLUMN_DICT.keys(), \
        f"Task must be one of {list(REQUIRED_COLUMN_DICT.keys())}!"
    
    return REQUIRED_COLUMN_DICT[task]


def k_shot_sample(
    df, 
    group_var: str, 
    key_var: str, 
    k: int, 
    replace_to_meet_k: bool = False,
    random_state: int = 123):
    """Sample k examples from each group in the DataFrame
    
    Ensure that each sample is unique by the key_var

    Parameters:
    group_var: str
        The column name to group by
    key_var: str
        The column name to ensure uniqueness
    """
    unique_df = deduplicate_by_variable(df, key_var)

    sampled_df = unique_df.groupby(group_var, group_keys=False).apply(
        lambda x: x.sample(
            n=k, replace=replace_to_meet_k if len(x) < k else False, random_state=random_state
        )
    )
    
    return sampled_df.reset_index(drop=True)


def verify_data_format(df: pd.DataFrame, task: str):
    """Verify the necessary columns for the task
    """
    if isinstance(df, Dataset):
        columns = set(df.column_names)
    elif isinstance(df, pd.DataFrame):
        columns = set(df.columns)
    else:
        raise ValueError("Data must be a pandas DataFrame or HuggingFace Dataset")
    
    assert task in REQUIRED_COLUMN_DICT.keys(), \
        f"Task must be one of {list(REQUIRED_COLUMN_DICT.keys())}!"
    
    required_columns = REQUIRED_COLUMN_DICT[task]
    assert set(required_columns).issubset(columns), \
        f"Data must contain at least columns {', '.join(required_columns)}!"
    
    if task == 'sft':
        if 'explanation' in columns:
            logger.info("Column 'explanation' available in dataset. Might interfere with prompt format")
    
    logger.info(f"Columns {', '.join(required_columns)} available in dataset.")


def filter_dpo_df(
    df: pd.DataFrame, 
    markers: List[str] | str, 
    end_char: str = ''
    ) -> pd.DataFrame:
    """Ensure DF contains only acceptable Chosen and Rejected columns

    Chosen: The label must be the same as the true label 
    Rejected: The label must be different from the true label
    """
    if isinstance(markers, str):
        markers = [markers]

    markers = [m.lower() for m in markers] 
    end_char = end_char.lower()

    orig_shape = df.shape
    orig_columns = df.columns

    # Check if accepted and rejected responses are OK
    df['chosen_label'] = df['chosen'].apply(
        lambda x : extract_substring_from_markers(x.lower(), markers, False).replace(end_char, '').strip() \
        if x == x else ''
    )

    df['rejected_label'] = df['rejected'].apply(
        lambda x : extract_substring_from_markers(x.lower(), markers, False).replace(end_char, '').strip() \
        if x == x else ''
    )

    df['chosen_ok'] = df['label'].str.lower() == df['chosen_label']
    df['rejected_ok'] = df['label'].str.lower() != df['rejected_label']

    df['keep'] = df['chosen_ok'] & df['rejected_ok']

    df = df[df['keep'] == True]
    df = df[orig_columns]

    removed_rows = orig_shape[0] - df.shape[0]
    logger.info(f"Removed {removed_rows} rows from DF for DPO\n"
                f"Old shape: {orig_shape} -> New shape: {df.shape}")

    return df


def truncate_df_columns(df: pd.DataFrame, vars: List[str], length: int):
    """
    Truncates the entries in the specified columns of the DataFrame if they are longer than the given length.

    Parameters:
    df: pd.DataFrame
        The DataFrame containing the columns to be truncated.
    vars: list of str
        The names of the columns to be truncated.
    length: int
        The maximum allowed length of the entries in the columns.

    Returns:
    pd.DataFrame
        The DataFrame with the truncated columns.
    """

    truncated_vars = []
    for var in vars:
        if var in df.columns:  # Check if the column exists in the DataFrame
            df[var] = df[var].apply(lambda x: x[:length] if isinstance(
                x, str) and len(x) > length else x)
            truncated_vars.append(var)
        else:
            logger.info(f"Warning: Column '{var}' does not exist in the DataFrame.")

    logger.info(f"Truncated columns: {', '.join(truncated_vars)} to {length} characters.")

    return df


def append_negative_label_to_df(
        df: pd.DataFrame,
        def_dict: Dict[str, str], 
        label_var: str = 'label', 
        key_var: str = 'uid'
    ) -> pd.DataFrame:
    """Append rows with negative labels to the DataFrame with a single domain

    Parameters:
    df_edit: pd.DataFrame 
        The DataFrame should be deduplicated by keys
    def_dict: Dict[str, str]
        A dictionary containing label for each definition
    label_var: str 
        The column name for the label variable
    """
    assert label_var in df.columns, f"Label variable {label_var} not found in DataFrame"
    assert df[key_var].is_unique, f"Key variable {key_var} is not unique"

    # Create negative labels
    k = len(def_dict)
    neg = pd.DataFrame(df[key_var].repeat(k).reset_index(drop=True)) 
    # Assign the 'all_labels' column with repeated values of keys from def_dict
    neg['aux_label'] = list(def_dict.keys()) * len(df)

    assert len(neg) == len(df) * k, \
    f"Length mismatched: {len(neg)} != {len(df) * k}"
    
    # Merge the negative labels with the original DataFrame
    final = pd.merge(df, neg, how='left', on=key_var)
    final.rename(columns={label_var: 'true_label'}, inplace=True)
    final.rename(columns={'aux_label': label_var}, inplace=True)

    return final


def mass_append_negative_label_to_df(
    df: pd.DataFrame,
    dfn_dict: Dict,
    label_var: str = 'label',
    key_var: str = 'uid'
    ) -> pd.DataFrame: 
    """Append negative labels to DF that includes multiple domains

    Returns:
        pd.DataFrame
        The DataFrame with duplicated rows that come from the negative labels
    """
    all_domains = list(df['domain'].unique())
    assert df[key_var].is_unique, f"Key variable {key_var} is not unique"

    edit_dfs = []
    for domain in all_domains:
        logger.info(f"Appending negative labels for domain: {domain}")
        if dfn_dict.get(domain, ''):
            def_dict = dfn_dict[domain]
        else: 
            logger.info(f"Domain {domain} not found in definition dictionary")
            continue

        domain_df = df[df.domain == domain]
        domain_df = append_negative_label_to_df(domain_df, def_dict, label_var, key_var)
        edit_dfs.append(domain_df)
    
    final = pd.concat(edit_dfs, axis=0).reset_index(drop=True)
    final['positive_yn'] = final[['true_label', label_var]].apply(lambda x: x[0] == x[1], axis=1)

    return final
    

def format_df_for_dpo(
    df: pd.DataFrame, 
    group_var: str, 
    key_var: str, 
    pivot_var: str) -> pd.DataFrame:
    """Format the DF to from long to wide, compatible for DPO training

    For all rows in a unique group_var, pivot using pivot_var to create a wide format
    
    Parameters:
    df: pd.DataFrame
        DataFrame should contain [uid,domain,post,true_label,target,label,positive_yn,completion]
    group_var: str
        The column name to group by (typically key uid)
    key_var: str
        The column to split between reject/accept answers
    pivot_var: str
        The column with True/False value indicator to split key_var
    """
    orig_columns = df.columns

    if 'explanation' in orig_columns:
        logger.info("Column 'explanation' in dataset. DELETE to avoid interfere with prompt format")
        del df['explanation']

    # Split DataFrame based on the pivot_var (True and False)
    df_true = df[df[pivot_var] == True].copy()
    df_false = df[df[pivot_var] == False].copy()
    df_false = df_false[[group_var, key_var]]

    # Merge on the group_var list to create the True-False pairs
    merged_df = pd.merge(df_true, df_false, on=group_var, suffixes=('_true', '_false'))

    chosen_columns = set(orig_columns).intersection(set(merged_df.columns))
    chosen_columns = [c for c in orig_columns if c in chosen_columns]
    chosen_columns = list(chosen_columns) + [f"{key_var}_true", f"{key_var}_false"]

    merged_df = merged_df[chosen_columns]
    
    # DPO requires accepted/ rejected columns
    merged_df.rename(
        columns={key_var + '_true': 'chosen', key_var + '_false': 'rejected'},
        inplace=True)

    return merged_df


def format_df_for_kto(
    df: pd.DataFrame, 
    completion_var: str, 
    label_var: str
    ) -> pd.DataFrame:
    """Format the DF to from long to wide, compatible for KTO training

    KTO dataframe expects prompt, kto, completion variables
    
    Parameters:
    df: pd.DataFrame
        DataFrame should contain [uid,domain,post,true_label,target,label,positive_yn,completion]
    completion_var: str
        Name of column to be used as COMPLETION
    label_var: str
        Name of column to be used as Label
    """
    if 'explanation' in df.columns:
        logger.info(
            "Column 'explanation' in dataset. DELETE to avoid interfere with prompt format")
        del df['explanation']

    if label_var != 'label' and 'label' in df.columns:
        del df['label'] 
    
    # Rename to proper fo
    df.rename(columns={completion_var: 'completion', label_var: 'label'}, inplace=True) 
    
    return df


def get_negative_kto_undesirable_weight(domain) -> float: 
    """
    Get the undesirable weight for KTO training based on domain
    """
    domain = domain.lower()
    if domain == 'implicit_hate': 
        return 0.2
    elif domain in ('latent_hate', 'hatexplain'): 
        return 0.5 
    
    return 1 


def process_prediction(
        pred: str,
        label_space: list,
        cutoff_length: int = 50,
        end_marker: str = 'label:', 
        choose_random_answer: bool = False
    ) -> str:
    """
    Process the prediction returned in the explanation. 

    Params:
    pred: str, the prediction returned by the model
    label_space: list, the list of possible labels
    cutoff_length: int, the maximum length of the prediction
    end_marker: str, the marker to locate the prediction
    choose_random_answer: bool, if True, return a random answer from the label_space
        if a legitimate predition is not found

    Returns: 
    str: The processed prediction
    """
    random_prediction = ''

    label_space = [l.lower().strip() for l in label_space]
    if choose_random_answer:
        random_prediction = random.choice(label_space)

    if not pred: return random_prediction

    pred = pred.lower().strip()
    pred = extract_substring_from_markers(pred, end_marker, False)

    if len(pred) >= cutoff_length:
        return random_prediction

    # if found verbatim
    if pred in label_space:
        return pred

    # if not, look for first partial substring that matches a legal label
    found_order = {label: pred.find(label) for label in label_space}

    first_pred = ('', 100)
    for k, v in found_order.items():
        if v != -1 and v < first_pred[1]:
            first_pred = (k, v)
            
    if first_pred[0]: return first_pred[0]

    return random_prediction if choose_random_answer else ''


def parse_result_component(filename: str):
    """
    Parse the filename into components during training
    """
    pattern = r"^(?P<model>[^_]+)_(?P<k>\d+)shot_sft-(?P<sft>\d+)(_(?P<index_type>dpo|kto)-(?P<index>\d+))?_(?P<domain>.+)_(?P<partition>[^.]+)"

    # Match the pattern with the filename
    match = re.match(pattern, filename)
    if not match:
        raise ValueError(f"Filename does not match expected pattern:\n{filename}")

    # Extract matched parts into a dictionary
    parsed = match.groupdict()

    # Convert appropriate fields to integer
    parsed["k"] = int(parsed["k"])
    parsed["sft"] = int(parsed["sft"])

    if parsed.get("index") is not None:
        parsed[parsed.pop("index_type")] = int(parsed.pop("index"))
    
    parsed = {k: v for k, v in parsed.items() if v is not None}

    return parsed


def extract_metrics_from_result(result: dict) -> dict:
    """
    Get the important metrics from the result of classification
    """
    metrics = {
        'accuracy': result['accuracy'],
        'macro f1': result['macro avg']['f1-score'],
        'macro precision': result['macro avg']['precision'],
        'macro recall': result['macro avg']['recall'],
        'support': result['macro avg']['support']
    }

    # Round each float value to 2 decimal places
    rounded_metrics = {key: round(value, 2) if isinstance(value, float) else value for key, value in metrics.items()}

    return rounded_metrics


####################################### NAME HELPERS  #############################################
XTO_SHORTEN_MAP = {""
    'hatecot': 'hc',
    'cls-all-gen-config': 'cag',
    'prompt-JUDGE-gen-config': 'pjg', 
    'prompt-JUDGE_gen-config': 'pjg'
}

XTO_EXPAND_MAP = {v: k for k, v in XTO_SHORTEN_MAP.items()}  # Reverse mapping

def shorten_filename(long_name, shorten_map):
    # Handle dynamic patterns for val-k and n-k
    long_name = re.sub(r'val-(\d+)', r'v\1', long_name)  # Convert val-k to vk
    long_name = re.sub(r'n-(\d+)', r'n\1', long_name)    # Convert n-k to nk

    # Apply static mappings from shorten_map
    for long, short in shorten_map.items():
        long_name = long_name.replace(long, short)

    return long_name


def expand_filename(short_name, expand_map):
    # Handle dynamic patterns for v-k and n-k
    # Convert vk back to val-k
    short_name = re.sub(r'v(\d+)', r'val-\1', short_name)
    # Convert nk back to n-k
    short_name = re.sub(r'n(\d+)', r'n-\1', short_name)

    # Apply static mappings from expand_map
    for short, long in expand_map.items():
        short_name = short_name.replace(short, long)

    return short_name

if __name__ == "__main__":
    pass
    # test split size 
    # df = pd.DataFrame(np.random.randn(100, 4), columns=list('ABCD'))
    # train, val, test = split_train_test(df, [1/3, 1/3, 1/3])

    # 1. GENERATE HATECOT TRAIN, VAL AND TEST
    # hatecot = pd.read_csv("./Data/training/hatecot_final.csv")
    # train, val, test = split_train_test(hatecot, [0.8, 0.1, 0.1])
    # save_dir="./Data/training/"
    # train.to_csv(concat_path(save_dir, "hatecot_train.csv"), index=False)
    # val.to_csv(concat_path(save_dir, "hatecot_val.csv"), index=False)
    # test.to_csv(concat_path(save_dir, "hatecot_test.csv"), index=False)

    # 2. FURTHER SPLIT HATECOT_VAL TO HATECOT_VAL_1 AND HATECOT_VAL_2
    # hatecot_val = pd.read_csv(
    #     "hatecot_val.csv"
    # )
    # hatecot_val_1, hatecot_val_2 = split_train_test(hatecot_val, [0.8, 0.2]) 
    # save_dir="Data/training/"
    # hatecot_val_1.to_csv(concat_path(save_dir, "hatecot_val_1.csv"), index=False)
    # hatecot_val_2.to_csv(concat_path(save_dir, "hatecot_val_2.csv"), index=False)

    # # Example usage
    # long_name = "hatecot-val-1-n-0-cls-all-gen-config-1-n-0-prompt-JUDGE-gen-config-1-kto_n_sample-100-lora-0-dpo-100"
    # short_name = shorten_filename(long_name, KTO_SHORTEN_MAP)
    # expanded_name = expand_filename(short_name, KTO_EXPAND_MAP)

    # print(f"Shortened: {short_name}")
    # print(f"Expanded: {expanded_name}")

    # 3. TEST APPENDING NEGATIVE LABEL
    # df = pd.read_csv("Data/training/hatecot_val_1.csv")
    # df = df[df.domain == 'toraman'].drop_duplicates(subset='uid', keep='first').reset_index(drop=True)
    # def_dict = {
    #     "Hate": "Contains language that targets, incites violence against, threatens, or calls for physical damage for an individual or a group of people because of some identifying trait or characteristic.",
    #     "Offensive": "Contains language that humiliates, taunts, discriminates, or insults an individual or a group of people in any form.",
    #     "Normal": "Contains language that does not fall into neither Offensive nor Hate category."
    # }
    # df = append_negative_label_to_df(df, def_dict)

    # df = df.drop_duplicates(subset='uid', keep='first').reset_index(drop=True)
    # dfn_dict = load_json(
    #     "Data/training/definition_config.json")
    
    # df = mass_append_negative_label_to_df(df, dfn_dict)
    # df.to_csv("Data/training/test_neg.csv", index=False)

    # 4. SPLIT TEST-DOMAIN DATA INTO TRAIN AND VAL
    # data_dir = "./Data/testing"
    # for domain in ['hatexplain', 'implicit_hate', 'latent_hate']: 
    #     print("Processing domain: ", domain)
    #     df = pd.read_csv(f"{data_dir}/{domain}_orig_train.csv")
    #     train, val = split_train_test(df, [0.7, 0.3])
    #     print(train.groupby('label').count())
    #     print(val.groupby('label').count())

    #     train.to_csv(f"{data_dir}/{domain}_train.csv", index=False)
    #     val.to_csv(f"{data_dir}/{domain}_val.csv", index=False)



