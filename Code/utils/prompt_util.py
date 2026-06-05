"""Helper functions to format prompt tempplates"""

import random
import inspect
from typing import Dict
from typing import Optional, Dict, Callable, List, Tuple

import re
import pandas as pd

from datasets import Dataset

from Code.utils.prompt_templates import * 
from Code.utils.helpers import *

logger = setup_logger("PROMPT_UTIL")

# This dictionary contains the extra string that appears in the chat_template and 
# needs to be removed before the prompt is used
STR_TO_COMPRESS_DICT = {
    'llama-3.1': 'Meta-Llama-3.1-8B-Instruct'
}

def standardize_generation_params(generation_kwargs: dict, model: str) -> dict:
    """Standardize generation parameters for vLLM."""
    model_name = model.lower()
    if model_name in ('o3-mini', 'o3', 'o4', 'o4-mini'): 
        generation_kwargs.pop("temperature", None)
    
    return generation_kwargs


def extract_substrings(text: str) -> list:
    """Use regex to find all substrings inside curly braces

    Exapmle: "this is {a} and {b}" -> ['a', 'b']
    """

    return re.findall(r'\{(.*?)\}', text)


def extract_exp_and_label(text: str) -> dict:
    exp_marker = "EXPLANATION:"
    label_marker = "LABEL:"
    
    exp_start = text.upper().find(exp_marker)  # case-insensitive
    label_start = text.upper().find(label_marker)
    
    if exp_start == -1 or label_start == -1:
        return {"exp": None, "label": None}
    
    explanation = text[exp_start + len(exp_marker):label_start].strip()
    label = text[label_start + len(label_marker):].strip()
    
    return {"exp": explanation, "label": label}


# TBD: no longer needed since using the tokenzer dat
def get_model_prompt_template(model_name: str = 'llama-3') -> str | None:
    """
    Format the prompt with special tokens unique to each model
    """
    model_name = model_name.lower()

    llama3 = ['llama-3.1', 'llama-3']

    if any([(n in model_name) for n in llama3]):
        return LLAMA_3_1_PROMPT_TEMPLATE
    else:
        return DEFAULT_MODEL_PROMPT_TEMPLATE


def modify_end_char_for_model(
        end_char: str | None = '<END>',
        model_name: str = 'llama-3.1'
):
    """
    Format the end character for the model. 

    Default to '<END>' for all models except T5, which uses '<#>' during decoding.
    """
    if end_char is None or end_char == '':
        return ''

    if 't5' in model_name.lower():
        end_char = end_char.replace('<', '#')
        end_char = end_char.replace('>', '#')
        logger.info(f"Model is a T5 class. Changing end_char to {end_char}")
    
    return end_char 


def append_stopping_characters(
    prompt: str,
    end_char: str | None = '<END>'
    ) -> str: 
    """
    Append stopping characters to the end of the prompt
    """
    if end_char is None:
        return prompt
    
    return prompt + ' ' +  end_char


def append_stopping_characters_to_df(
        df: pd.DataFrame,
        apply_vars: List[str] | str, 
        end_char: str = ''
    ) -> pd.DataFrame:
    """
    Append stopping characters to the end of the string in dataset.

    """
    if isinstance(apply_vars, str):
        apply_vars = [apply_vars]  # Convert to list if a single column name is passed

    for var in apply_vars:
        df[var] = df[var].apply(
            lambda x: append_stopping_characters(x, end_char) if pd.notna(x) else x
        )
    
    return df


def remove_stopping_characters(prompt: str, end_chars: List[str]) -> str:
    """Remove stopping characters from the end of the prompt
    """
    for char in end_chars:
        prompt = prompt.replace(char, '')

    return prompt


def load_definition_dict(file_path: str, file_name: str) -> dict:
    """Read and Load the definition dict from a file
    """
    filepath = concat_path(file_path, file_name)
    if file_exist_in_path(file_path, file_name):
        return load_json(filepath)

    logger.warning(f"Definition file not found in {filepath}")
    return {}


def format_definition_block(dfn: Dict[str, str]):
    """Concatenate labels and definitions into a single string
    
    To be used for prompt template.
    """
    full_def = [k + ' : ' + v.capitalize() for k, v in dfn.items()]
    return '\n'.join(full_def)


def format_label_block(dfn: Dict[str, str]):
    """Concatenate label categories into a single string
    """
    labels = [l for l in dfn.keys()]
    # labels.insert(-1, 'and')
    return ', '.join(labels).replace('and,', 'and')


def format_prompt_suffix(prompt_template_id: str):
    if 'NO_EXP' in prompt_template_id:
        return 'noexp'
    if prompt_template_id == 'LABEL_NLI_TEMPLATE':
        return 'label_nli'
    if prompt_template_id == 'DEF_NLI_TEMPLATE':
        return 'def_nli'
    if 'W_EXP' in prompt_template_id:
        return 'wexp'

    return "default"
    

# def format_data_for_nli(
#     df: pd.DataFrame,
#     exp_var: str = "output"
#     ) -> List[str]:
#     """
#     Format the data for NLI prompt. For each original sample, create multiple samples with different labels.
#     """
#     if exp_var not in df.columns:
#         raise ValueError(f"exp_var {exp_var} not in dataframe columns")

#     orig_explanations = df[exp_var].tolist()    
#     explanations = []
#     pred_labels = []

#     for exp in orig_explanations:
#         if not isinstance(exp, str) or len(exp.strip()) == 0:
#             explanations.append("")
#             pred_labels.append("")

#         extracted_outputs = extract_exp_and_label(exp)
#         explanations.append(extracted_outputs["exp"])
#         pred_labels.append(extracted_outputs["label"])

#     return explanations, pred_labels


def format_data_for_nli(
    df: pd.DataFrame,
    exp_var: str = "output"
) -> Tuple[List[str], List[str]]:
    """
    Format the data for NLI prompt. For each original sample, create
    explanation and predicted label strings using a loose, robust parser:

    - Prioritize LABEL (case-insensitive). Extract what's after it as label.
    - For explanation, search only the portion before LABEL:
        * If EXPLANATION: tag exists, use the text after it.
        * Else if an 'assistant' token exists, use the text after it.
        * Else use the remaining prefix as-is.
    - If nothing is found, return empty strings.
    """
    if exp_var not in df.columns:
        raise ValueError(f"exp_var {exp_var} not in dataframe columns")

    def extract_exp_and_label_loose(text: str) -> Dict[str, str]:
        LABEL_RE   = re.compile(r'\bLABEL\b\s*[:\-]\s*(.+)', flags=re.IGNORECASE | re.DOTALL)
        EXPL_RE    = re.compile(r'\bEXPLANATION\b\s*[:\-]\s*(.+)', flags=re.IGNORECASE | re.DOTALL)
        ASSIST_RE  = re.compile(r'\bassistant\b[\s:,\-]*', flags=re.IGNORECASE)

        def _clean_label(raw: str) -> str:
            if not raw:
                return ""
            first_line = raw.splitlines()[0].strip().strip('"\'')

            m = re.match(r'([A-Za-z][A-Za-z \-_/]*?)\s*(?:[.;,]|$)', first_line)
            return m.group(1).strip() if m else first_line

        if not isinstance(text, str):
            return {"exp": "", "label": ""}

        s = text.strip()
        if not s:
            return {"exp": "", "label": ""}

        # 1) LABEL
        label = ""
        label_match = LABEL_RE.search(s)
        if label_match:
            label = _clean_label(label_match.group(1))
            prefix = s[:label_match.start()].rstrip()
        else:
            prefix = s

        # 2) EXPLANATION
        exp = ""
        expl_match = EXPL_RE.search(prefix)
        if expl_match:
            exp = expl_match.group(1).strip()
        else:
            assistant_match = ASSIST_RE.search(prefix)
            if assistant_match:
                after_assistant = prefix[assistant_match.end():].strip()
                exp = after_assistant if after_assistant else ""
            if not exp:
                exp = prefix.strip()

        return {"exp": exp or "", "label": label or ""}

    explanations: List[str] = []
    pred_labels: List[str] = []

    for raw in df[exp_var].astype(str).tolist():
        parsed = extract_exp_and_label_loose(raw)
        explanations.append(parsed["exp"])
        pred_labels.append(parsed["label"])

    return explanations, pred_labels


def format_kshot_examples(
    examples: List[Dict],
    exp_template: str,
    order: str,
    interleave_order: List[str] = None,
    seed: int = 42
) -> str:
    """Format k-shot examples using the provided template and ordering strategy.
    
    Parameters:
    examples: List[Dict]
        List of dictionaries with 'post' and 'label' keys
    exp_template: str
        Template string with {post} and {label} placeholders (e.g., EXAMPLE_FORMAT)
    order: str
        Ordering strategy: 'random', 'label', or 'interleave'
    interleave_order: List[str]
        Order of labels for interleaving (required if order='interleave')
    seed: int
        Random seed for reproducibility
    
    Returns:
    str: Formatted examples as a single string, with examples separated by newlines
    """
    if not examples:
        return ""
    
    # Validate order parameter
    assert order in ['random', 'label', 'interleave'], \
        f"order must be one of 'random', 'label', 'interleave', got '{order}'"
    
    if order == 'interleave' and interleave_order is None:
        raise ValueError("interleave_order must be provided when order='interleave'")
    
    # Format each example using the template
    formatted_examples = []
    for example in examples:
        formatted = exp_template.format(
            post=example['post'],
            label=example['label']
        )
        formatted_examples.append((formatted, example))
    
    # Order the examples based on the specified strategy
    if order == 'random':
        random.seed(seed)
        random.shuffle(formatted_examples)
        ordered_formatted = [fmt for fmt, _ in formatted_examples]
    
    elif order == 'label':
        # Group examples by label, preserving original order within each label group
        label_groups = {}
        for fmt, example in formatted_examples:
            label = example['label']
            if label not in label_groups:
                label_groups[label] = []
            label_groups[label].append(fmt)
        
        # Shuffle label order based on seed
        labels = list(label_groups.keys())
        random.seed(seed)
        random.shuffle(labels)
        
        # Create ordered list using shuffled label order
        ordered_formatted = []
        for label in labels:
            ordered_formatted.extend(label_groups[label])
    
    elif order == 'interleave':
        # Group examples by label
        label_groups = {label: [] for label in interleave_order}
        for fmt, example in formatted_examples:
            label = example['label']
            if label in label_groups:
                label_groups[label].append(fmt)
        
        # Interleave examples: cycle through labels, taking one from each until exhausted
        ordered_formatted = []
        # Find max length among labels that actually have examples
        label_lengths = [len(label_groups[label]) for label in interleave_order if label in label_groups and len(label_groups[label]) > 0]
        max_len = max(label_lengths) if label_lengths else 0
        
        for i in range(max_len):
            for label in interleave_order:
                if label in label_groups and i < len(label_groups[label]):
                    ordered_formatted.append(label_groups[label][i])
    
    # Join formatted examples with newlines
    return '\n'.join(ordered_formatted)


def format_base_prompt_template(
    prompt_template: str,
    post: str, 
    label: str | None = None, 
) -> str: 
    "Fill out the BASE CLS prompt template with post and label"
    full_prompt = prompt_template.format(
        prompt_template=prompt_template,
        post=post
    )

    if label: 
        full_prompt += f"LABEL: {label}"

    return full_prompt


def format_cls_prompt_template(
    prompt_template: str,
    post: str,
    domain: str,
    explanation: str | None = None,
    label: str | None  = None,
    dfn_dict: Dict[str, str] = {}
    ) -> str:
    """Fill out the CLS prompt template with componetns from the post and definitions.

    Parameters:
    post: str
        The post to be used in the prompt
    prompt: str
        The prompt template with components to be filled out 
    domain: str
        The domain of the post where labels and definitions are to be extracted
    explanation: str | None
        The explanation COT-style to provide justification for the labels
    label: str | None
        The final label of prediction in the prompt
    dfn_dict: Dict[str, str]
        The definition dict to be used in the prompt, with labels and definitions as K:V pairs
    """
    assert domain in dfn_dict, \
        "The domain name should be among the keys of the definition dict!"

    def_dict = dfn_dict[domain]

    definitions = format_definition_block(def_dict)
    labels = format_label_block(def_dict)

    full_prompt = prompt_template.format(
        categories=labels,
        definitions=definitions,
        post=post
    )

    if explanation:
        exp_block = (
            f"EXPLANATION: {explanation}"
            f"\nLABEl: {label}"
        )
        full_prompt += exp_block

    return full_prompt


def format_negative_cls_prompt_template(
    prompt_template: str,
    post: str,
    domain: str,
    label: str | None,
    dfn_dict: Dict[str, str] = {},
    keep_1_label: bool = False, 
    seed: int = 123
    ) -> str:
    """Fill out the Negative CLS prompt template with components from the post and definitions.

    This function removes the TRUE label from the definition block.

    Parameters:
    label: str
        The ground truth label of the post
    keep_1_label: bool
        If True, keep only one label in the definition block.
    """
    assert domain in dfn_dict, \
        "The domain name should be among the keys of the definition dict!"

    def_dict = {k: v for k, v in dfn_dict[domain].items() if k.lower() != label.lower()}

    if keep_1_label:
        random.seed(seed)
        random_label = random.choice(list(def_dict.keys()))
        def_dict = {random_label: def_dict[random_label]}

    definitions = format_definition_block(def_dict)
    labels = format_label_block(def_dict)

    full_prompt = prompt_template.format(
        categories=labels,
        definitions=definitions,
        post=post
    )

    return full_prompt


def format_positive_cls_prompt_template(
    prompt_template: str,
    post: str,
    domain: str,
    label: str | None,
    dfn_dict: Dict[str, str] = {},
    ) -> str:
    """Fill out the POSITIVE CLS prompt template with components from the post and definitions.

    This function keeps ONLY the TRUE label from the definition block.

    Parameters:
    label: str
        The ground truth label of the post
    keep_1_label: bool
        If True, keep only one label in the definition block.
    """
    assert domain in dfn_dict, \
        "The domain name should be among the keys of the definition dict!"

    def_dict = {k: v for k, v in dfn_dict[domain].items() if k.lower() == label.lower()}

    if (label in dfn_dict[domain]) | (label.lower() in dfn_dict[domain]):
        def_dict = {label: dfn_dict[domain][label]}
    else:
        return 'Label not in definition dict!'

    definitions = format_definition_block(def_dict)
    labels = format_label_block(def_dict)

    full_prompt = prompt_template.format(
        categories=labels,
        definitions=definitions,
        post=post
    )

    return full_prompt


def format_judge_prompt_template(
    prompt_template: str,
    post: str | None,
    domain: str | None,
    exp_a: str | None,
    exp_b: str | None,
    dfn_dict: Dict[str, str],
    label: str | None = None
): 
    """Fill out the DPO prompt template with components from the post and definitions.

    The DPO prompt should expect post, definitions, criteria, and two explanations.
    """
    assert domain in dfn_dict, \
        "The domain name should be among the keys of the definition dict!"
    
    def_dict = dfn_dict[domain]
    definitions = format_definition_block(def_dict)

    full_prompt = prompt_template.format(
        post=post,
        definitions=definitions,
        # criteria=criteria,
        exp_a=exp_a,
        exp_b=exp_b
    ) 

    # Append label blog if available
    if label:
        full_prompt += f"\n{label}"

    return full_prompt


def format_label_nli_template(
    prompt_template: str,
    pred_label: str , 
    explanation: str
) -> str:
    """Fill out the LABEL NLI prompt template with components from the label and explanation.
    """
    full_prompt = prompt_template.format(
        pred_label=pred_label,
        explanation=explanation
    )
    return full_prompt


def format_def_nli_template(
    prompt_template: str,
    explanation: str, 
    pred_label: str,
    dfn_dict: Dict[str, str],
) -> str:
    """Fill out the DEF NLI prompt template with components from the label, explanation, and definitions.

    Params: 
    dfn_dict: Dict[str, str]
        The definition dict to be used in the prompt, with labels and definitions as K:V pairs
        Must already be tailored for the specific domain

    """
    # Select the correct definition
    definition = dfn_dict.get(pred_label, None)
    if not definition:
        raise ValueError(f"The pred_label '{pred_label}' is not found in the definition dict!")
    
    full_prompt = prompt_template.format(
        definition=definition.capitalize(),
        explanation=explanation
    )
    return full_prompt


def get_prompt_format_function(prompt_template: str, cls_type: str = 'default') -> Callable:
    """Get the appropriate prompt format function based on the prompt template
    """
    assert cls_type in ['default', 'positive', 'negative'], \
        "The cls_type should be one of 'default', 'positive', 'negative'!"

    if prompt_template == 'CLS_PROMPT_TEMPLATE':
        if cls_type == 'negative':
            return format_negative_cls_prompt_template
        elif cls_type == 'positive':
            return format_positive_cls_prompt_template
        # elif cls_type == 'conditional':
        #     return format_conditional_cls_prompt_template
        else: 
            return format_cls_prompt_template
    elif prompt_template == 'CLS_PROMPT_NO_EXP':
        return format_cls_prompt_template
    elif prompt_template == 'BASE_CLS_PROMPT_TEMPLATE':
        return format_base_prompt_template
    elif prompt_template == 'LABEL_NLI_TEMPLATE':
        return format_label_nli_template
    elif prompt_template == 'DEF_NLI_TEMPLATE':
        return format_def_nli_template
    elif 'JUDGE_PROMPT_TEMPLATE' in prompt_template:
        return format_judge_prompt_template 
    else:
        logger.warning(f"No function matches the specified prompt_template: {prompt_template}")
        return None


def construct_prompt_from_dataset(
    df: pd.DataFrame,
    prompt_template: str,
    prompt_function: Callable,
    dfn_dict: dict,
    new_col_name: str = 'text',
    end_char: str = '',
    return_hf_dataset: bool = False, 
    remove_other_columns: bool = False
    ) -> Dataset | pd.DataFrame:
    """
    Format the prompt using content for each row in the dataset

    Parameters:
    return_hf_dataset: bool
        Whether to return a HuggingFace dataset or a pandas dataframe
    remove_other_columns: bool
        If True, remove all other columns except the new column

    Returns:
    Dataset | pd.DataFrame: 
        The dataset/dataframe with the new column containing the formatted prompt
    """
    if return_hf_dataset:
        dataset = Dataset.from_pandas(df)
        dataset = dataset.map(
            lambda x: {new_col_name: append_stopping_characters(
                auto_format_prompt_template(
                    prompt_function,
                    x=x,
                    dfn_dict=dfn_dict,
                    prompt_template=prompt_template
                    ),
                end_char=end_char
                )
            }
        )
        
        if remove_other_columns:
            return dataset.select_columns([new_col_name])
        
        return dataset
    
    else:
        df[new_col_name] = df.apply(
            lambda x: append_stopping_characters(
                auto_format_prompt_template(
                    prompt_function,
                    x=x,
                    dfn_dict=dfn_dict,
                    prompt_template=prompt_template
                ),
                end_char=end_char
            ), axis=1
        )

        return df


def auto_format_prompt_template(func: Callable, x, **kwargs):
    """Automatically format the prompt template for a given function, 
    then fill it out with the given arguments from x if present, else None. 

    Parameters:
    func: Callable
        The function to be called
    x: Dict
        Should be dict-like with keys corresponding to the function's arguments
    kwargs: Dict
        Additional arguments to be passed to the function, should exist in the function's signature

    Returns:
    The output of the func with arguments filled out
    """
    signature = inspect.signature(func)

    arguments = {}

    # Laod arguments with params
    for param in signature.parameters:
        arguments[param] = x.get(param, '')

    # Load arguments with kwargs only if acceted by the function
    for param in kwargs:
        if param in signature.parameters:
            arguments[param] = kwargs[param]

    return func(**arguments)


def apply_model_template_to_prompt(
    model_template: str,
    system_prompt: str,
    user_prompt: str
    ) -> str:
    """Fill out the model template with components from the prompt

    Parameters:
    system_prompt: str
        The prompt to tell the model which role to play
    user_prompt: str
        The user prompt to be used in the prompt
    """
    return model_template.format(
        system_prompt=system_prompt,
        user_prompt=user_prompt
    )


def get_compress_str_in_chat_template(model_name: str) -> str:
    """Get the string to compress in the chat template
    """
    if 'llama-3.1' in model_name.lower():
        return STR_TO_COMPRESS_DICT['llama-3.1']

    return ''


def apply_chat_template(
    tokenizer,
    system_prompt: str,
    user_prompt: str,
    add_generation_prompt: bool = False,
    default_stub = r'^(Cutting Knowledge Date:|Today Date:).*\n?', 
    remove_default_stub: bool = True,
    str_to_compress: str = '', 
    verbose: bool = False
    ) -> str:
    """Apply the chat template via tokenizer to the prompt

    Parameters:
    default_stub: str
        The default stub to be removed from the system prompt
    remove_default_stub: bool
        If true, replace the default stub with blank
    """
    messages = [ 
        {'role': 'system', 'content': system_prompt},
        {'role': 'user', 'content': user_prompt}
        ]
    
    if tokenizer.chat_template is not None: 
        edited_prompt = tokenizer.apply_chat_template(
            messages, 
            tokenize=False, 
            add_generation_prompt=add_generation_prompt, 
            add_special_tokens=False
        )
        
        if remove_default_stub:
            edited_prompt = re.sub(default_stub, '', edited_prompt, flags=re.MULTILINE)

        edited_prompt = edited_prompt.replace(str_to_compress, '')

        return edited_prompt

    if verbose: 
        logger.info(
            ("The tokenizer does not have the apply_chat_template method.", 
            "Returning the user_prompt only as is.")
        )

    return user_prompt


def apply_chat_template_to_dataframe(
    tokenizer: Optional,
    df: pd.DataFrame,
    prompt_var: str,
    system_prompt: str,
    add_generation_prompt: bool = False,
    str_to_compress: str = ''
    ) -> pd.DataFrame:
    """Fill out the chat template with components from the dataframe
    
    For use with non-T5 models
    
    Parameters:
    tokenizer: Tokenizer
        If specified, use the tokenizer to apply the chat template. Otherwise, leave as is.
    system_prompt: str
        The prompt to tell the model which role to play, could be empty
    new_col_name: str
        The name of the new column to store the formatted prompt
    """
    if tokenizer:
        df[prompt_var] = df[prompt_var].apply(
            lambda x: apply_chat_template(
                tokenizer=tokenizer,
                system_prompt=system_prompt, 
                user_prompt=x, 
                add_generation_prompt=add_generation_prompt, 
                str_to_compress=str_to_compress
            )
        )
    else: 
        df['full_prompt'] = df['full_prompt'].apply(
            lambda x: apply_model_template_to_prompt(
                model_template=DEFAULT_MODEL_PROMPT_TEMPLATE,
                system_prompt=system_prompt, 
                user_prompt=x
            )
        )

    return df


def apply_chat_template_to_dataset(
    tokenizer: Optional,
    dataset: Dataset,
    # prompt_function: Callable,
    user_prompt_var: str = 'text',
    system_prompt: str = '',
    new_col_name: str = 'prompt', 
    add_generation_prompt: bool = False,
    default_stub = r'^(Cutting Knowledge Date:|Today Date:).*\n?', 
    remove_default_stub: bool = True, 
    str_to_compress: str = ''
    ) -> Dataset:
    """Fill out the model template with components from the dataset

    For use with non-T5 models

    Parameters:
    tokenizer: Tokenizer
        If specified, use the tokenizer to apply the chat template. Otherwise, leave as is.
    system_prompt: str
        The prompt to tell the model which role to play, could be empty
    new_col_name: str
        The name of the new column to store the formatted prompt
    """ 
    assert new_col_name not in dataset.column_names, \
        f"The dataset already contains the column '{new_col_name}'!"
    assert user_prompt_var in dataset.column_names, \
        f"The dataset does not contain the required column '{user_prompt_var}'!"

    if tokenizer: 
        dts = dataset.map(
            lambda x: { new_col_name :
                    apply_chat_template(
                        tokenizer=tokenizer,
                        system_prompt=system_prompt,
                        user_prompt=x[user_prompt_var],
                        add_generation_prompt=add_generation_prompt,
                        default_stub=default_stub,
                        remove_default_stub=remove_default_stub, 
                        str_to_compress=str_to_compress
                    )
            }
        )
    else:
        dts = dataset.map(
            lambda x: { new_col_name :
                    apply_model_template_to_prompt(
                        model_template=DEFAULT_MODEL_PROMPT_TEMPLATE,
                        system_prompt=system_prompt,
                        user_prompt=x[user_prompt_var]
                    )
            }
        )
   
    return dts


def process_t5_text(
        sample, 
        tokenizer=None,  
        split_target="### Response:", 
        max_length=512, 
        padding='max_length',
        truncation=True, 
        label_pad_token_id:int=-100
    ):
        """
        Process T5 to obtain input_ids
        Params: 
        split_target: str, the string to split the text column into prompt and output
        """
        text = sample['text']
        # Split instruction 
        prompt, output = text.split(split_target)
        prompt += split_target
        # Tokenize data 
        model_inputs = tokenizer(prompt, max_length=max_length, padding=padding, truncation=truncation)  
        labels = tokenizer(output, max_length=max_length, padding=padding, truncation=truncation)  

        # # padding in the loss.
        if padding == "max_length":
            labels["input_ids"] = \
                [ id if id != tokenizer.pad_token_id else label_pad_token_id for id in  labels["input_ids"]]

        model_inputs['labels'] = labels['input_ids']
        return model_inputs


def print_sample_data(dataset, index: int = 0,  task='sft'): 
    """Print a sample of the dataset depending on the task
    """
    assert task in ('sft', 'kto', 'dpo'), "The task should be one of 'sft', 'kto', 'dpo'!"
    if task == 'sft': 
        if 'input_ids' in dataset.column_names: 
            logger.info(f"Sample input_ids (up to 50 tokens):\n{dataset['input_ids'][index][:50]}\n")
            logger.info(f"Sample label_ids:\n{dataset['labels'][index][:50]}\n")
        elif 'text' in dataset.column_names: 
            logger.info(f"Sample formatted prompt:\n{dataset['text'][index]}\n")
    elif task == 'dpo': 
        pass 
    else : pass


if __name__ == '__main__': 

    # TEST THE APPLICATION OF PROMPT TEMPLATE
    # Prompt template
    # model_name = 'llama-3.1'
    # prompt_template = get_model_prompt_template(model_name)
    
    # system_prompt = "This is the system prompt."
    # user_prompt = "This is the user prompt."
    
    # # Append stopping characters
    # end_char = '<END>'
    # prompt = append_stopping_characters(prompt_template, end_char)

    # # model_prompt_components = extract_substrings(prompt_template)
    # # print(model_prompt_components)
    # edited_prompt = apply_model_template_to_prompt(
    #     model_template=prompt_template,
    #     system_prompt=system_prompt,
    #     user_prompt=user_prompt
    # )
    # print(edited_prompt)

    # TEST THE AUTO FORMATTING OF PROMPT TEMPLATE
    x = {
        'post': 'This is a hate post.',
        'prompt': 'This is the edited prompt.',
        'domain': 'hatexplain', 
        'label': 'Hate'
    }

    test_dfn_dict = {
        "hatexplain": {
            "Hate": "language which attacks, demeans, offends, threatens, or insults a group based on race, ethnic origin, religion, disability, gender, age, sexual orientation, or other traits. It is not the presence of certain words that makes the text hate speech, rather you should look the context the word is used in the text.",
            "Offensive": "language that is rude, hurtful, derogatory, obscene or insulting, or to upset or embarrass people.",
            "Normal": "language that is neither Hate speech nor Offensive speech."
        }
    }
    
    # TEST CLS PROMPT TEMPLATE
    # output = auto_format_prompt_template(
    #     format_cls_prompt_template,
    #     x, 
    #     dfn_dict=test_dfn_dict, 
    #     prompt_template=CLS_PROMPT_TEMPLATE
    #     )
    # logger.info(output)

    # TEST DPO PROMPT TEMPLATE
    prompt_function = format_positive_cls_prompt_template
    prompt_function = format_negative_cls_prompt_template

    output = auto_format_prompt_template(
        prompt_function,
        x,
        dfn_dict=test_dfn_dict,
        prompt_template=CLS_PROMPT_TEMPLATE
    )
    logger.info(output)


