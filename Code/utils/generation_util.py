"Utility functions to control model inference and geenration" 

import re
import inspect
from typing import List, Dict, Callable

import torch
from transformers import pipeline
from transformers import StoppingCriteria, StoppingCriteriaList
from transformers import GenerationConfig
from transformers import AutoTokenizer

from Code.utils.model_util import load_llm, gpu_memory_stats
from Code.utils.prompt_util import apply_chat_template
from Code.utils.helpers import setup_logger
logger = setup_logger("GENERATION_UTIL")

###################################################################################################
#                                       STOPPING CRITERIA                                         #
###################################################################################################
class EOGStoppingCriteriaSub(StoppingCriteria):
    """
    Craete stopping criteria for end of generation when certain stop words/phrases are generated.
    """

    def __init__(self, stops=[], tokenizer=None, encounters=1, device='cpu', verbose=False):
        assert tokenizer is not None, "tokenizer is NOT passed in !"
        super().__init__()
        if len(stops) == 0:
            print("WARNING: No values passed in Stopping Criteria")

        self.device = device
        self.stops = [stop.to(self.device) for stop in stops]
        self.verbose = verbose
        self.tokenizer = tokenizer
        if verbose:
            print(f"self.stops are {self.stops}")

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor):
        input_tokens = input_ids[0].to(self.device)
        for stop in self.stops:
            # account for an extra token to check
            num_token_to_check = len(
                stop) + 1 if len(list(stop.shape)) != 0 else 2
            actual_ending_tokens = input_ids[0][-num_token_to_check:]
            # print(f"actual_ending_tokens {actual_ending_tokens}\nDecodedto:{tokenizer.decode(actual_ending_tokens)}")

            stop_phrase = self.tokenizer.decode(stop).lower()
            ending_phrase = self.tokenizer.decode(actual_ending_tokens).lower()
            if self.verbose:
                print(f"current ending phrase : {ending_phrase}")

            if ending_phrase.endswith(stop_phrase):
                if self.verbose:
                    print("Found stop phrase")
                return True
        return False


###################################################################################################
#                                             TEXT GENERATION                                     #
###################################################################################################
def get_stopword_token_ids(stop_words: List[str], tokenizer: object) -> List:
    """Get the token ids of the stop words
    
    Parameters: 
    stop_words: List[str]
        List of stop words. Ex: ['<END>', '<END>\n']
    tokenizer: object
        HF Tokenizer object
    """
    stop_word_ids = []
    for stop_word in stop_words: 
        stop_word_id = tokenizer(stop_word, return_tensors='pt', add_special_tokens=False)
        stop_word_id = stop_word_id['input_ids'].squeeze()
        stop_word_ids.append(stop_word_id)

    return stop_word_ids


def extract_substring_from_markers(s: str, markers: List[str] | str , inclusive: bool = False) -> str:
    """Extract a substring from a string starting from the marker

    Parameters:
    inclusive: bool
        Whether to include the marker in the returned substring
    """
    if isinstance(markers, str):
        markers = [markers]

    for marker in markers:
        marker_index = s.find(marker)
        if marker_index != -1:
            if inclusive:
                # Include the marker in the returned substring
                return s[marker_index:]
            else:
                # Exclude the marker and return the part after the marker
                return s[marker_index + len(marker):]
    return s


def extract_explanation(text):
    match = re.search(r'EXPLANATION:\s*(.*?)\s*LABEL:', text, re.DOTALL)

    return match.group(1).strip() if match else text


def sequential_generate(
    model, 
    tokenizer, 
    generation_config: dict, 
    texts: list,      
    tokenizer_args = {},
    stopping_criteria = None,
    num_return_sequences = 1, 
    skip_original_text: bool = True,
    verbose = False) -> List:
    """ 
    Gnereate text using the model's generate function isntead of pipeline item-by-item

    Params
    generation_cofig: dictionary of configurations to be used
    texts: list of strings that include the FILLED OUT prompt template
    skip_original_text: bool
        whether to skip the original text in the output
    """
    device = model.device

    outputs = []
    for id, text in enumerate(texts):
        inputs = tokenizer(
            text, 
            return_tensors="pt",
            **tokenizer_args).to(device)
        
        input_length = inputs['input_ids'].shape[1]
        print("input_length", input_length)
        # print(inputs['input_ids'])
        output = model.generate(**inputs,
                                generation_config=GenerationConfig(
                                    **generation_config),
                                tokenizer=tokenizer,
                                stopping_criteria=stopping_criteria,
                                num_return_sequences=num_return_sequences,
                                eos_token_id=tokenizer.eos_token_id,
                                bos_token_id=tokenizer.bos_token_id,
                                pad_token_id=tokenizer.pad_token_id,
                                )

        # remove prompt text
        if skip_original_text:
            output = tokenizer.decode(output[0][input_length:], skip_special_tokens=True)
        else: 
            output = tokenizer.decode(output[0], skip_special_tokens=True)
        

        if verbose:
            print(f"Generated Output: {output}")

        outputs.append([output])  

    logger.info(f"Finish inferencing for {len(outputs)} samples!")
    return outputs


def batch_generate(
    model, 
    tokenizer, 
    generation_config: Dict[str, str],
    texts: List[str],      
    tokenizer_args = {},
    stopping_criteria = None,
    num_return_sequences = 1, 
    verbose: bool = True) -> List:
    """ 
    Gnereate text using the model's generate function isntead of pipeline in batches

    Params
    generation_cofig: dictionary of configurations to be used
    texts: list of strings that include the FILLED OUT prompt template
    """
    device = model.device
    torch.cuda.empty_cache()

    inputs = tokenizer(texts, return_tensors="pt", **tokenizer_args).to(device)
    outputs = model.generate(**inputs,
        tokenizer=tokenizer,
        generation_config=GenerationConfig(**generation_config),
        stopping_criteria=stopping_criteria,
        num_return_sequences=num_return_sequences,
        eos_token_id=tokenizer.eos_token_id,
        bos_token_id=tokenizer.bos_token_id,
        pad_token_id=tokenizer.pad_token_id,
    )

    outputs.to("cpu")
    outputs = tokenizer.batch_decode(outputs, skip_special_tokens=True)
    if verbose: 
        logger.info(f"Finish inferencing for {len(texts)} samples!")

    return outputs


def get_pipeline(model, tokenizer, num_return_sequences: int = 1, dtype=torch.float16) -> object:
    """Return a HF pipeline object for text generation"""
    generator = pipeline(
        "text-generation",
        model=model,
        torch_dtype=dtype,
        device_map="auto",
        tokenizer=tokenizer,
        return_full_text=False,
        num_return_sequences=num_return_sequences
    )

    return generator


def apply_in_batch(
        lst: List,
        batch_size: int, 
        func: Callable, 
        func_args: Dict, 
        batch_var: str, 
        show_gpu_memory: bool = False
    ) -> List:
    """Apply a function to a list in batches to avoid memory issues

    Parameters: 
    batch_var: str
        The name of the variable to be passed to the function that holds the batch
    """
    result = []

    func_params = inspect.signature(func).parameters
    assert batch_var in func_params, f"{batch_var} is not in the function's parameters!"

    # Process the list in batches
    for i in range(0, len(lst), batch_size):
        batch_id = i // batch_size
        batch = lst[i:i + batch_size]
        func_args[batch_var] = batch

        # Apply the function on the current batch with the provided arguments
        try: 
            output = func(**func_args)
            result.extend(output)

            if show_gpu_memory:
                gpu_memory_stats()
        except Exception as e:
            raise Exception(f"Error occurred at row {i} at batch {batch_id}") from e

    return result
    

###################################################################################################
#                                             GENERATOR CLASS                                     #
###################################################################################################
class Generator(): 
    def __init__(self, model, tokenizer, device='cuda:0'):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device

    def generate(self):
        pass


class HFGenerator(Generator):
    def __init__(self, model, tokenizer, device='cuda:0'):
        super().__init__(model, tokenizer, device)

    def generate(
        self, 
        texts: List[str], 
        generation_config: Dict[str, str], 
        tokenizer_args: Dict[str, str] = {}, 
        stopping_criteria = None, 
        num_return_sequences: int = 1, 
        verbose = False):

        return sequential_generate(
            self.model, 
            self.tokenizer, 
            generation_config, 
            texts, 
            tokenizer_args=tokenizer_args, 
            device=self.device, 
            stopping_criteria=stopping_criteria,
            num_return_sequences=num_return_sequences, 
            verbose=verbose
        )
    

###################################################################################################
#                                          JUDGE TEMPLATE                                         #
###################################################################################################
def remove_characters_between_markers(text: str, start_marker: str = '\n', end_marker : str = ''):
    """Remove extra characters between start and end markers in the text
    """
    pattern = re.escape(start_marker) + r'[^\n]*' + re.escape(end_marker)
    # Replace the matched substring with start_marker followed by the end_marker
    corrected_text = re.sub(pattern, f'{start_marker}{end_marker}', text)

    return corrected_text


def check_no_extra_after_marker(text: str, marker: str) -> bool:
    """
    Check if the text after the marker is either 'EXP_A' or 'EXP_B' followed by optional spaces, 
    with no additional characters.
    """
    # Build a regex to match the pattern: marker followed by
    # 'EXP_A' or 'EXP_B' and optional spaces
    pattern = re.escape(marker) + r'\s*(EXP_A|EXP_B)\s*$'
    
    # Use re.search to check if the text matches the pattern
    if re.search(pattern, text):
        return True
    else:
        return False
    

def check_all_substrings_in_text(text: str, substrings: List[str]) -> bool:
    """
    Check if all substrings from the list are present in the text.
    Returns False if any substring is missing, True if all are found.
    """
    for substring in substrings:
        if substring not in text:
            return False
    return True


###################################################################################################
#                                          EXPLANATION HELPERS                                    #
###################################################################################################
def check_pattern_in_string(s: str, pattern: str, ignore_case: bool = True) -> bool:
    """Check if a pattern is present in a string.
    
    Parameters:
    s (str): 
        The string to check for the pattern.
    ignore_case (bool):
        Whether to ignore the case of the pattern. Default is True (NOT case-sensitive).
    """
    if ignore_case:
        return re.search(pattern, s, re.IGNORECASE) is not None

    return re.search(pattern, s) is not None


def check_component_in_string(s: str, patterns: List[str] | str ) -> Dict[str, bool]:
    """Check if a component is present in a string based on the provided keyword arguments.
    
    Parameters:
    s (str): 
        The string to check for the presence of a component.
    patterns (List[str] | str):
        A list of components to check for in the string. 
    
    Returns:
        Dict[str, bool]: A dictionary of components and their presence in the string.
    """
    if isinstance(patterns, str):
        patterns = [patterns] 

    pattern_result = {pattern: check_pattern_in_string(s, pattern, True) for pattern in patterns}
    # print(pattern_result)
    return pattern_result


def validate_explanation_format(s: str, label_space: List[str] |  None) -> bool:
    """Check if the explanation format is correct in the given string.
    
    The format must have:
    1. Exactly one "EXPLANATION:" at start and one "LABEL:" block (case sensitive)
    2. Non-empty text between blocks
    3. If label_space provided, exactly one case-insensitive label from it after "LABEL:"
    
    Parameters:
    s (str): 
        The string to check for the explanation format.
    label_space (List[str], optional):
        List of valid labels to check against
    
    Returns:
        bool: True if the explanation format is correct, False otherwise.
    """
    if not s: 
        return False

    # Check for exactly one occurrence of each block
    exp_count = s.count('EXPLANATION:')
    label_count = s.count('LABEL:')
    if exp_count != 1 or label_count != 1:
        # print(f"exp_count: {exp_count}, label_count: {label_count}")
        return False
    
    # Check if EXPLANATION: is at the start and LABEL: comes after
    exp_pos = s.find('EXPLANATION:')
    label_pos = s.find('LABEL:')
    if exp_pos != 0 or label_pos <= exp_pos:
        # print(f"exp_pos: {exp_pos}, label_pos: {label_pos}")
        return False
        
    # Check if there's non-empty text between blocks
    exp_text = s[len('EXPLANATION:'):label_pos].strip()
    if not exp_text:
        # print(f"exp_text: {exp_text}")
        return False
        
    # If label_space provided, validate the label
    if label_space:
        # Extract text after LABEL: until next whitespace or end
        remaining_text = s[label_pos + len('LABEL:'):].strip()
        
        # Create pattern to match entire text after LABEL:
        label_pattern = '|'.join(map(re.escape, label_space))
        match = re.match(f'^\\s*({label_pattern})\\s*$', remaining_text, re.IGNORECASE)
        
        if not match:
            return False
            
    return True



def reformat_explanation(text: str, label_space: List[str] = None) -> str:
    """Reformat the explanation text to the correct format.

    The correct format should include both 'EXPLANATION:' and 'LABEL:' blocks. Case sensitive.

    Parameters:
    text (str): 
        The explanation text to reformat.
    label_space (List[str]): 
        List of labels to truncate after, if matched after the label block.
        
    Returns:
        str: Reformatted explanation text.
    """
    s = text

    # If the explanation format is already correct, return as is
    if validate_explanation_format(s, label_space):
        return s.strip()

    asst_pattern = r'assistant\s*\n*\s*'
    # exp_pattern = r'EXPLANATION\s*:\s*(.s+)'
    exp_pattern = r'EXPLANATION\s*:\s*(.+)'  # Fixed pattern
    label_pattern = r'LABEL\s*:\s*(.+?)(?=\n|$)'  # Non-greedy match until newline or end

    # Remove "assistant" even if "EXPLANATION" is missing
    s = re.sub(asst_pattern, '', s, flags=re.IGNORECASE, count=1)

    # Format "EXPLANATION:" while keeping the explanation text if present
    if re.search(exp_pattern, s, re.IGNORECASE):
        s = re.sub(exp_pattern, r'EXPLANATION: \1', s, flags=re.IGNORECASE, count=1)
    else:
        # If "EXPLANATION" is missing, add it after "assistant" removal
        s = f"EXPLANATION: {s.strip()}"

    # Format "LABEL:" while keeping the label text
    if re.search(label_pattern, s, re.IGNORECASE):
        s = re.sub(label_pattern, r'LABEL: \1', s, flags=re.IGNORECASE, count=1)

    # Additional truncation based on label_space
    if label_space:
        # Find first occurrence of "LABEL:"
        label_match = re.search(r'LABEL\s*:', s, re.IGNORECASE)
        if label_match:
            label_pos = label_match.end()
            remaining_text = s[label_pos:]
            
            # Find the first label occurrence after LABEL:
            first_label = None
            first_pos = float('inf')
            
            for label in label_space:
                # Case insensitive search
                pos = remaining_text.lower().find(label.lower())
                if pos != -1 and pos < first_pos:
                    first_pos = pos
                    first_label = label
            
            if first_label:
                # Truncate right after the first label
                label_end = label_pos + first_pos + len(first_label)
                s = s[:label_end].strip()

    return s.strip()

if __name__ == '__main__':
    from time import time
    # TEST THE INFERENCE USING A MODEL
    # model_path = "./Model/checkpoints/cls/llama-3.1-8b-instruct/hatecot-train_n-sample-5000_lora-0_sft-100"
    model_path = "./Model/checkpoints/cls/cot-t5-3b/cot-t5-3b_hatecot-train_n-sample-200_lora-0_sft-100"
    torch.cuda.empty_cache()
    model = load_llm(
        model_path, 
        quantize_bit=4, 
        cache_dir='', 
        is_trainable=False
        )
    model.to('cuda:0')

    tokenizer = AutoTokenizer.from_pretrained(model_path)

    prompt = \
"""### Instruction:
By considering their corresponding Definitions, label the following post with only one of these categories: Hate Speech, Not Hate Speech.
Provide a brief paragaraph to explain step-by-step why the post should be classified with the provided Label based on the given Definitions.
If this post targets a group or entity relevant to the definiton of the specified Label, explain who this target is/are and how that justifies the chosen Label.
Provide your message in the following format:
EXPLANATION: [text]
LABEL: [text]
### Definitions:
Hate Speech : Bias-motivated, hostile and malicious language targeted at a person/group because of their actual or perceived innate characteristics, such as race, religion, ethnicity, nationality, gender, sexual orientation, gender identity, and disability.
Not Hate Speech : Language that is not bias-motivated, hostile or malicious that targets a person/group because of their actual or perceived innate characteristics, such as race, religion, ethnicity, nationality, gender, sexual orientation, gender identity, and disability.
### Post:
Women should tell the truth. Like the sex got boring, he doesnt listen, lowt attraction and all those things but they can't because men are over emotional and get violent when they get mad. So take the kind lies and suck it.
### Response:
"""

    prompt = apply_chat_template(tokenizer, '', prompt)
    logger.info(prompt) 

    prompts = [prompt] * 2
    stop_strings = ['<END>', '<END>\n', '\n\n\n']
    generation_config = {'max_new_tokens': 256, 'stop_strings':stop_strings, 'do_sample':False}

    stop_word_ids = get_stopword_token_ids(stop_strings, tokenizer)
    stopping_criteria = StoppingCriteriaList([EOGStoppingCriteriaSub(stops=stop_word_ids,
                                                                    tokenizer=tokenizer, 
                                                                    verbose=False)])
    # METHOD 1
    # start = time()
    # outputs = batch_generate(model, tokenizer,
    #     generation_config, prompts, 
    #     stopping_criteria=None) 
    # end = time()

    # outputs = [extract_substring_from_markers(output, ['### Response:'] ) for output in outputs]
    # logger.info(outputs[0])

    # METHOD 2 
    start = time()
    batch_generate_args = {'model': model, 'tokenizer': tokenizer, 'generation_config': generation_config}
    outputs = apply_in_batch(prompts, 10, batch_generate, batch_generate_args, 'texts')
    end = time()
    logger.info(f"Sample output pre-marker:\n{outputs[-1]}")


    outputs = [extract_substring_from_markers(output, ['### Response:'] ) for output in outputs]
    logger.info(f"Sample output post-marker:\n{outputs[-1]}")
    logger.info(f"Time taken: {end - start:.2f} seconds")

    # extract_substring_args= {s}
    # apply_in_batch(prompts, 10, batch_generate, {'model': model, 'tokenizer': tokenizer, 'generation_config': generation_config, 'stopping_criteria': stopping_criteria})