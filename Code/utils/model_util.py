"""Functions to assit loading LLMs"""

from typing import Dict, List, Tuple, Union, Optional, Callable
from collections import OrderedDict

import sys
import subprocess

import torch
from  huggingface_hub import login, snapshot_download
from transformers import (
    AutoModelForCausalLM, BitsAndBytesConfig, AutoTokenizer, AutoModelForSeq2SeqLM, 
    Seq2SeqTrainer, DataCollatorForSeq2Seq
)
from peft import AutoPeftModelForCausalLM, AutoPeftModelForSeq2SeqLM,  PeftConfig, LoraConfig, TaskType
from trl import SFTTrainer

from Code.utils.helpers import (
    setup_logger, load_json, file_exist_in_path, concat_path
)
logger = setup_logger("MODEL_UTIL")

############################################ BASIC HELPERS  #######################################
def get_openai_models():
    openai_model_list = ['gpt-4-0613', 'gpt-4', 'gpt-3.5-turbo', 'gpt-4-0314',
    'gpt-5-nano', 'gpt-5', 'gpt-5-mini-2025-08-07', 'gpt-5-mini', 
    'gpt-5-nano-2025-08-07', 'davinci-002', 'babbage-002', 
    'gpt-3.5-turbo-instruct', 'gpt-3.5-turbo-instruct-0914', 'dall-e-3', 'dall-e-2', 
    'gpt-4-1106-preview', 'gpt-3.5-turbo-1106', 'tts-1-hd', 'tts-1-1106', 
    'tts-1-hd-1106', 'text-embedding-3-small', 'text-embedding-3-large', 
    'gpt-4-0125-preview', 'gpt-4-turbo-preview', 'gpt-3.5-turbo-0125', 
    'gpt-4-turbo', 'gpt-4-turbo-2024-04-09', 'gpt-4o', 'gpt-4o-2024-05-13', 
    'gpt-4o-mini-2024-07-18', 'gpt-4o-mini', 'gpt-4o-2024-08-06', 'chatgpt-4o-latest',
    'o1-mini-2024-09-12', 'o1-mini', 'gpt-4o-realtime-preview-2024-10-01', 
    'gpt-4o-audio-preview-2024-10-01', 'gpt-4o-audio-preview', 'gpt-4o-realtime-preview', 
    'omni-moderation-latest', 'omni-moderation-2024-09-26', 'gpt-4o-realtime-preview-2024-12-17', 
    'gpt-4o-audio-preview-2024-12-17', 'gpt-4o-mini-realtime-preview-2024-12-17', 
    'gpt-4o-mini-audio-preview-2024-12-17', 'o1-2024-12-17', 'o1', 
    'gpt-4o-mini-realtime-preview', 'gpt-4o-mini-audio-preview', 
    'computer-use-preview', 'o3-mini', 'o3-mini-2025-01-31', 'gpt-4o-2024-11-20', 
    'computer-use-preview-2025-03-11', 'gpt-4o-search-preview-2025-03-11', 
    'gpt-4o-search-preview', 'gpt-4o-mini-search-preview-2025-03-11', 'gpt-4o-mini-search-preview', 
    'gpt-4o-transcribe', 'gpt-4o-mini-transcribe', 'o1-pro-2025-03-19', 'o1-pro', 
    'gpt-4o-mini-tts', 'o3-2025-04-16', 'o4-mini-2025-04-16', 'o3', 'o4-mini', 
    'gpt-4.1-2025-04-14', 'gpt-4.1', 'gpt-4.1-mini-2025-04-14', 'gpt-4.1-mini', 
    'gpt-4.1-nano-2025-04-14', 'gpt-4.1-nano', 'gpt-image-1', 'codex-mini-latest', 
    'o3-pro', 'gpt-4o-realtime-preview-2025-06-03', 'gpt-4o-audio-preview-2025-06-03', 
    'o3-pro-2025-06-10', 'o4-mini-deep-research', 'o3-deep-research', 'o3-deep-research-2025-06-26', 
    'o4-mini-deep-research-2025-06-26', 'gpt-5-chat-latest', 'gpt-5-2025-08-07', 
    'gpt-3.5-turbo-16k', 'tts-1', 'whisper-1', 'text-embedding-ada-002'] 

    return openai_model_list


def is_openai_model(model_name: str) -> bool: 
    """
    Check if the model name corresponds to an OpenAI model.
    """
    openai_model_list = get_openai_models()

    if model_name.lower() in openai_model_list:
        return True
    
    return False


def check_if_peft_model(model_name_or_path: str) -> bool:
    """
    Check if the model is a PEFT model.

    Args:
        model_name_or_path (`str`):
            Model id to check, can be local or on the Hugging Face Hub.

    Returns:
        `bool`: True if the model is a PEFT model, False otherwise.
    """
    is_peft_model = True
    try:
        PeftConfig.from_pretrained(model_name_or_path)
    except Exception:
        # allow broad exceptions so that this works even if new exceptions are added on HF Hub side
        is_peft_model = False

    return is_peft_model


############################################ MODEL HELPERS ########################################
def gpu_memory_stats():
    """Print out the memory stats of the GPU"""
    logger.info("----------------- Memory Stats -----------------")
    logger.info(f"Allocated GPU memory: {torch.cuda.memory_allocated() / 1024**3:.2f} GB")
    logger.info(f"Reserved GPU memory: {torch.cuda.memory_reserved() / 1024**3:.2f} GB")


def print_trainable_parameters(model):
    """
    Prints the number of trainable parameters in the model.
    """
    trainable_params = 0
    all_param = 0
    for _, param in model.named_parameters():
        all_param += param.numel()
        if param.requires_grad:
            trainable_params += param.numel()

    logger.info(
        f"\nTrainable params: {trainable_params:,}\n"
        f"All params: {all_param:,}\n"
        f"Trainable%: {100 * trainable_params / all_param:.2f}"
    )


def getBitsandBytesConfig(
    quantize_bit: int | None = 4, 
    bnb_4bit_use_double_quant: bool = False, 
    bnb_4bit_compute_dtype: torch.dtype = torch.float16
    ) -> BitsAndBytesConfig :
    """Construct the BitsAndBytes configuration model
    """
    if quantize_bit == 4:
        logger.info("Quantization set to 4-bit")
        return BitsAndBytesConfig(load_in_4bit=True,
                                  bnb_4bit_compute_dtype=bnb_4bit_compute_dtype,
                                  bnb_4bit_use_double_quant=bnb_4bit_use_double_quant
                                  )
    elif quantize_bit == 8: 
        logger.info("Quantization set to 8-bit")
        return BitsAndBytesConfig(load_in_8bit=True)
    else: 
        logger.warning(f"Quantization passed in : {quantize_bit} not supported."
                        "Quantization set to None!")
        return None


def extract_lora_from_adapter_config(
        filepath: str, 
        filename: str = 'adapter_config.json'
    ) -> dict | None: 
    """Extract the LORA config from the adapter_config file
    """
    if not file_exist_in_path(filepath, filename): 
        logger.warning(f"Adapter config file not found in {filepath}")
        return None
    
    adapter_config = load_json(concat_path(filepath, filename))
    
    # Extract lora attributes
    lora_config = {}
    if adapter_config.get('peft_type', None) == 'lora':
        lora_config['r'] = adapter_config.get('r', None)
        lora_config['lora_dropout'] = adapter_config.get('lora_alpha', None)
        lora_config['lora_dropout'] = adapter_config.get('lora_dropout', None)
        lora_config['target_modules'] = adapter_config.get('target_modules', None)
    
    lora_config = {k: v for k, v in lora_config.items() if v is not None}
    
    return lora_config


def get_lllm_load_function(model_path: str, is_peft_model: bool = False) -> Callable:
    """Get the load function for the model

    Returns: 
    Callable: 
        The load function for the model
    """
    if 't5' in model_path.lower():
        if is_peft_model:
            return AutoPeftModelForSeq2SeqLM.from_pretrained
        return AutoModelForSeq2SeqLM.from_pretrained
    else:
        if is_peft_model:
            return AutoPeftModelForCausalLM.from_pretrained
        return AutoModelForCausalLM.from_pretrained


def is_flash_attn_available(model_path: str) -> bool:
    """Check if the FLASH attention is available for the model
    """
    if 't5' in model_path.lower():
        return False
    return True


def load_llm(
    model_path: str, 
    cache_dir: str | None = None ,  
    is_trainable: bool = True, 
    device_map: Dict[str, str] | None = 'auto', 
    quantize_bit: int | None = 4, 
    torch_dtype: torch.dtype = torch.float16, 
    attention: str | None = "flash_attention_2"
    ) -> AutoModelForCausalLM: 
    """Load a HF model for cache/HF repo or a PEFT/Lora model from memory
    """
    quantize_config = getBitsandBytesConfig(quantize_bit,
                                            bnb_4bit_use_double_quant=False
                                            )

    is_peft_model = check_if_peft_model(model_path)
    load_function = get_lllm_load_function(model_path, is_peft_model)
    print(f"Load function: {load_function}")
    attention = attention if is_flash_attn_available(model_path) else None

    if is_peft_model:
        logger.info(f"Loading PEFT model from {model_path}")
        logger.info(f"Setting is_trainable to {is_trainable}")
        model = load_function(
            model_path,
            is_trainable=is_trainable, 
            device_map=device_map,
            torch_dtype=torch_dtype, 
            attn_implementation=attention
            )
    else:
        logger.info(f"Loading non-PEFT model from {model_path}")
        model = load_function(
            model_path,
            cache_dir=cache_dir,
            device_map=device_map,
            quantization_config=quantize_config, 
            torch_dtype=torch_dtype, 
            attn_implementation=attention
            )
    
    return model


def load_tokenizer(first_path, *optional_paths, padding_side: str = "right") -> AutoTokenizer:
    """Attempts to load a tokenizer from the first path and optional additional paths.

    Parameters:
        first_path (str): The first path, which is required.
        *optional_paths (str): Additional paths, which are optional.

    Returns:
        tokenizer: The first successfully loaded tokenizer.
    """
    paths = (first_path,) + optional_paths  # Combine first_path with optional paths
    for path in paths:
        try:
            tokenizer = AutoTokenizer.from_pretrained(path, padding_side=padding_side)
            logger.info(f"Successfully loaded tokenizer from: {path} with padding_side: {padding_side}")
            return tokenizer
        except Exception as e:
            logger.warning(f"Failed to load tokenizer from: {path}")
    
    logger.warning("No tokenizer loaded succesfully from the paths. Return None")
    return None


def load_lora_config(file_path: str, file_name: str, index: str, model_name: str): 
    """Load the LORA config from the file
    """
    if not file_exist_in_path(file_path, file_name): 
        logger.warning(f"LORA config file not found in {file_path}")
        return None
    
    lora_dict = load_json(concat_path(file_path, file_name))[index]
    lora_dict = adapt_lora_target_modules_to_model(lora_dict, model_name)
    lora_config = LoraConfig(**lora_dict)
    
    return lora_config


def adapt_lora_target_modules_to_model(config: dict, model_name: str) -> dict: 
    """Change the list of lora config to the right counterparts

    Ex: T5 has different naming convention than Llama, which is the default.
    """
    t5_convert = {
        "q_proj" : "q", 
        "v_proj" : "v",
        "k_proj" : "k",
    }

    if 'target_modules' in config:
       # Only modify if the target_modules are specified
       if config['target_modules'] != 'all-linear': 
           if 't5' in model_name.lower():
               config['target_modules'] = [t5_convert.get(m, m) for m in config['target_modules']]

    # T5 task type is SEQ_TO_SEQ
    if 't5' in model_name.lower():
        config['task_type'] = TaskType.SEQ_2_SEQ_LM
    else: 
        config['task_type'] = TaskType.CAUSAL_LM

    return config


def get_model_short_name(model_name: str) -> str: 
    """Get the short name of the model
    """
    model_name = model_name.lower()

    # make sure the short names are in lower case
    if 'llama-3.1-8b-instruct' in model_name: 
        return 'llama-3.1-8b-instruct'
    elif 'llama-3-8b' in model_name: 
        return 'llama-3-8b'
    elif 'cot-t5-3b' in model_name: 
        return 'cot-t5-3b'
    
    return model_name


def get_checkpoint_name(
    model_name: str, 
    data_name: str,
    **kwargs: Dict[str, Union[int, str, None]]
    ) -> str: 
    """Get the checkpoint name for the model
    """
    all_comp = OrderedDict()
    model_name = model_name.replace('_', '-')
    data_name = data_name.replace('_', '-')

     # Add the rest of the kwargs
    for k, v in kwargs.items():
        # Filter out None or empty values
        if v is not None and v != '':  
            all_comp[k] = v

    # Concatenate all the components
    final_name = '_'.join([f"{k}-{v}".replace('_', '-') for k, v in all_comp.items()])
    final_name = '_'.join(c for c in [model_name, data_name, final_name] if c )

    return final_name


def get_data_collator(model, tokenizer) -> Optional[DataCollatorForSeq2Seq]: 
    """Get the data collator for the model T5

    Other decoder-only does not appear to need a data collator
    """
    if 't5' in model.name_or_path.lower():
        return DataCollatorForSeq2Seq(
            tokenizer=tokenizer, 
            model=model, 
            label_pad_token_id=-100)
    
    return None


############################################# MODEL COMPARISON ########################################``
def compare_model_checkpoints(model1, model2, spec_key:str='') -> Dict[str, float]:
    """
    Compare the state_dict of two models by calculating the norm of their 
    differences for each layer.
    
    Parameters:
    model1: 
    The first PyTorch model.
    model2: 
    The second PyTorch model.

    Returns:
    Dict[str, float]:
        A dictionary with components and the norm of their differences.
    """
    # Get the state dictionaries (weights) of the two models
    state_dict1 = model1.state_dict()
    state_dict2 = model2.state_dict()

    if spec_key: 
        logger.info(f"Comparing only layers with key: {spec_key}")
        state_dict1 = {k:v for k, v in state_dict1.items() if spec_key in k}
        state_dict2 = {k:v for k, v in state_dict2.items() if spec_key in k}

    # Dictionary to store the norm of differences for each layer
    norm_diff_dict = {}

    # Iterate over each parameter tensor in the state dictionaries
    for key in state_dict1.keys():
        # Calculate the difference between corresponding parameters
        param_diff = state_dict1[key] - state_dict2[key]

        # Calculate the norm of the difference
        layer_norm = torch.norm(param_diff).item()

        # Store the norm difference for this layer in the dictionary
        norm_diff_dict[key] = layer_norm

    return norm_diff_dict


def analyze_norm_differences(norm_diff_dict: dict) -> Dict[str, float]:
    """
    Analyze the norm differences by calculating the min, max, and average norms.
    
    Parameters: 
    norm_diff_dict: Dict[str, float]
        A dictionary with the norm differences for each layer.
    
    Returns:
        A dictionary with the min, max, and average norm values.
    """
    norms = list(norm_diff_dict.values())

    # Calculate the min, max, and average of the norm differences
    min_norm = min(norms)
    max_norm = max(norms)
    avg_norm = sum(norms) / len(norms)

    # Return the results as a dictionary
    return {
        'min_norm': min_norm,
        'max_norm': max_norm,
        'average_norm': avg_norm
    }


def get_trainer(model_name: str) -> Union[SFTTrainer, Seq2SeqTrainer]:
    """Get the  appropriate trainer for the model
    """
    if 't5' in model_name.lower():
        return Seq2SeqTrainer
    else:
        return SFTTrainer
    
 
########################################## SUBPROCESS FUNCTION ######################################
def run_subprocess_real_time(command_args):
    """
    Run a subprocess command and print its output in real-time.

    Args:
    - command_args (list): A list of arguments to pass to the subprocess command.

    Returns:
    - None
    """
    with subprocess.Popen(command_args, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) as proc:
        # Print the stdout in real-time
        for line in proc.stdout:
            print(line, end="")

        # Check if there are errors by printing stderr in real-time
        stderr_output = []
        for line in proc.stderr:
            print(line, end="")  # Print stderr in real-time
            # Store the stderr lines for later check
            stderr_output.append(line)

        # Wait for the process to finish and check return code
        proc.wait()
        if proc.returncode != 0:
            # If the return code is non-zero, handle the error
            print(
                f"\nError: Subprocess exited with return code {proc.returncode}")
            print(f"Error details:\n{''.join(stderr_output)}")
            sys.exit(proc.returncode)
            
    
if __name__ == '__main__':
    import os
    os.environ.setdefault("HF_HOME", os.path.expanduser("~/.cache/huggingface"))

    # # Load the Hugging Face login token
    logger.info("Starting code!")

    try:
        hf_token = os.environ.get("HF_TOKEN")
        if hf_token:
            login(token=hf_token)
            logger.info("Huggingface login successful")
        else:
            logger.info("No HF_TOKEN set, skipping login")
    except:
        logger.warning("!!! Some ERRORS with HUGGINGFACE LOGIN !!!")

    # model_dir = "meta-llama/Meta-Llama-3.1-8B-Instruct"
    # model_dir = "kaist-ai/CoT-T5-3B"
    # model_dir = "google/gemma-2-9b-it"
    # model_dir   = "mistralai/Mistral-7B-Instruct-v0.3"
    # model_dir = "deepseek-ai/deepseek-llm-7b-chat"
    # model_dir = "meta-llama/Llama-3.2-3B-Instruct"
    model_dir = "Qwen/Qwen2.5-32B-Instruct-AWQ"

    cache_dir =  "# UPDATE: set your model path here -> "
    # model = load_llm(model_dir, quantize_bit=None, attention=None)

    ## LOAD SAVED MODEL 
    # model_path = "# UPDATE: set your model path here -> kaist-ai/CoT-T5-3B"
    # model = load_llm(model_path, quantize_bit=4)

    save_path = f'{cache_dir}/{model_dir}'
    # model.save_pretrained(save_path)

    # USE SNAPSHOT DOWNLOAD TO ENSURE THE MODEL IS FULLY DOWNLOADED
    model_path = snapshot_download(
        repo_id=model_dir, 
        local_dir=save_path,
        local_dir_use_symlinks=False
    )

    # tokenizer = AutoTokenizer.from_pretrained(model_dir)
    # tokenizer.save_pretrained(save_path)
    
    logger.info("Model loaded successfully!")

    # get_checkpoint_name(
    # 'lama-3.1-8b-instruct',
    # 'data', 
    #  sft_index=100, 
    #  dpo_index=0, 
    #  kto_index=0, 
    #  )

