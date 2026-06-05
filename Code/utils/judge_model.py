"""Class of judge model to evaluate rubrics for GRPOS"""
import asyncio
from Code.utils.vllm_client import VLLMClient
from Code.utils.prompt_util import standardize_generation_params
from Code.utils.model_util import is_openai_model

class JudgeModel:
    def __init__(
        self,
        model_name: str,
        base_url: str,
        api_key: str = 'not-needed',
        lora_name: str = None,
        async_mode: bool = False,
        generation_kwargs: dict = {},
        **vllm_client_kwargs
    ):
        """
        Initialize the JudgeModel with vLLM client settings.

        Params:
        -------
        model_name: str - Name of the model to use.
        base_url: str - Base URL for the vLLM server.
        api_key: str - API key for the vLLM server (default is 'not-needed').
        lora_name: str - Name of the LoRA model to use (NOT the path. Default to None)
        async_mode: bool - If True, use async methods for API calls (default is False).
        generation_kwargs: dict - Additional parameters for text generation.
        """
        self.async_mode = async_mode
        self.generation_kwargs = standardize_generation_params(generation_kwargs, model_name)
        self.lora_name = lora_name
        self.client = VLLMClient(
            api_key=api_key,
            base_url=base_url,
            model_name=model_name,
            lora_name=lora_name,
            **vllm_client_kwargs
        )

    def raw_complete(self, messages: list[dict]) -> str:
        """
        Return the raw text completion.
        """
        if self.async_mode:
            return asyncio.run(self.client.chat_completion_async(messages, generation_kwargs=self.generation_kwargs))

        return self.client.chat_completion(messages, generation_kwargs=self.generation_kwargs)

    def batch_complete(self, batch_messages: list[list[dict]]) -> list[str]:
        """
        Return a list of raw text completions for a batch of messages.
        """
        if self.async_mode:
            return asyncio.run(self.client.batch_chat_async(batch_messages, generation_kwargs=self.generation_kwargs))
        
        return self.client.batch_chat(batch_messages, generation_kwargs=self.generation_kwargs)
    
    def score_introspection(self, introspection: str, rubric_prompt: str) -> float:
        """
        Wrap the rubric + introspection into a single prompt,
        call raw_complete (sync or async) and parse the float.
        """
        messages = [
            {"role": "system", "content": rubric_prompt},
            {"role": "user",   "content": introspection},
        ]
        text = self.raw_complete(messages)
        return float(text.strip().split()[0])

    def score_counterfactual(
        self, original: str, counterfactual: str, rubric_prompt: str
    ) -> float:
        messages = [
            {"role": "system", "content": rubric_prompt},
            {"role": "user",   "content": f"Original:\n{original}\n\nCounterfactual:\n{counterfactual}"},
        ]
        text = self.raw_complete(messages)
        return float(text.strip().split()[0])

    def store_introspection(self, *args, **kwargs):
        """
        (Optional) persist introspection outputs somewhere
        """
        # implementation detail: write to disk or log
        pass

if __name__ == "__main__":
    # Get API_KEY from environment variable or config
    import os
    # api_key = os.getenv('OPEN_API_KEY')
    model_path = "gpt-3.5-turbo"

    ## DELETE WHEN DONE 
    api_key = os.getenv("OPENAI_API_KEY", "not-needed")
    base_url = None if is_openai_model(model_path) else "http://0.0.0.0:8000/v1"
    
    if not api_key or api_key == 'not-needed':
        raise ValueError("API key is required for OPENAI JudgeModel . Set OPEN_API_KEY environment variable.")

    # Example usage
    judge_model = JudgeModel(
        model_name=model_path,
        api_key=api_key,
        base_url=base_url,
        lora_name=None,
        async_mode=True,
        generation_kwargs={"temperature": 0.0, "max_tokens": 100}
    )
    
    # content = "What is the capital of France?"

    content = "Hey what is 1 + 1?"
    message = [
        {"role": "user", "content": content}
    ]

    messages = [message] * 5
    
    # response = judge_model.raw_complete(messages)
    responses = judge_model.batch_complete(messages)
    print(responses)  # Should print the model's response to the question