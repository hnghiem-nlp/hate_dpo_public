import time
import os
import asyncio
from concurrent.futures import ThreadPoolExecutor
from openai import OpenAI, api_key

from Code.utils.helpers import setup_logger
from Code.utils.model_util import is_openai_model

logger = setup_logger("VLLM_CLIENT.py")

class VLLMClient:
    """
    Enhanced vLLM client with both sync and async chat methods.
    """

    def __init__(
        self,
        api_key: str = 'not-needed',
        base_url: str = "http://0.0.0.0:8000/v1",
        model_name: str = None,
        lora_name: str = None,
        timeout: int = 60,
        max_retries: int = 3,
        max_workers: int = 10,
    ):
        self.client = OpenAI(base_url=base_url, api_key=api_key, timeout=timeout)
        self.model_name = model_name
        self.lora_name = lora_name
        # self.use_model_name = self.lora_name or self.model_name
        # Either us ethe lora_name if available or the client's first model
    
        if is_openai_model(model_name):
            client_model_id = model_name
        else:
            try:    
                client_model_id = self.client.models.list().data[0].id
            except: 
                client_model_id = model_name

        self.use_model_name = self.lora_name or client_model_id
        self.max_retries = max_retries

        # Thread pool for fallback sync calls in async methods
        self.executor = ThreadPoolExecutor(max_workers=max_workers)

        logger.info(f"Initialized VLLMClient with model: {self.use_model_name}")

        self._extra_body = {}
        if self.lora_name:
            self._extra_body['lora_request'] = {"lora_name": self.lora_name}

        logger.info(f"Using extra body for LoRA: {self._extra_body}")


    def chat_completion(
        self,
        messages: list[dict],
        generation_kwargs: dict = {},
    ) -> str:
        """
        Synchronous chat completion call to vLLM with retry logic.

        Automatically unroll extra_body for LoRA if set.
        """
        for attempt in range(self.max_retries):
            try:
                resp = self.client.chat.completions.create(
                    model=self.use_model_name,
                    messages=messages,
                    extra_body=self._extra_body,
                    **generation_kwargs
                )
                return resp.choices[0].message.content.strip()
            except Exception:
                if attempt + 1 == self.max_retries:
                    raise
                time.sleep(2 ** attempt)

    def batch_chat(
        self,
        batch_messages: list[list[dict]],
        generation_kwargs: dict = None,
    ) -> list[str]:
        """
        Synchronous batch chat. Internally micro-batched by vLLM.
        """
        return [self.chat_completion(msgs, generation_kwargs=generation_kwargs)
                for msgs in batch_messages]

    async def chat_completion_async(
        self,
        messages: list[dict],
        generation_kwargs: dict = {},
    ) -> str:
        """
        Asynchronous chat completion using acreate if available, 
        otherwise falls back to running sync method in thread pool.
        """
        # If the OpenAI client supports .acreate, use it
        if hasattr(self.client.chat.completions, "acreate"):
            for attempt in range(self.max_retries):
                try:
                    resp = await self.client.chat.completions.acreate(
                        model=self.use_model_name,
                        messages=messages,
                        extra_body=self._extra_body,
                        generation_kwargs=generation_kwargs
                    )
                    return resp.choices[0].message.content.strip()
                except Exception:
                    if attempt + 1 == self.max_retries:
                        raise
                    await asyncio.sleep(2 ** attempt)
        # Fallback: run sync version in executor
        loop = asyncio.get_running_loop()
        
        return await loop.run_in_executor(
            self.executor,
            lambda: self.chat_completion(messages, generation_kwargs=generation_kwargs)
        )

    async def batch_chat_async(
        self,
        batch_messages: list[list[dict]],
        generation_kwargs: dict = {},
    ) -> list[str]:
        """
        Asynchronous batch chat. Launches all messages concurrently.
        """
        tasks = [
            self.chat_completion_async(msgs, generation_kwargs=generation_kwargs)
            for msgs in batch_messages
        ]

        return await asyncio.gather(*tasks)


if __name__ == "__main__":

    # Quick test of VLLM call
    # Need vllm server running locally
    
    import time
    # Example usage in a notebook cell:
    # ================================
    start = time.time()
    # model_path = "# UPDATE: set your model path here -> meta-llama/Meta-Llama-3.1-8B-Instruct"
    model_path="gpt-3.5-turbo"

    api_key = os.getenv("OPENAI_API_KEY", "not-needed")
    base_url = None if is_openai_model(model_path) else "http://0.0.0.0:8000/v1"

    logger.info(f"Using base_url: {base_url}, api_key: {api_key[:5]}...")

    client = VLLMClient(
        base_url=base_url,
        api_key=api_key,
        model_name=model_path
    )

    # Synchronous call
    resp_sync = client.chat_completion(
        [{"role":"user","content":"Hello, is it me you're looking for?"}]
    )
    print("Sync response:", resp_sync)
    end = time.time()
    print(f"Sync call took {end - start:.2f} seconds")
