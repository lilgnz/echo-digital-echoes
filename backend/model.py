"""
Echo — LLM Inference Engine
Model: meta-llama/Meta-Llama-3.1-8B-Instruct
- 8B is fast enough for real-time on a 24GB GPU.
- 4-bit quantization (bitsandbytes) if on a single GPU.
- vLLM + FlashAttention for <100ms/token real-time target.
- HF Transformers path kept for Step 1-3 (KV-cache + attention capture).

Timeline scrubbing (Mechanism A):
  Store the full KV-cache up to token N. Scrub to N => truncate cache,
  continue generation from N with a new random seed. Fresh content, not
  just a text jump.
"""
from __future__ import annotations
import random
from dataclasses import dataclass, field
from typing import AsyncIterator, List, Optional

MODEL_ID = "meta-llama/Meta-Llama-3.1-8B-Instruct"
STEERING_LAYER = 18
ATTENTION_CAPTURE_LAYER = 15


@dataclass
class GenerationState:
    prompt: str = ""
    tokens: List[int] = field(default_factory=list)
    texts: List[str] = field(default_factory=list)
    # past_key_values truncated / restored on scrub — HF: tuple of (k, v) per layer
    past_key_values: object = None
    seed: int = 42

    def truncate_to(self, n: int) -> None:
        """Scrub timeline to token N: truncate tokens + KV-cache."""
        self.tokens = self.tokens[:n]
        self.texts = self.texts[:n]
        if self.past_key_values is not None:
            # HF cache: each layer is (key, value) shaped [batch, heads, seq, dim]
            truncated = []
            for layer_past in self.past_key_values:
                k, v = layer_past
                truncated.append((k[:, :, :n, :], v[:, :, :n, :]))
            self.past_key_values = tuple(truncated)

    def reseed(self) -> int:
        self.seed = random.randint(0, 2**31 - 1)
        random.seed(self.seed)
        return self.seed


class EchoModel:
    """Thin wrapper. Real weights load here; prototype mode (no GPU /
    no weights) streams from the deterministic narrative engine in
    backend/prototype_engine.py so the UI is testable anywhere."""

    def __init__(self, model_id: str = MODEL_ID, load_4bit: bool = True,
                 use_vllm: bool = False, prototype: bool = False):
        self.model_id = model_id
        self.load_4bit = load_4bit
        self.use_vllm = use_vllm
        self.prototype = prototype
        self.model = None
        self.tokenizer = None
        self.state = GenerationState()

    def load(self):
        if self.prototype:
            return self
        # Production path — requires GPU + HF token for Llama 3.1 gated repo.
        # vLLM path (recommended for real-time):
        #   from vllm import LLM, SamplingParams
        #   self.model = LLM(model=self.model_id, quantization="bitsandbytes",
        #                    max_model_len=8192, gpu_memory_utilization=0.9,
        #                    enable_prefix_caching=True)
        # HF path (Steps 1-3, KV-cache + attention maps):
        #   import torch
        #   from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        #   bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16)
        #   self.tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        #   self.model = AutoModelForCausalLM.from_pretrained(
        #       self.model_id, quantization_config=bnb, device_map="auto",
        #       attn_implementation="flash_attention_2")
        raise RuntimeError(
            "Real weights not loaded in this environment. "
            "Run with prototype=True for the UI demo, or load on a 24GB GPU host. "
            "See README Step 1."
        )

    async def stream(self, prompt: str, max_new_tokens: int = 200,
                     steering=None, attention_boxes=None) -> AsyncIterator[str]:
        """Yield tokens one at a time. Steering is applied per-step inside
        the generation loop (see steering.py): hidden += vec * strength,
        attention_scores += bias BEFORE softmax."""
        if self.prototype:
            from prototype_engine import stream_prototype
            async for tok in stream_prototype(prompt, self.state, steering, attention_boxes):
                yield tok
            return
        raise RuntimeError("Load real weights first — see EchoModel.load()")

    def scrub_to(self, token_index: int) -> int:
        """Timeline scrub: truncate KV-cache + tokens, reseed, return new seed."""
        self.state.truncate_to(token_index)
        return self.state.reseed()
