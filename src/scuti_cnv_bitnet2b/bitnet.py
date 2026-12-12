"""BitNet b1.58 2B4T run in this process on the CPU with `transformers`.

Ollama and stock llama.cpp cannot load Microsoft's GGUF (its `i2_s` tensors), so this library loads the Hub weights
itself. `transformers` has no BitNet kernels: expect memory savings only, not the speed bitnet.cpp shows. One
generation runs at a time per instance (torch already uses every core); scale with replicas.

A checkpoint folder (config.json, tokenizer_config.json, tokenizer.json, special_tokens_map.json,
model.safetensors) of the same architecture loads too — so a user's own checkpoint works.
"""

from __future__ import annotations

import asyncio
import logging
import os
import threading
from pathlib import Path
from typing import Any, AsyncIterator

from .types import ChatChunk, ChatReply

# Unpacking the 1.58-bit weights on a CPU otherwise tries to compile C++ through torch.compile and fails.
os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")

_log = logging.getLogger(__name__)

MODEL_ID = "microsoft/bitnet-b1.58-2B-4T"
REVISION = "04c3b9ad9361b824064a1f25ea60a8be9599b127"
BUILDS = ("bfloat16", "float32")
DEFAULT_BUILD = "bfloat16"

_DOWNLOAD_ALLOW_PATTERNS = [
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "model.safetensors",
]


def _require(build: str) -> None:
    if build not in BUILDS:
        raise ValueError(f"build must be one of {', '.join(BUILDS)}, not {build!r}")


async def download(folder: str | os.PathLike[str], build: str = DEFAULT_BUILD) -> Path:
    """Download the model weights of `MODEL_ID` into `folder` and return `Path(folder)`.

    Only the files needed to run the model are fetched (see `_DOWNLOAD_ALLOW_PATTERNS`).
    """
    _require(build)
    from huggingface_hub import snapshot_download

    try:
        await asyncio.to_thread(
            snapshot_download,
            MODEL_ID,
            revision=REVISION,
            local_dir=str(folder),
            allow_patterns=_DOWNLOAD_ALLOW_PATTERNS,
        )
    except Exception as error:
        raise RuntimeError(f"Failed to download {MODEL_ID}") from error
    return Path(folder)


async def _in_thread(func: Any, *args: Any) -> Any:
    """`asyncio.to_thread`, but a cancelled caller first waits for the thread, so the lock is
    never released while the model is still working."""
    task = asyncio.ensure_future(asyncio.to_thread(func, *args))
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        await asyncio.wait([task])
        raise


def _check_weights(folder: Path) -> None:
    if not (folder / "config.json").is_file():
        raise FileNotFoundError(f"No config.json in {folder}")
    if not (folder / "tokenizer_config.json").is_file():
        raise FileNotFoundError(f"No tokenizer_config.json in {folder}")
    if not list(folder.glob("*.safetensors")):
        raise FileNotFoundError(f"No *.safetensors weights in {folder}")


class BitNet:
    """A tokenizer and model that answer chat turns. One `asyncio.Lock` guards every call on an instance."""

    def __init__(self, tokenizer: Any, model: Any, window: int, build: str) -> None:
        self.tokenizer = tokenizer
        self.model = model
        self.window = window
        self.build = build
        self._lock = asyncio.Lock()
        self._closed = False

    @classmethod
    async def load(
        cls,
        folder: str | os.PathLike[str],
        build: str = DEFAULT_BUILD,
        *,
        num_threads: int | None = None,
    ) -> "BitNet":
        """Load the checkpoint in `folder` (config.json + tokenizer_config.json + *.safetensors required).

        The weights always unpack as bfloat16; `float32` converts them afterwards, which is faster on CPUs
        without native bfloat16 maths and needs about 1.6x the memory. `num_threads`, if given, calls
        `torch.set_num_threads`.
        """
        _require(build)
        source = Path(folder)
        _check_weights(source)

        def build_model() -> tuple[Any, Any]:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer

            if num_threads is not None:
                torch.set_num_threads(num_threads)
            model = AutoModelForCausalLM.from_pretrained(str(source), dtype=torch.bfloat16, local_files_only=True)
            if build != "bfloat16":
                model = model.to(getattr(torch, build))
            model.eval()
            return AutoTokenizer.from_pretrained(str(source), local_files_only=True), model

        try:
            tokenizer, model = await asyncio.to_thread(build_model)
        except Exception as error:
            raise RuntimeError(f"Failed to load model from {folder}") from error

        window = getattr(model.config, "max_position_embeddings", 4096)
        return cls(tokenizer, model, window, build)

    def _check_open(self) -> None:
        if self._closed:
            raise RuntimeError("This BitNet instance is unloaded; calls after unload are not allowed")

    def _validate(
        self,
        messages: list[dict[str, str]],
        *,
        max_tokens: int,
        temperature: float,
        max_time: float,
    ) -> tuple[Any, int, dict[str, Any]]:
        if not isinstance(messages, list) or len(messages) == 0:
            raise ValueError("messages must be a non-empty list")
        for message in messages:
            if not isinstance(message, dict):
                raise ValueError("every message must be a dict")
            if message.get("role") not in ("system", "user", "assistant"):
                raise ValueError(f"role must be one of system/user/assistant, not {message.get('role')!r}")
            if not isinstance(message.get("content"), str):
                raise ValueError("content must be a str")

        if not isinstance(max_tokens, int) or isinstance(max_tokens, bool) or not 1 <= max_tokens <= 4096:
            raise ValueError("max_tokens must be an int between 1 and 4096")
        if (
            not isinstance(temperature, (int, float))
            or isinstance(temperature, bool)
            or not 0.0 <= temperature <= 2.0
        ):
            raise ValueError("temperature must be between 0 and 2")
        if not isinstance(max_time, (int, float)) or isinstance(max_time, bool) or max_time <= 0:
            raise ValueError("max_time must be greater than 0")

        ids = self.tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, return_tensors="pt", return_dict=True
        )
        prompt = int(ids["input_ids"].shape[1])
        if prompt >= self.window:
            raise ValueError(
                f"The conversation is {prompt} tokens; the model reads at most {self.window}"
            )

        options: dict[str, Any] = {
            "max_new_tokens": min(max_tokens, self.window - prompt),
            "max_time": max_time,
            "do_sample": temperature > 0,
        }
        if temperature > 0:
            options["temperature"] = temperature
        return ids, prompt, options

    async def chat(
        self,
        messages: list[dict[str, str]],
        *,
        max_tokens: int = 512,
        temperature: float = 0.0,
        max_time: float = 120.0,
    ) -> ChatReply:
        """Run one chat turn and return the full reply."""
        self._check_open()
        async with self._lock:
            self._check_open()
            return await _in_thread(self._generate, messages, max_tokens, temperature, max_time)

    def _generate(
        self,
        messages: list[dict[str, str]],
        max_tokens: int,
        temperature: float,
        max_time: float,
    ) -> ChatReply:
        import torch

        ids, prompt, options = self._validate(
            messages, max_tokens=max_tokens, temperature=temperature, max_time=max_time
        )
        try:
            with torch.inference_mode():
                out = self.model.generate(**ids, **options)
            new = out[0][prompt:]
            text = self.tokenizer.decode(new, skip_special_tokens=True).strip()
            finish = "length" if len(new) >= options["max_new_tokens"] else "stop"
            return ChatReply(
                text=text,
                finish=finish,
                input_tokens=prompt,
                output_tokens=len(new),
            )
        except Exception as error:
            raise RuntimeError("BitNet generation failed") from error

    def stream_chat(
        self,
        messages: list[dict[str, str]],
        *,
        max_tokens: int = 512,
        temperature: float = 0.0,
        max_time: float = 120.0,
    ) -> AsyncIterator[ChatChunk]:
        """Stream a chat turn: `ChatChunk(text=...)` pieces, then one final `ChatChunk(reply=...)`.

        Input errors raise `ValueError` immediately. The blocking generator runs off the event loop; on early
        close or cancellation the stop event is set, the running step is allowed to finish, and then the stream
        is closed. The generation thread is never left running and the instance lock is released.
        """
        self._check_open()
        ids, prompt, options = self._validate(
            messages, max_tokens=max_tokens, temperature=temperature, max_time=max_time
        )

        async def _stream() -> AsyncIterator[ChatChunk]:
            async with self._lock:
                self._check_open()
                stop = threading.Event()
                gen = _blocking_generator(self, ids, prompt, options, stop)
                emitted: list[str] = []
                try:
                    while (item := await _in_thread(next, gen, None)) is not None:
                        kind, value = item
                        if kind == "content":
                            emitted.append(value)
                            yield ChatChunk(text=value)
                        else:
                            yield ChatChunk(reply=ChatReply(
                                text="".join(emitted).strip(),
                                finish=value["finish"],
                                input_tokens=value["prompt_tokens"],
                                output_tokens=value["completion_tokens"],
                            ))
                except Exception as error:
                    raise RuntimeError("BitNet stream generation failed") from error
                finally:
                    stop.set()
                    await _in_thread(gen.close)  # joins the generation thread

        return _stream()

    async def unload(self) -> None:
        """Drop the model and free memory. Calls after this raise RuntimeError."""
        async with self._lock:  # wait for a running generation
            self._closed = True
            self.model = None


def _blocking_generator(
    bitnet: BitNet,
    ids: Any,
    prompt: int,
    options: dict[str, Any],
    stop: threading.Event,
) -> Any:
    """Blocking generator driven through `asyncio.to_thread(next, ...)`.

    Yields ("content", text) pieces, then ("done", stats). Runs the model in a worker thread so the
    `TextIteratorStreamer` can feed pieces back; `stop` ends the generation after the current token.
    """
    import torch
    from transformers import StoppingCriteria, StoppingCriteriaList, TextIteratorStreamer

    streamer = TextIteratorStreamer(bitnet.tokenizer, skip_prompt=True, skip_special_tokens=True)
    result: dict[str, Any] = {}

    class Stopped(StoppingCriteria):
        def __call__(self, input_ids, scores, **kwargs):
            return torch.full(
                (input_ids.shape[0],), stop.is_set(), dtype=torch.bool, device=input_ids.device
            )

    def run() -> None:
        try:
            with torch.inference_mode():
                result["out"] = bitnet.model.generate(
                    **ids, **options, streamer=streamer,
                    stopping_criteria=StoppingCriteriaList([Stopped()]),
                )
        except BaseException as error:
            result["error"] = error
            streamer.on_finalized_text("", stream_end=True)

    worker = threading.Thread(target=run, daemon=True)
    worker.start()
    try:
        for text in streamer:
            if text:
                yield "content", text
        worker.join()
        if "error" in result:
            raise result["error"]
        new = result["out"][0][prompt:]
        yield "done", {
            "prompt_tokens": prompt,
            "completion_tokens": len(new),
            "finish": "length" if len(new) >= options["max_new_tokens"] else "stop",
        }
    finally:
        stop.set()
        worker.join()
