import asyncio
import contextlib
import queue
import sys
import threading
import time
import types
from pathlib import Path

import pytest

from scuti_cnv_bitnet2b import BitNet, download

WORDS = ["a ", "b ", "c "]


@pytest.fixture(autouse=True)
def fakes(monkeypatch):
    state = types.SimpleNamespace(made=0, delay=0.0, fail=False, running=threading.Event())

    class Streamer:
        def __init__(self, tokenizer, **kw):
            self.queue = queue.Queue()

        def on_finalized_text(self, text, stream_end=False):
            self.queue.put(text)
            if stream_end:
                self.queue.put(None)

        def __iter__(self):
            return iter(lambda: self.queue.get(timeout=5), None)

    class Model:
        config = types.SimpleNamespace(max_position_embeddings=10)

        @classmethod
        def from_pretrained(cls, *a, **kw):
            assert kw["local_files_only"]
            return cls()

        def eval(self):
            return self

        def to(self, dtype):
            return self

        def generate(self, *, input_ids, max_new_tokens, streamer=None, stopping_criteria=(), **kw):
            if state.fail:
                raise KeyError("engine")
            state.running.set()
            new = []
            for word in WORDS[:max_new_tokens]:
                if any(stop(input_ids, None) for stop in stopping_criteria):
                    break
                time.sleep(state.delay)
                new.append(word)
                state.made += 1
                if streamer:
                    streamer.on_finalized_text(word)
            if streamer:
                streamer.on_finalized_text("", stream_end=True)
            state.running.clear()
            return [["p"] * 3 + new]

    class Tokenizer:
        @classmethod
        def from_pretrained(cls, *a, **kw):
            return cls()

        def apply_chat_template(self, messages, **kw):
            return {"input_ids": types.SimpleNamespace(shape=(1, 3), device="cpu")}

        def decode(self, new, **kw):
            return "".join(new)

    def snapshot_download(repo, *, local_dir, allow_patterns, **kw):
        Path(local_dir).mkdir(parents=True, exist_ok=True)
        for name in allow_patterns:
            (Path(local_dir) / name).write_bytes(b"x")

    torch = types.SimpleNamespace(
        bfloat16="bf16", float32="f32", bool=bool, inference_mode=contextlib.nullcontext,
        full=lambda shape, value, **kw: value, set_num_threads=lambda count: None)
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "transformers", types.SimpleNamespace(
        AutoModelForCausalLM=Model, AutoTokenizer=Tokenizer, StoppingCriteria=object,
        StoppingCriteriaList=list, TextIteratorStreamer=Streamer))
    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(snapshot_download=snapshot_download))
    return state


HELLO = [{"role": "user", "content": "hi"}]


def test_chat_and_stream(fakes, tmp_path):
    async def go():
        with pytest.raises(FileNotFoundError):
            await BitNet.load(tmp_path)
        model = await BitNet.load(await download(tmp_path))
        reply = await model.chat(HELLO)
        assert (reply.text, reply.finish, reply.input_tokens, reply.output_tokens) == ("a b c", "stop", 3, 3)
        chunks = [chunk async for chunk in model.stream_chat(HELLO, max_tokens=2)]
        assert [chunk.text for chunk in chunks[:-1]] == ["a ", "b "]
        assert chunks[-1].reply.text == "a b" and chunks[-1].reply.finish == "length"
        for messages, kwargs in (([], {}), ([{"role": "x", "content": ""}], {}), (HELLO, {"max_tokens": 0})):
            with pytest.raises(ValueError):
                await model.chat(messages, **kwargs)
        fakes.fail = True
        with pytest.raises(RuntimeError):
            await model.chat(HELLO)
        with pytest.raises(RuntimeError):
            async for _ in model.stream_chat(HELLO):
                pass
        await model.unload()
        await model.unload()
        with pytest.raises(RuntimeError):
            await model.chat(HELLO)

    asyncio.run(asyncio.wait_for(go(), 20))


def test_closing_or_cancelling_leaves_nothing_running(fakes, tmp_path):
    async def go():
        model = await BitNet.load(await download(tmp_path))
        fakes.delay = 0.05

        stream = model.stream_chat(HELLO)
        await anext(stream)
        await stream.aclose()
        assert not fakes.running.is_set() and not model._lock.locked()

        async def read_all():
            async for _ in model.stream_chat(HELLO):
                pass

        for call in (read_all(), model.chat(HELLO)):
            task = asyncio.create_task(call)
            while not fakes.running.is_set():
                await asyncio.sleep(0.005)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert not fakes.running.is_set() and not model._lock.locked()

    asyncio.run(asyncio.wait_for(go(), 20))
