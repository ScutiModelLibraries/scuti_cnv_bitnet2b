# scuti_cnv_bitnet2b

Microsoft [BitNet b1.58 2B4T](https://huggingface.co/microsoft/bitnet-b1.58-2B-4T) run in your own process on the CPU with `transformers`.

`transformers` has no BitNet kernels, so expect the small model size, not the speed `bitnet.cpp` shows (the old service measured about 3 tokens a second against 17 on one machine). The unpacked model takes about 5 GB of RAM.

Run against the real model on 2026-12-13 (Windows 11, CPU): loading, `chat`, `stream_chat` and stopping a stream early worked, at about 2 to 3 tokens a second. The unit tests use stand-ins.

## Install

```bash
uv add "scuti-cnv-bitnet2b @ git+https://github.com/ScutiModelLibraries/scuti_cnv_bitnet2b.git"
```

On Linux, PyPI's `torch` also pulls the CUDA wheels. For the CPU-only build, add this to **your** project's `pyproject.toml` (index settings do not carry over from a library):

```toml
[tool.uv.sources]
torch = [{ index = "pytorch-cpu", marker = "sys_platform == 'linux' or sys_platform == 'win32'" }]

[[tool.uv.index]]
name = "pytorch-cpu"
url = "https://download.pytorch.org/whl/cpu"
explicit = true
```

## Example

```python
import asyncio
from contextlib import aclosing

from scuti_cnv_bitnet2b import BitNet, download


async def main() -> None:
    folder = await download("weights/bitnet")  # about 1.2 GB, once
    model = await BitNet.load(folder)
    messages = [{"role": "user", "content": "Say hello in one sentence."}]

    reply = await model.chat(messages, max_tokens=64)
    print(reply.text, reply.finish, reply.output_tokens)

    async with aclosing(model.stream_chat(messages, max_tokens=64)) as stream:
        async for chunk in stream:
            if chunk.reply is None:
                print(chunk.text, end="", flush=True)

    await model.unload()


asyncio.run(main())
```

## Details

- `load(folder, build="bfloat16", num_threads=None)`: build `float32` is faster on CPUs without native bfloat16 maths and needs about 1.6 times the memory. A checkpoint of your own with the same architecture loads too.
- `chat` and `stream_chat` take `max_tokens` (1 to 4096, default 512), `temperature` (0 to 2, default 0) and `max_time` in seconds (default 120).
- One reply is generated at a time per instance. Close a stream you stop early (`aclosing`), or it keeps the instance busy until it is garbage-collected.
- Errors: `ValueError` bad input, `FileNotFoundError` missing weights, `RuntimeError` the model failed or was unloaded.
