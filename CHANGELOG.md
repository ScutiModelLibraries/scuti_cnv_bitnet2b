# Changelog

## 0.1.0

The BitNet service became the `scuti_cnv_bitnet2b` library. The service is at git tag `service-final`.

- `download(folder, build=DEFAULT_BUILD)` downloads `microsoft/bitnet-b1.58-2B-4T` at revision
  `04c3b9ad9361b824064a1f25ea60a8be9599b127` with `huggingface_hub.snapshot_download` (only the files
  needed to run the model).
- `BitNet.load(folder, build=..., num_threads=...)` loads the checkpoint in `folder` (config.json +
  tokenizer_config.json + *.safetensors required), always as bfloat16, converting to float32 only for that
  build; CPU only.
- `chat(...)` returns a `ChatReply`; `stream_chat(...)` yields `ChatChunk(text=...)` pieces then one final
  `ChatChunk(reply=...)`; `unload()` drops the model.
- One `asyncio.Lock` per instance guards every call; calls after unload raise `RuntimeError`.
- Dropped the bitnet.cpp engine, the project cache, the download markers and the web service.
