# scuti_cnv_bitnet2b

BitNet b1.58 2B4T run in this process on the CPU with `transformers`. It is a library, not a
service: no web server, admin page, tokens, settings files, or Docker. Other projects install it
and call it.

## Layout

- `src/scuti_cnv_bitnet2b/__init__.py` — exports the public names (`MODEL_ID`, `REVISION`, `BUILDS`,
  `DEFAULT_BUILD`, `download`, `ChatReply`, `ChatChunk`, `BitNet`).
- `src/scuti_cnv_bitnet2b/bitnet.py` — `download()` and the `BitNet` class.
- `src/scuti_cnv_bitnet2b/types.py` — the `ChatReply` and `ChatChunk` frozen dataclasses.
- `pyproject.toml` — hatchling, `requires-python = ">=3.12"`, src layout, `packages = ["src/scuti_cnv_bitnet2b"]`.

## Rules

- Public calls that load, infer or download are `async`. Blocking work runs with `asyncio.to_thread`.
- The `BitNet` instance guards inference with one `asyncio.Lock`, so calls on it run one at a time.
- Heavy model packages (`torch`, `transformers`) are imported inside functions, so importing the
  package stays fast.
- Errors are standard: `ValueError` bad input, `FileNotFoundError` missing weights or model,
  `RuntimeError` the engine failed. Messages hold no secrets; the cause is chained.
- No shared base package and no imports from LocalRouter. Copying a small helper is fine.
- Torch comes from the CPU-only index (`https://download.pytorch.org/whl/cpu`) via
  `[tool.uv.sources]` / `[[tool.uv.index]]`; macOS falls back to PyPI.

## Commands

- Install: `uv sync`
- Test: `uv run --with pytest python -m pytest -q tests` (stand-ins, no weights)
