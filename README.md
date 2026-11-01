# CodeWriter

Local code generation & review UI powered by [llama.cpp](https://github.com/ggerganov/llama.cpp), with built-in RAG.

Supported Versions
`ver. b9870 CUDA 13.3`
`ver. b9254 CUDA 13.1`

## Features

- **Write / Review modes** - generate code or get structured reviews from a local GGUF model
- **RAG** - upload files → chunk → embed → HNSW index → semantic search → inject relevant context into prompts
- **Dedicated embed server** - separate llama-server process for embeddings; configurable pooling strategy and query/doc prefixes per model
- **Speculative decoding** - optional draft model for faster inference
- **MTP Support** - MTP Capable models can run via `spec_type = "draft-mtp"` in `config.toml`
- **Flash attention** - enabled by default, configurable per model
- **KV cache quantization** - `q8_0` / `q4_0` cache types via config
- **Multi-model** - auto-discovers `.gguf` files, per-model params in `config.toml`
- **SSE streaming** - token-by-token output; thinking-mode reasoning streams as its own event and renders as a collapsible block
- **Long threads** - whole exchanges are evicted oldest-first into a rolling digest (one message after the system block, ~60 tokens per exchange, capped at 24 entries), so a long refactor conversation keeps its earlier decisions instead of a bare sliding window
- **Hybrid-model aware** - GGUFs with `ssm.*` keys (Qwen3.5/3.6) skip `--cache-reuse`, which llama.cpp refuses for recurrent state; conventional transformers are launched with q8_0 KV, since q4_0 degraded Qwen2.5-Coder-7B to gibberish
- **Rust file tools for the agent** - `read_file`, `write_file` (create only), `edit_file` (exact text), `regex_replace` (exactly-once by default, `all=true` across a file or tree, `literal`, `dry_run`, previews every change), `move_file` (never overwrites), `delete_file` (moved to `data/trash`), `list_dir`, `glob_files`, `grep_files`. All workspace-confined, writes atomic and read back
- **Tool discipline** - `run_bash` is for builds, tests and git; shell commands that read, search, edit, move or delete files are refused with the built-in to use. Script tools (`run_python`, `save_tool`, `run_tool`) are opt-in via `[tools] script_tools`
- **Bounded generation** - `[llama] max_reply_tokens` caps any one reply or tool round, `max_turn_tokens` caps a whole tool-using turn, and a stream that starts repeating itself is stopped and the model asked for a direct answer
- **Weak tool-caller recovery** - a reply that is just a tool call written as JSON text is executed as the call it meant

## Build & Run

```bash
cargo build --release
cp config.toml target/release/
cd target/release
# place .gguf models in ./models/
# place llama-server binary in PATH or ./models/
cargo run --release
```

Open `http://localhost:8090`.

### Smoke test

With the server running, `tools/smoke.py` exercises every endpoint end to end: model lifecycle, params, plain and multi-turn chat, the reasoning relay, pinned large-codebase context, an over-long thread (eviction + digest), the agentic tool loop against the workspace including a path-escape attempt, workspace/RAG/embed management, malformed input, two concurrent chats, and stop/reload.

```bash
python3 tools/smoke.py --workspace /path/to/a/repo
```

## Config

`config.toml` controls server ports, model defaults, embed server, RAG, and per-model overrides. Key sections:

| Section | Purpose |
|---|---|
| `[server]` | HTTP port (default 8090) |
| `[llama]` | llama-server binary, port, slots, timeout |
| `[limits]` | Session and daily token caps (0 = unlimited) |
| `[defaults]` | GPU layers, context size, flash attention, sampling params, KV cache types, draft model |
| `[embed]` | Embed server model, port, GPU layers, context, pooling, query/doc prefixes |
| `[rag]` | Chunk size/overlap, search results count, HNSW params (`M`, `ef_construction`, `ef_search`), DB path |
| `[[models]]` | Per-model filename, family, params |

## Stack

- **Backend:** Rust (v0.2.0) - raw TCP, no framework. Embeds HTML/CSS/JS via `include_str!`. Manages llama-server + embed-server as child processes. Proxies inference via curl.
- **Frontend:** Vanilla JS. SSE streaming. Drag-and-drop file upload with context/RAG destination toggle.
- **Inference:** llama-server OpenAI-compatible `/v1/chat/completions` (generation) + `/v1/embeddings` (RAG).
- **Vector store:** HNSW graph index over cosine distance. JSON-persisted chunks + serialized graph. Configurable `M`, `ef_construction`, `ef_search`.

## API

| Endpoint | Method | Description |
|---|---|---|
| `/api/models` | GET | List models, active params, draft/embed/RAG status |
| `/api/status` | GET | Usage stats, server state |
| `/api/load` | POST | Load model (restarts llama-server) |
| `/api/stop` | POST | Kill llama-server |
| `/api/params` | POST | Update sampling params live |
| `/api/write` | POST | Stream code generation or review (SSE) |
| `/api/embed/status` | GET | Embed server status |
| `/api/embed/start` | POST | Start embed server |
| `/api/embed/stop` | POST | Stop embed server |
| `/api/embed/prefixes` | POST | Update query/doc embedding prefixes at runtime |
| `/api/rag/status` | GET | RAG index status (chunks, files, dim) |
| `/api/rag/index` | POST | Index files into vector store |
| `/api/rag/search` | POST | Semantic search over indexed chunks |
| `/api/rag/clear` | POST | Clear RAG index |

## License

MIT
