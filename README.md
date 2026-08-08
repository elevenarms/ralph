# ralph

A minimal LLM agent loop built on the Anthropic API, giving Claude access to a `bash` tool.

The whole agent is a single file in about 150 lines: read user input, stream the model's
response, execute any requested bash commands, feed the results back, repeat.

Two implementations live side by side and behave identically:

| | file | runtime |
|---|---|---|
| Python | `ralph.py` | `uv` + the `anthropic` SDK |
| Rust | `rust/src/main.rs` | `cargo`, talking to the REST API directly |

## Requirements

Both versions need an `ANTHROPIC_API_KEY` environment variable. Beyond that:

- **Python** — Python 3.12+ and [uv](https://docs.astral.sh/uv/)
- **Rust** — a stable Rust toolchain (1.74+)

## Usage

`ralph.py` declares its own dependencies inline (PEP 723), so `uv` handles the environment:

```bash
export ANTHROPIC_API_KEY=sk-ant-...
./ralph.py
```

The Rust build is a plain cargo project under `rust/`:

```bash
export ANTHROPIC_API_KEY=sk-ant-...
cd rust && cargo run --release
```

Type `exit` or `quit` to end the session. Set `ANTHROPIC_BASE_URL` to point either version at
a different endpoint.

## How it works

- **Agent loop** — `loop()` alternates between the model and the user. While the model keeps
  returning `tool_use` blocks, results are fed straight back; otherwise it prompts for input.
- **Bash tool** — uses Anthropic's server-defined `bash_20250124` tool, so no JSON schema is
  needed. Commands run via `subprocess` with a 10 second timeout.
- **Prompt caching** — a cache breakpoint is moved onto the newest content block for each
  request and removed afterwards, staying within the four-breakpoint limit.
- **History integrity** — assistant blocks (including thinking blocks) are echoed back
  verbatim, and empty or refused turns are popped so the conversation stays valid.

## Notes on the Rust port

The Rust build has no SDK, so it speaks the REST API directly and reassembles the streamed
message itself from the `content_block_*` / `message_delta` SSE events.

- **Verbatim history** — history is stored as raw `serde_json::Value` rather than typed
  structs. Whatever the API sends back is what gets echoed on the next turn, which is exactly
  what `thinking` blocks and their signatures require. Given identical stream input, the two
  implementations emit byte-identical request bodies.
- **Bash timeout** — Python gets a timeout free from `subprocess.run`. The Rust version spawns
  the child, drains stdout and stderr on separate threads (so a command that outruns the pipe
  buffer can't deadlock), and enforces the 10 second limit with `wait-timeout`.
- **Ctrl-C** — Python catches `KeyboardInterrupt` and says goodbye; the Rust version has no
  signal handler and just terminates. Ctrl-D exits cleanly in both.
- `cd rust && cargo test` covers stream reassembly, the moving cache breakpoint, and the
  bash tool.

## Safety

Ralph executes model-generated shell commands on your machine with your privileges and no
sandboxing or approval step. Run it somewhere you don't mind breaking.

## Credits

Inspired by [Phil's write-up on the agent loop](https://philz.dev/blog/agent-loop/).
