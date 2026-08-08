# ralph

A minimal LLM agent loop built on the Anthropic API, giving Claude access to a `bash` tool.

The whole agent is a single file, `ralph.py`, in about 150 lines: read user input, stream the
model's response, execute any requested bash commands, feed the results back, repeat.

## Requirements

- Python 3.12+
- [uv](https://docs.astral.sh/uv/)
- An `ANTHROPIC_API_KEY` environment variable

## Usage

`ralph.py` declares its own dependencies inline (PEP 723), so `uv` handles the environment:

```bash
export ANTHROPIC_API_KEY=sk-ant-...
./ralph.py
```

Type `exit` or `quit` to end the session.

## How it works

- **Agent loop** — `loop()` alternates between the model and the user. While the model keeps
  returning `tool_use` blocks, results are fed straight back; otherwise it prompts for input.
- **Bash tool** — uses Anthropic's server-defined `bash_20250124` tool, so no JSON schema is
  needed. Commands run via `subprocess` with a 10 second timeout.
- **Prompt caching** — a cache breakpoint is moved onto the newest content block for each
  request and removed afterwards, staying within the four-breakpoint limit.
- **History integrity** — assistant blocks (including thinking blocks) are echoed back
  verbatim, and empty or refused turns are popped so the conversation stays valid.

## Safety

Ralph executes model-generated shell commands on your machine with your privileges and no
sandboxing or approval step. Run it somewhere you don't mind breaking.

## Credits

Inspired by [Phil's write-up on the agent loop](https://philz.dev/blog/agent-loop/).
