#!/usr/bin/env -S uv run --script
# /// script
# dependencies = [
#   "anthropic>=0.45.0",
# ]
# ///
import os
import subprocess

import anthropic

MODEL = "claude-opus-5"

def main():
    try:
        print("\n=== LLM Agent Loop with Claude and Bash Tool ===\n")
        print("Type 'exit' to end the conversation.\n")
        loop(LLM(MODEL))
    except KeyboardInterrupt:
        print("\n\nExiting. Goodbye!")
    except Exception as e:
        print(f"\n\nAn error occurred: {type(e).__name__}: {e}")

def loop(llm):
    msg = user_input()
    while True:
        tool_calls = llm(msg)
        if tool_calls:
            msg = [ handle_tool_call(tc) for tc in tool_calls ]
        else:
            msg = user_input()


# Anthropic-defined bash tool: schema-less, declared by type + name only.
bash_tool = {
    "type": "bash_20250124",
    "name": "bash",
}

# Function to execute bash commands
def execute_bash(command):
    """Execute a bash command and return a formatted string with the results."""
    # If we have a timeout exception, we'll return an error message instead
    try:
        result = subprocess.run(
            ["bash", "-c", command],
            capture_output=True,
            text=True,
            timeout=10
        )
        return f"STDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}\nEXIT CODE: {result.returncode}", False
    except Exception as e:
        return f"Error executing command: {str(e)}", True

def user_input():
    x = input("You: ")
    if x.lower() in ["exit", "quit"]:
        print("\nExiting agent loop. Goodbye!")
        raise SystemExit(0)
    return [{"type": "text", "text": x}]

class LLM:
    def __init__(self, model):
        if "ANTHROPIC_API_KEY" not in os.environ:
            raise ValueError("ANTHROPIC_API_KEY environment variable not found.")
        self.client = anthropic.Anthropic()
        self.model = model
        self.messages = []
        self.system_prompt = """You are a helpful AI assistant with access to bash commands.
        You can help the user by executing commands and interpreting the results.
        Be careful with destructive commands and always explain what you're doing.
        You have access to the bash tool which allows you to run shell commands.
        Each command runs in a fresh, non-persistent shell with a 10 second timeout,
        so chain dependent steps in a single command rather than across calls."""
        self.tools = [bash_tool]

    def __call__(self, content):
        self.messages.append({"role": "user", "content": content})
        # Moving cache breakpoint: mark the newest block, drop it again afterwards
        # so we never exceed the 4-breakpoint limit.
        self.messages[-1]["content"][-1]["cache_control"] = {"type": "ephemeral"}
        try:
            started = False
            with self.client.messages.stream(
                model=self.model,
                max_tokens=20_000,
                system=self.system_prompt,
                messages=self.messages,
                tools=self.tools
            ) as stream:
                for text in stream.text_stream:
                    if not started:
                        print("Agent: ", end="", flush=True)
                        started = True
                    print(text, end="", flush=True)
                response = stream.get_final_message()
            if started:
                print()
        finally:
            self.messages[-1]["content"][-1].pop("cache_control", None)

        if response.stop_reason == "refusal":
            # Nothing usable came back; drop the turn so the history stays valid.
            self.messages.pop()
            print("[The model declined to respond to that request.]")
            return []

        if not response.content:
            self.messages.pop()
            print("[Empty response from the model.]")
            return []

        # Append every block verbatim (text, thinking, tool_use). Thinking blocks
        # must be echoed back unchanged or the next turn is rejected.
        self.messages.append({"role": "assistant", "content": response.content})

        return [
            {"id": b.id, "name": b.name, "input": b.input}
            for b in response.content
            if b.type == "tool_use"
        ]

def handle_tool_call(tool_call):
    if tool_call["name"] != "bash":
        raise Exception(f"Unsupported tool: {tool_call['name']}")

    tool_input = tool_call["input"]
    if tool_input.get("restart"):
        print("Restarting bash session")
        output_text, is_error = "Bash session restarted.", False
    else:
        command = tool_input["command"]
        print(f"Executing bash command: {command}")
        output_text, is_error = execute_bash(command)
        print(f"Bash output:\n{output_text}")

    return dict(
        type="tool_result",
        tool_use_id=tool_call["id"],
        content=[dict(
            type="text",
            text=output_text
        )],
        is_error=is_error
    )

if __name__ == "__main__":
    main()
