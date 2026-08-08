//! ralph — a minimal LLM agent loop over the Anthropic API, giving Claude a `bash` tool.
//!
//! Port of `ralph.py`. The conversation history is kept as raw `serde_json::Value`
//! so assistant content blocks (text, thinking + signature, tool_use) are echoed
//! back to the API byte-for-byte identical to how they arrived; anything less and
//! the next turn is rejected.

use std::collections::BTreeMap;
use std::error::Error;
use std::io::{BufRead, BufReader, Read, Write};
use std::process::{Command, Stdio};
use std::time::Duration;

use serde_json::{json, Map, Value};
use wait_timeout::ChildExt;

const MODEL: &str = "claude-opus-5";
const DEFAULT_BASE_URL: &str = "https://api.anthropic.com";
const ANTHROPIC_VERSION: &str = "2023-06-01";
const MAX_TOKENS: u32 = 20_000;
const BASH_TIMEOUT: Duration = Duration::from_secs(10);

type Res<T> = Result<T, Box<dyn Error>>;

fn main() {
    println!("\n=== LLM Agent Loop with Claude and Bash Tool ===\n");
    println!("Type 'exit' to end the conversation.\n");

    let result = Llm::new(MODEL).and_then(|mut llm| agent_loop(&mut llm));
    if let Err(e) = result {
        println!("\n\nAn error occurred: {e}");
        std::process::exit(1);
    }
}

/// Alternate between the model and the user: while the model keeps returning
/// tool calls, feed the results straight back; otherwise prompt for input.
fn agent_loop(llm: &mut Llm) -> Res<()> {
    let Some(mut msg) = user_input()? else {
        return Ok(());
    };
    loop {
        let tool_calls = llm.send(msg)?;
        if tool_calls.is_empty() {
            match user_input()? {
                Some(next) => msg = next,
                None => return Ok(()),
            }
        } else {
            msg = tool_calls.iter().map(handle_tool_call).collect();
        }
    }
}

/// Anthropic-defined bash tool: schema-less, declared by type + name only.
fn bash_tool() -> Value {
    json!({ "type": "bash_20250124", "name": "bash" })
}

/// Execute a bash command, returning a formatted result and whether it errored.
fn execute_bash(command: &str) -> (String, bool) {
    match run_bash(command) {
        Ok(out) => (out, false),
        Err(e) => (format!("Error executing command: {e}"), true),
    }
}

fn run_bash(command: &str) -> Res<String> {
    let mut child = Command::new("bash")
        .arg("-c")
        .arg(command)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()?;

    // Drain both pipes on their own threads: a command that fills the OS pipe
    // buffer would otherwise deadlock before we ever get to wait on it.
    let mut out_pipe = child.stdout.take().expect("stdout piped");
    let mut err_pipe = child.stderr.take().expect("stderr piped");
    let out_thread = std::thread::spawn(move || {
        let mut buf = Vec::new();
        let _ = out_pipe.read_to_end(&mut buf);
        buf
    });
    let err_thread = std::thread::spawn(move || {
        let mut buf = Vec::new();
        let _ = err_pipe.read_to_end(&mut buf);
        buf
    });

    let Some(status) = child.wait_timeout(BASH_TIMEOUT)? else {
        child.kill()?;
        child.wait()?;
        // Deliberately don't join the drain threads: a surviving grandchild can
        // hold the pipe open and we'd hang forever waiting on it.
        return Err(format!(
            "Command '['bash', '-c', {command:?}]' timed out after {} seconds",
            BASH_TIMEOUT.as_secs()
        )
        .into());
    };

    let stdout = String::from_utf8_lossy(&out_thread.join().unwrap_or_default()).into_owned();
    let stderr = String::from_utf8_lossy(&err_thread.join().unwrap_or_default()).into_owned();
    let code = status
        .code()
        .map_or_else(|| "None".to_string(), |c| c.to_string());

    Ok(format!(
        "STDOUT:\n{stdout}\nSTDERR:\n{stderr}\nEXIT CODE: {code}"
    ))
}

/// Prompt for a turn. `None` means the session is over (exit/quit or EOF).
fn user_input() -> Res<Option<Vec<Value>>> {
    print!("You: ");
    std::io::stdout().flush()?;

    let mut line = String::new();
    if std::io::stdin().read_line(&mut line)? == 0 {
        println!("\nExiting agent loop. Goodbye!"); // Ctrl-D
        return Ok(None);
    }

    let line = line.trim_end_matches(['\r', '\n']);
    if matches!(line.to_lowercase().as_str(), "exit" | "quit") {
        println!("\nExiting agent loop. Goodbye!");
        return Ok(None);
    }
    Ok(Some(vec![json!({ "type": "text", "text": line })]))
}

struct ToolCall {
    id: String,
    name: String,
    input: Value,
}

struct Llm {
    client: reqwest::blocking::Client,
    api_key: String,
    url: String,
    model: String,
    messages: Vec<Value>,
    system_prompt: &'static str,
    tools: Vec<Value>,
}

impl Llm {
    fn new(model: &str) -> Res<Self> {
        let api_key = std::env::var("ANTHROPIC_API_KEY")
            .map_err(|_| "ANTHROPIC_API_KEY environment variable not found.")?;
        // Same override the official SDK honours; also lets tests point at a stub.
        let base_url =
            std::env::var("ANTHROPIC_BASE_URL").unwrap_or_else(|_| DEFAULT_BASE_URL.to_string());
        let client = reqwest::blocking::Client::builder()
            .connect_timeout(Duration::from_secs(30))
            .timeout(None) // a long streamed answer must not trip a request deadline
            .build()?;
        Ok(Self {
            client,
            api_key,
            url: format!("{}/v1/messages", base_url.trim_end_matches('/')),
            model: model.to_string(),
            messages: Vec::new(),
            system_prompt: concat!(
                "You are a helpful AI assistant with access to bash commands.\n",
                "        You can help the user by executing commands and interpreting the results.\n",
                "        Be careful with destructive commands and always explain what you're doing.\n",
                "        You have access to the bash tool which allows you to run shell commands.\n",
                "        Each command runs in a fresh, non-persistent shell with a 10 second timeout,\n",
                "        so chain dependent steps in a single command rather than across calls."
            ),
            tools: vec![bash_tool()],
        })
    }

    fn send(&mut self, content: Vec<Value>) -> Res<Vec<ToolCall>> {
        self.messages
            .push(json!({ "role": "user", "content": content }));

        let response = self.stream_request();

        // Any transport/API failure leaves a dangling user message; drop it so a
        // later turn can't resend a half-finished exchange.
        let response = match response {
            Ok(r) => r,
            Err(e) => {
                self.messages.pop();
                return Err(e);
            }
        };

        if response.stop_reason.as_deref() == Some("refusal") {
            // Nothing usable came back; drop the turn so the history stays valid.
            self.messages.pop();
            println!("[The model declined to respond to that request.]");
            return Ok(Vec::new());
        }

        if response.content.is_empty() {
            self.messages.pop();
            println!("[Empty response from the model.]");
            return Ok(Vec::new());
        }

        let tool_calls = response
            .content
            .iter()
            .filter(|b| b["type"] == "tool_use")
            .map(|b| ToolCall {
                id: b["id"].as_str().unwrap_or_default().to_string(),
                name: b["name"].as_str().unwrap_or_default().to_string(),
                input: b["input"].clone(),
            })
            .collect();

        // Append every block verbatim (text, thinking, tool_use). Thinking blocks
        // must be echoed back unchanged or the next turn is rejected.
        self.messages
            .push(json!({ "role": "assistant", "content": response.content }));

        Ok(tool_calls)
    }

    fn request_body(&self) -> Value {
        // Moving cache breakpoint: mark the newest block on an outgoing copy only,
        // so the stored history never accumulates past the 4-breakpoint limit.
        let mut messages = self.messages.clone();
        if let Some(block) = messages
            .last_mut()
            .and_then(|m| m["content"].as_array_mut())
            .and_then(|blocks| blocks.last_mut())
            .and_then(|b| b.as_object_mut())
        {
            block.insert("cache_control".into(), json!({ "type": "ephemeral" }));
        }

        json!({
            "model": self.model,
            "max_tokens": MAX_TOKENS,
            "system": self.system_prompt,
            "messages": messages,
            "tools": self.tools,
            "stream": true,
        })
    }

    fn stream_request(&self) -> Res<StreamedMessage> {
        let resp = self
            .client
            .post(&self.url)
            .header("x-api-key", &self.api_key)
            .header("anthropic-version", ANTHROPIC_VERSION)
            .header("content-type", "application/json")
            .json(&self.request_body())
            .send()?;

        let status = resp.status();
        if !status.is_success() {
            let body = resp.text().unwrap_or_default();
            return Err(format!("APIError: HTTP {status}: {}", body.trim()).into());
        }

        consume_sse(BufReader::new(resp))
    }
}

#[derive(Default, Debug)]
struct StreamedMessage {
    content: Vec<Value>,
    stop_reason: Option<String>,
}

/// A content block under construction: the opening skeleton plus the deltas
/// accumulated so far (block-specific meaning, resolved on `content_block_stop`).
struct BlockAcc {
    value: Value,
    buf: String,
}

/// Reassemble the final message from the SSE stream, printing text as it lands.
fn consume_sse<R: BufRead>(mut reader: R) -> Res<StreamedMessage> {
    let mut blocks: BTreeMap<u64, BlockAcc> = BTreeMap::new();
    let mut msg = StreamedMessage::default();
    let mut started = false;
    let mut line = String::new();

    loop {
        line.clear();
        if reader.read_line(&mut line)? == 0 {
            break;
        }
        let Some(data) = line.trim_end_matches(['\r', '\n']).strip_prefix("data:") else {
            continue; // `event:` lines and blank separators carry nothing we need
        };
        let data = data.trim_start();
        if data.is_empty() {
            continue;
        }

        let event: Value = serde_json::from_str(data)?;
        let index = event["index"].as_u64().unwrap_or(0);

        match event["type"].as_str().unwrap_or_default() {
            "content_block_start" => {
                blocks.insert(
                    index,
                    BlockAcc {
                        value: event["content_block"].clone(),
                        buf: String::new(),
                    },
                );
            }
            "content_block_delta" => {
                let Some(block) = blocks.get_mut(&index) else {
                    continue;
                };
                let delta = &event["delta"];
                match delta["type"].as_str().unwrap_or_default() {
                    // Only visible text is streamed to the terminal, mirroring the
                    // Python SDK's `stream.text_stream`.
                    "text_delta" => {
                        let text = delta["text"].as_str().unwrap_or_default();
                        block.buf.push_str(text);
                        if !started {
                            print!("Agent: ");
                            started = true;
                        }
                        print!("{text}");
                        std::io::stdout().flush()?;
                    }
                    "thinking_delta" => block
                        .buf
                        .push_str(delta["thinking"].as_str().unwrap_or_default()),
                    "input_json_delta" => block
                        .buf
                        .push_str(delta["partial_json"].as_str().unwrap_or_default()),
                    "signature_delta" => {
                        let sig = delta["signature"].as_str().unwrap_or_default();
                        let existing = block.value["signature"].as_str().unwrap_or_default();
                        block.value["signature"] = json!(format!("{existing}{sig}"));
                    }
                    _ => {}
                }
            }
            "content_block_stop" => {
                if let Some(block) = blocks.get_mut(&index) {
                    finalize_block(block)?;
                }
            }
            "message_delta" => {
                if let Some(reason) = event["delta"]["stop_reason"].as_str() {
                    msg.stop_reason = Some(reason.to_string());
                }
            }
            "error" => {
                let err = &event["error"];
                return Err(format!(
                    "APIError: {}: {}",
                    err["type"].as_str().unwrap_or("error"),
                    err["message"].as_str().unwrap_or_default()
                )
                .into());
            }
            "message_stop" => break,
            _ => {} // message_start, ping
        }
    }

    if started {
        println!();
    }

    msg.content = blocks.into_values().map(|b| b.value).collect();
    Ok(msg)
}

/// Fold a finished block's accumulated deltas into its real field.
fn finalize_block(block: &mut BlockAcc) -> Res<()> {
    let buf = std::mem::take(&mut block.buf);
    match block.value["type"].as_str().unwrap_or_default() {
        "text" => block.value["text"] = json!(buf),
        "thinking" => block.value["thinking"] = json!(buf),
        "tool_use" | "server_tool_use" => {
            // An argument-less call streams no partial_json at all.
            block.value["input"] = if buf.trim().is_empty() {
                Value::Object(Map::new())
            } else {
                serde_json::from_str(&buf)?
            };
        }
        _ => {} // redacted_thinking and friends arrive complete
    }
    Ok(())
}

fn handle_tool_call(tool_call: &ToolCall) -> Value {
    let (output_text, is_error) = if tool_call.name != "bash" {
        (format!("Unsupported tool: {}", tool_call.name), true)
    } else if tool_call.input["restart"].as_bool() == Some(true) {
        println!("Restarting bash session");
        ("Bash session restarted.".to_string(), false)
    } else {
        match tool_call.input["command"].as_str() {
            Some(command) => {
                println!("Executing bash command: {command}");
                let (out, err) = execute_bash(command);
                println!("Bash output:\n{out}");
                (out, err)
            }
            None => (
                "Error: no 'command' provided to the bash tool.".to_string(),
                true,
            ),
        }
    };

    json!({
        "type": "tool_result",
        "tool_use_id": tool_call.id,
        "content": [{ "type": "text", "text": output_text }],
        "is_error": is_error,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sse(events: &[Value]) -> String {
        events
            .iter()
            .map(|e| format!("event: {}\ndata: {e}\n\n", e["type"].as_str().unwrap()))
            .collect()
    }

    /// A thinking block must survive with its signature, a tool_use's arguments
    /// must reassemble from arbitrarily-split JSON fragments, and text is text.
    #[test]
    fn reassembles_mixed_blocks_verbatim() {
        let stream = sse(&[
            json!({"type": "message_start", "message": {"content": []}}),
            json!({"type": "content_block_start", "index": 0,
                   "content_block": {"type": "thinking", "thinking": "", "signature": ""}}),
            json!({"type": "content_block_delta", "index": 0,
                   "delta": {"type": "thinking_delta", "thinking": "let me "}}),
            json!({"type": "content_block_delta", "index": 0,
                   "delta": {"type": "thinking_delta", "thinking": "check"}}),
            json!({"type": "content_block_delta", "index": 0,
                   "delta": {"type": "signature_delta", "signature": "abc123"}}),
            json!({"type": "content_block_stop", "index": 0}),
            json!({"type": "content_block_start", "index": 1,
                   "content_block": {"type": "text", "text": ""}}),
            json!({"type": "content_block_delta", "index": 1,
                   "delta": {"type": "text_delta", "text": "Running it."}}),
            json!({"type": "content_block_stop", "index": 1}),
            json!({"type": "content_block_start", "index": 2,
                   "content_block": {"type": "tool_use", "id": "tu_1", "name": "bash", "input": {}}}),
            json!({"type": "content_block_delta", "index": 2,
                   "delta": {"type": "input_json_delta", "partial_json": "{\"comm"}}),
            json!({"type": "content_block_delta", "index": 2,
                   "delta": {"type": "input_json_delta", "partial_json": "and\": \"ls -la\"}"}}),
            json!({"type": "content_block_stop", "index": 2}),
            json!({"type": "message_delta", "delta": {"stop_reason": "tool_use"}}),
            json!({"type": "message_stop"}),
        ]);

        let msg = consume_sse(BufReader::new(stream.as_bytes())).unwrap();

        assert_eq!(msg.stop_reason.as_deref(), Some("tool_use"));
        assert_eq!(msg.content.len(), 3);
        // Order must follow the `index`, not arrival order.
        assert_eq!(msg.content[0]["thinking"], "let me check");
        assert_eq!(msg.content[0]["signature"], "abc123");
        assert_eq!(msg.content[1]["text"], "Running it.");
        assert_eq!(msg.content[2]["input"]["command"], "ls -la");
        assert_eq!(msg.content[2]["id"], "tu_1");
    }

    #[test]
    fn argumentless_tool_use_gets_empty_object_not_null() {
        let stream = sse(&[
            json!({"type": "content_block_start", "index": 0,
                   "content_block": {"type": "tool_use", "id": "t", "name": "bash", "input": {}}}),
            json!({"type": "content_block_stop", "index": 0}),
            json!({"type": "message_stop"}),
        ]);
        let msg = consume_sse(BufReader::new(stream.as_bytes())).unwrap();
        assert_eq!(msg.content[0]["input"], json!({}));
    }

    #[test]
    fn surfaces_mid_stream_error_events() {
        let stream = sse(&[
            json!({"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}}),
        ]);
        let err = consume_sse(BufReader::new(stream.as_bytes())).unwrap_err();
        assert!(err.to_string().contains("overloaded_error"), "{err}");
    }

    #[test]
    fn cache_breakpoint_marks_only_the_newest_block() {
        let mut llm = Llm::new("m").unwrap();
        llm.messages
            .push(json!({"role": "user", "content": [{"type": "text", "text": "one"}]}));
        llm.messages
            .push(json!({"role": "assistant", "content": [{"type": "text", "text": "two"}]}));
        llm.messages.push(json!({"role": "user", "content": [
            {"type": "text", "text": "three"}, {"type": "text", "text": "four"}]}));

        let body = llm.request_body();
        let msgs = body["messages"].as_array().unwrap();
        assert_eq!(
            msgs[2]["content"][1]["cache_control"],
            json!({"type": "ephemeral"})
        );
        assert!(msgs[2]["content"][0].get("cache_control").is_none());
        assert!(msgs[0]["content"][0].get("cache_control").is_none());
        // Crucially, the stored history stays clean so breakpoints never pile up.
        assert!(llm.messages[2]["content"][1].get("cache_control").is_none());
    }

    #[test]
    fn bash_captures_streams_and_exit_code() {
        let (out, err) = execute_bash("echo hi; echo oops >&2; exit 3");
        assert!(!err);
        assert!(out.contains("STDOUT:\nhi\n"), "{out}");
        assert!(out.contains("STDERR:\noops\n"), "{out}");
        assert!(out.ends_with("EXIT CODE: 3"), "{out}");
    }

    #[test]
    fn bash_times_out_without_hanging() {
        let started = std::time::Instant::now();
        let (out, err) = execute_bash("sleep 30");
        assert!(err);
        assert!(out.contains("timed out"), "{out}");
        assert!(
            started.elapsed() < Duration::from_secs(20),
            "did not return promptly"
        );
    }

    /// A command that outstrips the OS pipe buffer must not deadlock.
    #[test]
    fn bash_handles_output_larger_than_pipe_buffer() {
        let (out, err) = execute_bash("head -c 400000 /dev/zero | tr '\\0' 'x'");
        assert!(!err, "{out}");
        assert!(out.matches('x').count() == 400_000);
    }

    #[test]
    fn tool_result_shape_matches_api_contract() {
        let call = ToolCall {
            id: "tu_9".into(),
            name: "bash".into(),
            input: json!({"command": "echo hey"}),
        };
        let result = handle_tool_call(&call);
        assert_eq!(result["type"], "tool_result");
        assert_eq!(result["tool_use_id"], "tu_9");
        assert_eq!(result["is_error"], false);
        assert!(result["content"][0]["text"]
            .as_str()
            .unwrap()
            .contains("hey"));
    }

    #[test]
    fn restart_is_acknowledged_without_running_anything() {
        let call = ToolCall {
            id: "t".into(),
            name: "bash".into(),
            input: json!({"restart": true}),
        };
        let result = handle_tool_call(&call);
        assert_eq!(result["is_error"], false);
        assert_eq!(result["content"][0]["text"], "Bash session restarted.");
    }
}
