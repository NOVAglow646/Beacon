# VLMEvalKit-Style Code Sandbox Agent Loop

## Goal

This note is for implementing a **VLMEvalKit-style code sandbox loop inside verl**, not a generic function-calling demo.

The target is a rollout-time agent loop with all of the following properties:

- multi-turn stateful code execution
- image references with stable symbolic ids
- a text protocol built around `<tool_call>`, `<tool_response>`, `<observation>`, and `<answer>`
- notebook-style incremental Python execution within one sample / one retry
- fallback when the model does not end with a valid `<answer>`
- traceable rollout logs for later debugging

The most important conclusion is:

> In verl, the correct foundation is **custom AgentLoop + multi-turn rollout + optional Sandbox Fusion backend**.  
> Do **not** treat this as a plain `BaseTool` task, and do **not** assume Sandbox Fusion already implements the VLMEvalKit protocol for you.

## Requirement Baseline

The VLMEvalKit-style behavior we need to preserve is:

1. The model emits a text protocol:
   - `<tool_call>...</tool_call>`
   - `<tool_response>...</tool_response>`
   - `<observation>...</observation>`
   - `<answer>...</answer>`
2. The host extracts Python from `<tool_call>` and executes it.
3. Execution results are appended back into the rollout context.
4. Original images are exposed as stable refs such as `q0`, `q1`, ...
5. Generated images are registered as `g0`, `g1`, ... and can be reused later.
6. The sandbox exposes `get_image(ref)`.
7. The same sample in the same retry shares one execution context, so code behaves like a notebook.
8. The final answer is extracted from `<answer>`, with a fallback path if parsing fails.
9. The full trajectory is observable for debugging and training analysis.

## What To Read First

These official docs are the right starting point:

1. [Agent Loop](https://verl.readthedocs.io/en/latest/advance/agent_loop.html)
2. [Multi-turn Rollout Support](https://verl.readthedocs.io/en/latest/sglang_multiturn/multiturn.html)
3. [Sandbox Fusion Tool Integration](https://verl.readthedocs.io/en/latest/sglang_multiturn/sandbox_fusion.html)
4. [Agentic RL Training](https://verl.readthedocs.io/en/latest/start/agentic_rl.html)
5. [Sandbox Fusion Example](https://verl.readthedocs.io/en/latest/examples/sandbox_fusion_example.html)

Local code paths that matter most in this repo:

- `verl/experimental/agent_loop/agent_loop.py`
- `verl/experimental/agent_loop/tool_agent_loop.py`
- `verl/experimental/agent_loop/tool_parser.py`
- `verl/tools/base_tool.py`
- `verl/tools/sandbox_fusion_tools.py`
- `verl/workers/config/rollout.py`
- `verl/utils/dataset/rl_dataset.py`
- `tests/experimental/agent_loop/test_basic_agent_loop.py`
- `tests/experimental/agent_loop/test_multi_modal.py`
- `examples/sglang_multiturn/config/retool_multiturn_grpo.yaml`
- `examples/sglang_multiturn/config/tool_config/sandbox_fusion_tool_config.yaml`

## What verl Official Docs Actually Cover

| Need | Most relevant official doc | Covered directly? | Takeaway |
| --- | --- | --- | --- |
| multi-turn rollout inside actor rollout | Agent Loop, Multi-turn Rollout Support | yes | build on official infra |
| code sandbox execution during rollout | Sandbox Fusion Tool Integration | yes | official backend direction exists |
| tool response enters trajectory but is not learned as model output | Agent Loop | yes | use `response_mask` |
| tool registration and multimodal tool response | Multi-turn Rollout Support | yes | `BaseTool` and `ToolResponse` exist |
| async rollout and agent training basics | Agentic RL Training | yes | `return_raw_chat=True` and `rollout.mode=async` matter |
| `qN/gN` image refs | none | no | must implement |
| `get_image(ref)` | none | no | must implement |
| `<tool_call>/<tool_response>/<observation>/<answer>` protocol | none | no | must implement |
| notebook-style final-expression return value | none | no | must implement |
| shared Python session for one sample / one retry | partly hinted by `instance_id` | partial | semantics must be designed locally |
| generated-image auto-registration as `gN` | none | no | must implement |
| fallback to plain answer | none | no | must implement |
| rollout trace tailored to this protocol | partial | partial | reuse trace infra, add custom fields |

## Repository Reality Check

The official docs are directionally right, but the current repo has a few details Codex should not miss.

### 1. Use the repo's real config surface

Official prose mentions `tools_config_file` and `interaction_config_file`, but the current repo implementation uses:

- `actor_rollout_ref.rollout.multi_turn.enable`
- `actor_rollout_ref.rollout.multi_turn.tool_config_path`
- `actor_rollout_ref.rollout.multi_turn.interaction_config_path`

The actual dataclass is `MultiTurnConfig` in `verl/workers/config/rollout.py`.

### 2. Built-in `tool_agent` already proves two important things

`ToolAgentLoop` in `verl/experimental/agent_loop/tool_agent_loop.py` already shows that verl can:

- run multi-turn generation inside `AgentLoopBase.run()`
- parse tool calls and inject tool responses back into the prompt
- mark model tokens with `response_mask=1`
- mark tool-response tokens with `response_mask=0`
- pass multimodal tool outputs forward by appending images into runtime image data

This is the main reusable foundation.

### 3. Built-in `tool_agent` is still not enough for VLMEvalKit semantics

The current `_call_tool()` flow in `ToolAgentLoop` does:

1. `tool.create()`
2. `tool.execute()`
3. `tool.release()`

for each tool call.

That means the built-in tool lifecycle is **per call**, not a persistent notebook session for one retry.

### 4. Current Sandbox Fusion integration is stateless from our perspective

`verl/tools/sandbox_fusion_tools.py` currently returns text from remote execution, but it does **not** provide:

- persistent Python globals across turns
- `qN/gN` refs
- `get_image(ref)`
- final-expression notebook semantics
- generated-image registration
- `<observation>` ordering guarantees

So Sandbox Fusion should be treated as an **execution backend**, not as the complete agent protocol.

### 5. Multimodal support exists, but not symbolic image refs

`ToolResponse(image=[...])` is supported and tested in `tests/experimental/agent_loop/test_multi_modal.py`.

However, the current multimodal path pushes images forward as processor/chat-template inputs. It does **not** expose stable symbolic handles like `q0` or `g1` to the model by default.

### 6. Tool parsing support is format-based

Current parsers live in `verl/experimental/agent_loop/tool_parser.py` and include:

- `hermes`
- `gpt-oss`
- `qwen3_coder`

If the desired protocol stays compatible with Hermes-style `<tool_call>{...}</tool_call>`, we can reuse that parser. If not, we should add a dedicated parser or bypass the stock parser and parse inside a custom loop.

## Recommended Architecture

The cleanest design is:

```text
Custom AgentLoopBase.run()
  -> build messages and runtime refs
  -> generate model tokens
  -> parse <tool_call>
  -> execute sandbox code
  -> append <tool_response>
  -> require / parse <observation>
  -> continue next turn
  -> extract <answer>
  -> fallback if needed
  -> assemble AgentLoopOutput
```

Recommended modules:

### `CodeExecutionPromptBuilder`

Responsibilities:

- build the system prompt for the code-execution agent
- inject currently available refs such as `q0`, `q1`, `g0`, ...
- preserve the protocol contract and behavior constraints

### `RuntimeImageRegistry`

Responsibilities:

- assign `qN` to original question images
- assign `gN` to generated images
- maintain `ref -> path/object` mapping
- support `resolve(ref)` and `list_refs()`

Suggested interface:

```python
register_question_images(image_paths) -> dict[str, str]
register_generated_image(path_or_image) -> str
resolve(ref) -> Any
list_refs() -> list[str]
```

### `SandboxSessionExecutor`

Responsibilities:

- execute Python code with timeout and safety checks
- keep one execution context per sample / per retry
- provide `get_image(ref)` inside the sandbox
- implement notebook-style "last expression is the return value"
- detect image outputs and register them as new `gN`

This can start as a local implementation and later delegate the execution step to Sandbox Fusion.

### `VLMEvalStyleAgentLoop`

Responsibilities:

- inherit from `AgentLoopBase`
- own the whole text protocol state machine
- manage retries and fallback
- build `AgentLoopOutput`
- set `response_mask=1` for model tokens
- set `response_mask=0` for injected tool-response / observation-side tokens

### `TraceLogger`

Responsibilities:

- record assistant text per turn
- record parsed tool calls
- record sandbox outputs
- record registered `qN/gN`
- record final answer and fallback reason
- optionally feed existing rollout trace backends

## Why Not Just Extend `BaseTool`

Using only `BaseTool.execute()` is too narrow for this task.

It is fine for conventional tool calling, but this project also needs:

- strict text-protocol control
- retry-scoped session state
- symbolic image refs
- notebook-style semantics
- fallback logic
- custom answer extraction

Once these are required together, the outer state machine belongs in a custom `AgentLoop`, not in a single tool class.

## Implementation Order

1. First make the async multi-turn agent loop path run end to end.
   - `data.return_raw_chat=True`
   - `actor_rollout_ref.rollout.mode=async`
   - `actor_rollout_ref.rollout.multi_turn.enable=True`
2. Add a minimal custom agent loop that can:
   - generate once
   - parse one `<tool_call>`
   - execute code
   - append `<tool_response>`
   - generate again
   - extract `<answer>`
3. Add `qN/gN` and `get_image(ref)`.
4. Add shared sandbox session per sample / retry.
5. Add fallback, error handling, and trace fields.
6. Only after the protocol is stable, consider swapping the local executor with Sandbox Fusion.

## Minimal Config Direction

Use the repo's real config shape, not the simplified prose-only variant:

```yaml
data:
  return_raw_chat: true
  return_multi_modal_inputs: false

actor_rollout_ref:
  rollout:
    mode: async
    name: sglang
    multi_turn:
      enable: true
      format: hermes
      tokenization_sanity_check_mode: ignore_strippable
    agent:
      default_agent_loop: vlmeval_code_sandbox
      agent_loop_config_path: /path/to/vlmeval_agent_loop.yaml
```

Example custom agent-loop registration file:

```yaml
- name: vlmeval_code_sandbox
  _target_: your_package.vlmeval_agent_loop.VLMEvalStyleAgentLoop
```

If the dataset explicitly carries `agent_name`, set it to `vlmeval_code_sandbox`. Otherwise, set `default_agent_loop` accordingly.

## Qwen3 / Qwen3-VL Caveat

The official multi-turn docs explicitly warn that Qwen/QwQ-32B and Qwen3-family templates may strip or rewrite reasoning content during rendering. For a protocol that depends on exact tag ordering, this is a real risk.

Practical guidance:

- validate tokenization with multi-turn data before training
- keep `tokenization_sanity_check_mode` on during bring-up
- do not assume a flat reconstructed chat history matches turn-by-turn generated token ids
- if needed, prefer a custom loop that preserves generated token boundaries instead of repeatedly rebuilding messages from text alone

## Final Recommendation For Codex

Codex should follow this rule of thumb:

> Reuse verl for **agent-loop infrastructure, async rollout, response masking, multimodal tool plumbing, and optional Sandbox Fusion backend**.  
> Implement **VLMEvalKit protocol semantics, image refs, session context, notebook execution behavior, fallback, and trace fields** in a custom agent loop stack.

In short:

- do not stop at `BaseTool`
- do not assume Sandbox Fusion already solves the protocol layer
- center the implementation on a custom `AgentLoopBase` subclass
