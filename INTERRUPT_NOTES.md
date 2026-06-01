# Human-in-the-loop interrupts — full implementation log

End-to-end log of adding human-in-the-loop (HITL) approval / reject / edit before every tool call in the `agent-langgraph` template. Backend: `langchain.agents.create_agent` with `interrupt_before=["tools"]`. Frontend: a dedicated `/interrupt` page in the cloned `e2e-chatbot-app-next` React app, talking to the existing Express `/invocations` proxy.

## TL;DR

- Backend `create_agent` now uses `checkpointer=InMemorySaver()` + `interrupt_before=["tools"]`. Resume protocol uses `request.custom_inputs.action ∈ {"approve","reject","edit"}` plus `thread_id` and (for edit/reject) `tool_call_id`/`edited_args`.
- A new React page at `http://localhost:3001/interrupt` drives this end-to-end with an approve/reject/edit card that pauses the stream and shows the proposed tool call as editable JSON.
- A second tool `add(a, b)` was added so the Edit flow has meaningful arguments to change. Verified `add(5,7)` → edit to `{a:100, b:200}` → tool returns `300.0` → agent reports `300.0`.
- 7 visual checkpoints in `screenshots/`.

## Files touched

| File | Type | Lines | Purpose |
|---|---|---|---|
| `agent_server/agent.py` | edit | 187 (was 88) | Imports `InMemorySaver`, `AIMessage`, `ToolMessage`, `json`, `uuid`. Adds module-level `_checkpointer`. Passes `checkpointer`, `interrupt_before=["tools"]`, and `system_prompt` to `create_agent`. New `_resolve_thread_id` helper. `add(a, b)` tool. `stream_handler` branches on `custom_inputs.action`. |
| `agent_server/utils.py` | edit | 66 (was 65) | One-line `isinstance(node_data, dict)` guard in `process_agent_astream_events` to skip the `__interrupt__` update payload (tuple, not dict). |
| `e2e-chatbot-app-next/server/src/index.ts` | edit | 241 (same) | One-line bug fix in the `/invocations` proxy: `delete forwardHeaders['content-length']` instead of `= undefined` (undici rejects `undefined` header values). |
| `e2e-chatbot-app-next/client/src/App.tsx` | edit | 41 (was 39) | Imports `InterruptPage`, registers `<Route path="/interrupt">` as a sibling of `<RootLayout>` so the demo page skips the chat-app's auth/session/DB shell. |
| `e2e-chatbot-app-next/client/src/pages/InterruptPage.tsx` | new | 440 | Dedicated page: chat input + stream parser + approve/reject/edit card. Reuses existing `Button`, `cn`, Lucide icons, Tailwind palette. |
| `INTERRUPT_NOTES.md` | new | this file | This log. |
| `screenshots/` | new | 7 images | Visual proof of each flow (see below). |

No new dependencies in `pyproject.toml` or `package.json`. `langgraph.checkpoint.memory.InMemorySaver` ships with `langgraph`; React/Tailwind/Radix/Lucide were already present.

## How the interrupt protocol works

### Backend resume contract

The MLflow `AgentServer` `/invocations` endpoint accepts `ResponsesAgentRequest`. We use the existing `custom_inputs` dict on that request to carry the resume signal:

```jsonc
// New query
{
  "input": [{"role": "user", "content": "..."}],
  "stream": true,
  "custom_inputs": { "thread_id": "t-uuid" }
}

// Approve the pending tool call (run it as-proposed)
{
  "input": [],
  "stream": true,
  "custom_inputs": { "thread_id": "t-uuid", "action": "approve" }
}

// Reject (the agent will produce a graceful follow-up)
{
  "input": [],
  "stream": true,
  "custom_inputs": { "thread_id": "t-uuid", "action": "reject", "tool_call_id": "call_…" }
}

// Edit args before running
{
  "input": [],
  "stream": true,
  "custom_inputs": {
    "thread_id": "t-uuid", "action": "edit",
    "tool_call_id": "call_…",
    "edited_args": { "a": 100, "b": 200 }
  }
}
```

Inside `stream_handler` (`agent_server/agent.py`):

- **No action** → `agent.astream(input=messages, config={"configurable": {"thread_id": tid}}, stream_mode=["updates", "messages"])`. The graph pauses before tools because of `interrupt_before=["tools"]`. Stream emits the `function_call` event then ends with `[DONE]`.
- **`approve`** → `agent.astream(None, config, …)`. Resumes the paused state; runs the pending tool; agent node speaks; `[DONE]`.
- **`edit`** → `agent.aget_state(config)`; build a patched `AIMessage` (same `id`!) with `tool_calls[i].args` replaced for the matching `tool_call_id`; **also** mirror the patch into `additional_kwargs["tool_calls"][i].function.arguments` as a JSON string (the Databricks/OpenAI-style mirror is what the ToolNode actually reads when present); `agent.aupdate_state(config, {"messages": [patched]})`; then resume with `astream(None, config, …)`.
- **`reject`** → build `ToolMessage(content="User rejected this tool call.", tool_call_id=…)` for each pending call; `agent.aupdate_state(config, {"messages": denials}, as_node="tools")`. The crucial bit is `as_node="tools"` — the graph routes as if the tools node produced those messages, so the actual tool execution is skipped. Then `astream(None, config, …)`.

### Client pause detection

The frontend never receives an explicit "paused" event. The signal is purely the shape of the stream: a `function_call` `response.output_item.done` event arrives, then `[DONE]` arrives without a matching `function_call_output`. That unmatched `function_call` is the pending call — render the approval card with it.

This kept the wire protocol unchanged (no new event types in the MLflow `ResponsesAgentStreamEvent` taxonomy).

## Tool surface

```python
@tool
def get_current_time() -> str:
    """Get the current date and time."""
    return datetime.now().isoformat()

@tool
def add(a: float, b: float) -> float:
    """Add two numbers and return the sum."""
    return a + b
```

`add` was added specifically so the Edit flow has arguments to change. The original template only shipped `get_current_time` which takes no arguments — editing `{}` to `{}` was uninteresting.

## Gotchas hit during execution (chronological, with fixes)

### 1. Stray `'tuple' object has no attribute 'get'` event on pause

**Symptom**: The first time the agent paused, the stream emitted `data: {"error": "'tuple' object has no attribute 'get'"}` before `[DONE]`.

**Cause**: LangGraph emits a final `("updates", {"__interrupt__": (Interrupt(...),)})` event when interrupting. The template's `process_agent_astream_events` calls `node_data.get("messages", [])` on each value of `event[1]`, and the value here is the tuple `(Interrupt(...),)`, not a dict.

**Fix**: `agent_server/utils.py` — one defensive line:

```python
for node_data in event[1].values():
    if not isinstance(node_data, dict):
        continue  # e.g. __interrupt__ payload is a tuple of Interrupt objects
    if len(node_data.get("messages", [])) > 0:
        ...
```

### 2. Express `/invocations` proxy returns HTTP 502 (`fetch failed`)

**Symptom**: curl direct to `:8001` worked; curl through the proxy at `:3001/invocations` returned 502 with `{"error":"Proxy error","message":"fetch failed"}`.

**Cause**: In the cloned `e2e-chatbot-app-next/server/src/index.ts:69`, the proxy did:

```ts
const forwardHeaders = { ...req.headers } as Record<string, string>;
forwardHeaders['content-length'] = undefined;
```

The `as Record<string, string>` cast hides the type error; at runtime undici's fetch throws `InvalidArgumentError: invalid content-length header` because it rejects any header whose literal value is `undefined`.

**Fix**: `delete forwardHeaders['content-length']`. Rebuilt `server/dist/` with `npm run build:server`.

### 3. React-side edit looked ignored — but was firing as "approve"

**Symptom**: User clicks Edit, modifies JSON, clicks Save & approve. Tool output came back identical to the original args.

**Cause**: `decide()` in `InterruptPage.tsx` was typed `action: 'approve' | 'reject'`. The `onEditSave` handler called `decide('approve', editedArgs)`. The backend's `if action == "edit"` branch never ran — it fell through to plain approve.

**Fix**: widened the type to `'approve' | 'reject' | 'edit'` and changed `onEditSave` to `decide('edit', args)`. Rebuilt client.

### 4. Backend edit branch wasn't reaching the tool node

**Symptom**: After fix #3, the backend hit the edit branch but the tool still ran with the original args.

**Cause**: The patched `AIMessage` had updated `.tool_calls` (the LangChain-typed list of dicts), but the message was reconstructed with `additional_kwargs=last.additional_kwargs` — and that dict still contained the original OpenAI-style raw tool_calls under `additional_kwargs["tool_calls"][i].function.arguments` (JSON string). For `ChatDatabricks`-emitted messages the ToolNode resolves arguments from the raw `additional_kwargs` mirror when present, so my patch on `tool_calls` was silently overridden.

**Fix**: in `agent.py`, mirror the patch into both places:

```python
patched_tool_calls = [... new args ...]                  # LangChain-typed list
patched_extra = dict(last.additional_kwargs or {})
if isinstance(patched_extra.get("tool_calls"), list):
    patched_extra["tool_calls"] = [
        {**raw, "function": {**(raw.get("function") or {}),
                              "arguments": json.dumps(edited_args)}}
        if (target_id is None or raw.get("id") == target_id) else raw
        for raw in patched_extra["tool_calls"]
    ]
patched = AIMessage(id=last.id, content=last.content,
                    tool_calls=patched_tool_calls, additional_kwargs=patched_extra)
await agent.aupdate_state(config, {"messages": [patched]})
```

### 5. React state clobbered prior tool_call on continuation

**Symptom**: After a resume (approve/edit), if the agent re-proposed a new tool call in the same turn, the prior tool_call + its output disappeared from the rendered history.

**Cause**: `runStream` initialized `newToolCalls: ToolCall[] = []` and `newToolOutputs: ToolOutput[] = []` fresh each call. The `setTurns` updates then replaced the existing turn's lists with just the new items.

**Fix**: seed both arrays from the existing assistant turn at the start of `runStream`:

```ts
const prevAssistant = turns[turns.length - 1];
const isContinuation = prevAssistant?.role === 'assistant';
const newToolCalls: ToolCall[] = isContinuation ? [...(prevAssistant.toolCalls ?? [])] : [];
const newToolOutputs: ToolOutput[] = isContinuation ? [...(prevAssistant.toolOutputs ?? [])] : [];
let assistantText = isContinuation ? (prevAssistant.text ?? '') : '';
```

### 6. UI still showed the original args after a successful edit

**Symptom**: Tool output `300.0` was correct, but the rendered tool-call row still read `args: {"a": 5, "b": 7}` — confusing because it didn't match what the user actually approved.

**Cause**: The `tc.arguments` string in the React state was the value the LLM originally streamed. We were editing the backend graph state, but never the frontend's display value.

**Fix**: in `decide('edit', editedArgs)`, before firing the resume request, patch the local turn's `toolCalls[]` so the matching `tc.arguments` reflects `JSON.stringify(editedArgs)`:

```ts
if (action === 'edit' && editedArgs !== undefined) {
  const newArgs = JSON.stringify(editedArgs);
  setTurns((prev) => { /* map turn.toolCalls and replace the matching tc.arguments */ });
}
```

### 7. LLM ignored the tool result and reported its own math

**Symptom**: Prompt: *"add 5 and 7 using the add tool"*. User edits args to `{a:100, b:200}`, approves. Tool returns `300.0`. The assistant replies `"12"`.

**Cause**: LLM behavior, not a bug. When the tool result didn't match the user's literal request, the model trusted its own arithmetic and replied with `5 + 7 = 12`.

**Fix**: added a one-line `system_prompt` to `create_agent`:

```python
system_prompt=(
    "You have access to tools. When you call a tool, ALWAYS use the value "
    "the tool returned as the source of truth, even if it differs from "
    "what you expected. Report that exact tool result in your reply rather "
    "than computing or guessing the answer yourself."
)
```

After this, the same prompt → edited args → tool returns `300.0` → assistant says *"The add tool returned **300.0**."*

### 8. Self-correcting agent loop on deterministic prompts (NOT fixed — by design)

**Symptom**: With a very specific prompt like *"compute 1234567.5 + 9876543.25"*, after the user edits args and approves, the agent will sometimes self-correct: tool returns the edited value, agent sees it doesn't satisfy the user's literal request, loops back to the agent node, proposes the tool *again* with the original arguments — and the user is prompted to approve a second time.

**Status**: This is correct ReAct behavior. The system_prompt from fix #7 nudges the agent to trust tool outputs, but a determined LLM can still loop on a strongly-pinned prompt. The demo uses looser prompts (`"add 5 and 7 using the add tool"` or `"use the add tool with any two numbers"`) to avoid it. Documented here but intentionally not "fixed" — the alternative would be adding `interrupt_after=["agent"]` or a custom routing condition, which is a much bigger change.

## Best practices

- **Module-level checkpointer.** One `InMemorySaver` at import time. A per-request checkpointer would defeat the purpose. Production swaps to `AsyncPostgresSaver`/Lakebase/etc.
- **Stable `thread_id` per chat session, not per request.** Treat it like a conversation ID. The frontend generates one UUID on mount and reuses it for every initial query and every resume.
- **Detect pause from stream shape, not a special event.** An unmatched `function_call` at `[DONE]` time is the pause. Keeps the MLflow `AgentServer` wire format pristine.
- **Use `as_node="tools"` to inject a denial.** Otherwise the tools node re-executes the pending call after the synthetic `ToolMessage` is appended.
- **Edit by replacing the same-id AIMessage AND patching both `tool_calls` and `additional_kwargs["tool_calls"]`.** Different LangChain code paths read from different fields; mirror both to be safe.
- **Skip non-dict node payloads.** The `__interrupt__` update is one such payload; future LangGraph payload shapes might add more.
- **Add a "trust the tool" system prompt for HITL demos.** Otherwise the LLM may override the tool result with its own math if the user's prompt pins specific values.
- **Update displayed args in the UI when the user edits.** Otherwise the rendered history shows the LLM's original args even though the tool ran with edited ones, which feels broken.
- **Don't reach for `Command(resume=...)`.** That's the newer `interrupt()` (function-based) pattern. We use boundary-based `interrupt_before`, which resumes by passing `None` as the next `astream` input. There's no value to feed back in.
- **One stable `thread_id` per page mount.** Reloading the page intentionally starts a fresh thread. This makes session boundaries crisp and lets you re-test cleanly.

## Why a dedicated `/interrupt` page rather than wiring into the existing chat

The cloned `e2e-chatbot-app-next` chat UI at `/api/chat` calls Databricks serving endpoints directly via Vercel AI SDK's `streamText()` — it never touches the LangGraph agent at `agent_server/`. The two systems are independent; the `/invocations` Express proxy was plumbed but unused by the existing React routes.

Two paths existed:

- (A) **Rewrite `server/src/routes/chat.ts`** to call `/invocations` instead of `streamText()` and translate LangGraph's MLflow event format into the Vercel AI SDK `dynamic-tool` parts that the existing `McpApprovalActions` UI consumes. Dozens of edits to a complex file plus DB/session/auth in play.
- (B) **Add a dedicated page** that talks straight to `/invocations` with a small purpose-built UI. ~440 lines in one new file, +2 lines in `App.tsx`.

We chose B. The visual language (amber pending → green approve → red reject, Lucide shield icons, Radix Button) deliberately echoes the existing `McpApprovalActions` component so the demo looks at home in the app.

## Verification (Chrome DevTools MCP)

All seven screenshots are in `screenshots/` at the template root:

| # | File | What it shows |
|---|---|---|
| 1 | `01-paused-approval-card.png` | Initial query, stream paused, approval card visible with `tool: get_current_time` and amber banner |
| 2 | `02-approved-result.png` | After Approve: tool ran, output `2026-05-31T11:48:20…`, assistant text streamed |
| 3 | `03-rejected-graceful-response.png` | After Reject: assistant replies *"the time lookup tool was rejected"* without invoking the tool |
| 4 | `04-edit-mode.png` | Edit clicked: textarea opens with pretty-printed JSON args |
| 5 | `05-edit-resumed.png` | Edited args saved, tool ran, result streamed |
| 6 | `06-edit-add-tool-applied.png` | With `add` tool, edited `7+13` → `999+1` → tool output `1000.0`, assistant *"I used add(999, 1) and got 1000"* |
| 7 | `07-edit-add-tool-fixed.png` | Final fix: prompt *"add 5 and 7"*, edited to `{a:100, b:200}`, tool returned `300.0`, **UI shows edited args** `{"a":100,"b":200}`, **assistant says** *"The add tool returned **300.0**."* |

Smoke-tested via curl at every backend change before driving the browser:

```bash
# Initial — pauses at function_call
curl -X POST http://localhost:3001/invocations -H 'Content-Type: application/json' \
  -d '{"input":[{"role":"user","content":"add 5 and 7 using the add tool"}],
       "stream":true,"custom_inputs":{"thread_id":"t-demo"}}'

# Approve — runs tool, streams assistant reply
curl -X POST http://localhost:3001/invocations -H 'Content-Type: application/json' \
  -d '{"input":[],"stream":true,
       "custom_inputs":{"thread_id":"t-demo","action":"approve"}}'

# Reject
curl -X POST http://localhost:3001/invocations -H 'Content-Type: application/json' \
  -d '{"input":[],"stream":true,
       "custom_inputs":{"thread_id":"t-demo","action":"reject","tool_call_id":"call_…"}}'

# Edit
curl -X POST http://localhost:3001/invocations -H 'Content-Type: application/json' \
  -d '{"input":[],"stream":true,
       "custom_inputs":{"thread_id":"t-demo","action":"edit",
                        "tool_call_id":"call_…","edited_args":{"a":100,"b":200}}}'
```

Network panel from the last successful Chrome DevTools run: every `POST /invocations` returned `200`, zero console errors.

## Running the demo locally

Assuming you're inside `app-templates/agent-langgraph/` with `.env` configured (the original deployment plan covers this):

```bash
# Start backend + Express + React (production-built)
uv run start-app --port 8001
# Backend listens on :8001, Express + React on :3001
```

Then open `http://localhost:3001/interrupt` and try:

- *"what time is it?"* → exercises `get_current_time` (no args)
- *"add 5 and 7 using the add tool"* → exercises `add(a, b)` with editable args
- *"use the add tool with any two numbers"* → looser prompt; agent picks; user edits without conflict

Iteration loop after changes:

| Changed | What to do |
|---|---|
| `agent_server/*.py` | Kill backend PID on `:8001`, restart `uv run start-app --port 8001` |
| `client/src/**` | `cd e2e-chatbot-app-next && npm run build:client` (Express serves new dist immediately, no restart) |
| `server/src/**` | `npm run build:server` then kill the node PID on `:3001` and re-run `uv run start-app …` |

## Out of scope (still)

- Persistent checkpointer (Postgres / Lakebase) — local dev only.
- Multiple concurrent tool calls in one assistant turn — the page detects only the most recent unmatched `function_call`. Extending to a list of pending calls is mechanical.
- Re-pointing the main chat UI (`/api/chat`) at the LangGraph backend so the polished `McpApprovalActions` banner also shows there.
- Bundling/deploying to Databricks Apps via `databricks bundle deploy`.
- Eliminating the self-correcting agent loop on deterministic prompts (would require `interrupt_after=["agent"]` or a custom routing condition; not minimal).
