import json
import logging
import uuid
from datetime import datetime
from typing import AsyncGenerator, Optional

import mlflow
from databricks.sdk import WorkspaceClient
from databricks_langchain import ChatDatabricks, DatabricksMCPServer, DatabricksMultiServerMCPClient
from langchain.agents import create_agent
from langchain.messages import AIMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from mlflow.genai.agent_server import invoke, stream
from mlflow.types.responses import (
    ResponsesAgentRequest,
    ResponsesAgentResponse,
    ResponsesAgentStreamEvent,
    to_chat_completions_input,
)

from agent_server.utils import (
    get_databricks_host_from_env,
    get_session_id,
    get_user_workspace_client,
    process_agent_astream_events,
)

logger = logging.getLogger(__name__)
mlflow.langchain.autolog()
logging.getLogger("mlflow.utils.autologging_utils").setLevel(logging.ERROR)
sp_workspace_client = WorkspaceClient()

# Process-wide checkpointer so interrupt_before pauses can be resumed across requests.
# Local-dev only; production should use AsyncPostgresSaver / similar.
_checkpointer = InMemorySaver()


@tool
def get_current_time() -> str:
    """Get the current date and time."""
    return datetime.now().isoformat()


@tool
def add(a: float, b: float) -> float:
    """Add two numbers and return the sum."""
    return a + b


def init_mcp_client(workspace_client: WorkspaceClient) -> DatabricksMultiServerMCPClient:
    host_name = get_databricks_host_from_env()
    return DatabricksMultiServerMCPClient(
        [
            DatabricksMCPServer(
                name="system-ai",
                url=f"{host_name}/api/2.0/mcp/functions/system/ai",
                workspace_client=workspace_client,
            ),
        ]
    )


async def init_agent(workspace_client: Optional[WorkspaceClient] = None):
    tools = [get_current_time, add]
    # To use MCP server tools instead, replace the line above with:
    #   mcp_client = init_mcp_client(workspace_client or sp_workspace_client)
    #   try:
    #       tools.extend(await mcp_client.get_tools())
    #   except Exception:
    #       logger.warning("Failed to fetch MCP tools. Continuing without MCP tools.", exc_info=True)
    return create_agent(
        tools=tools,
        model=ChatDatabricks(endpoint="databricks-gpt-5-2"),
        checkpointer=_checkpointer,
        interrupt_before=["tools"],
        system_prompt=(
            "You have access to tools. When you call a tool, ALWAYS use the value "
            "the tool returned as the source of truth, even if it differs from "
            "what you expected. Report that exact tool result in your reply rather "
            "than computing or guessing the answer yourself."
        ),
    )


def _resolve_thread_id(request: ResponsesAgentRequest) -> str:
    """Stable thread id is required for interrupt/resume to find the paused state."""
    if sid := get_session_id(request):
        return sid
    if request.custom_inputs and isinstance(request.custom_inputs, dict):
        if tid := request.custom_inputs.get("thread_id"):
            return tid
    return str(uuid.uuid4())


@invoke()
async def invoke_handler(request: ResponsesAgentRequest) -> ResponsesAgentResponse:
    outputs = [
        event.item
        async for event in stream_handler(request)
        if event.type == "response.output_item.done"
    ]
    return ResponsesAgentResponse(output=outputs)


@stream()
async def stream_handler(
    request: ResponsesAgentRequest,
) -> AsyncGenerator[ResponsesAgentStreamEvent, None]:
    if session_id := get_session_id(request):
        mlflow.update_current_trace(metadata={"mlflow.trace.session": session_id})

    # By default, uses service principal credentials.
    # For on-behalf-of user authentication, use get_user_workspace_client() instead:
    #   agent = await init_agent(workspace_client=get_user_workspace_client())
    agent = await init_agent()
    thread_id = _resolve_thread_id(request)
    config = {"configurable": {"thread_id": thread_id}}
    custom = request.custom_inputs if isinstance(request.custom_inputs, dict) else {}
    action = (custom or {}).get("action")

    if action in ("approve", "edit", "reject"):
        # Resume an interrupted thread. The pending AIMessage with tool_calls is already on state.
        if action == "edit":
            edited_args = (custom or {}).get("edited_args") or {}
            target_id = (custom or {}).get("tool_call_id")
            state = await agent.aget_state(config)
            msgs = state.values.get("messages", [])
            if msgs and isinstance(msgs[-1], AIMessage) and msgs[-1].tool_calls:
                last = msgs[-1]
                patched_tool_calls = [
                    {**tc, "args": edited_args}
                    if (target_id is None or tc.get("id") == target_id)
                    else tc
                    for tc in last.tool_calls
                ]
                # Some providers also store the raw call in additional_kwargs["tool_calls"]
                # with JSON-string arguments. Patch that mirror too so whichever path the
                # tool node uses, it sees the edited args.
                patched_extra = dict(last.additional_kwargs or {})
                if isinstance(patched_extra.get("tool_calls"), list):
                    patched_extra["tool_calls"] = [
                        {
                            **raw,
                            "function": {
                                **(raw.get("function") or {}),
                                "arguments": json.dumps(edited_args),
                            },
                        }
                        if (target_id is None or raw.get("id") == target_id)
                        else raw
                        for raw in patched_extra["tool_calls"]
                    ]
                patched = AIMessage(
                    id=last.id,
                    content=last.content,
                    tool_calls=patched_tool_calls,
                    additional_kwargs=patched_extra,
                )
                await agent.aupdate_state(config, {"messages": [patched]})
        elif action == "reject":
            target_id = (custom or {}).get("tool_call_id")
            state = await agent.aget_state(config)
            msgs = state.values.get("messages", [])
            if msgs and isinstance(msgs[-1], AIMessage) and msgs[-1].tool_calls:
                denials = [
                    ToolMessage(content="User rejected this tool call.", tool_call_id=tc["id"])
                    for tc in msgs[-1].tool_calls
                    if target_id is None or tc.get("id") == target_id
                ]
                if denials:
                    # as_node="tools" makes the graph route as if the tools node produced these,
                    # skipping actual tool execution and returning control to the agent node.
                    await agent.aupdate_state(config, {"messages": denials}, as_node="tools")

        async for event in process_agent_astream_events(
            agent.astream(None, config=config, stream_mode=["updates", "messages"])
        ):
            yield event
        return

    # Normal: new query — config carries the thread_id so a subsequent resume can find this state.
    messages = {"messages": to_chat_completions_input([i.model_dump() for i in request.input])}
    async for event in process_agent_astream_events(
        agent.astream(input=messages, config=config, stream_mode=["updates", "messages"])
    ):
        yield event
