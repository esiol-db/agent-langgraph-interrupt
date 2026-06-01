import { useState } from 'react';
import { Button } from '@/components/ui/button';
import { cn } from '@/lib/utils';
import {
  BotIcon,
  CheckIcon,
  PencilIcon,
  SendIcon,
  ShieldAlertIcon,
  ShieldCheckIcon,
  ShieldXIcon,
  UserIcon,
  XIcon,
} from 'lucide-react';

type ToolCall = { id: string; name: string; arguments: string };
type ToolOutput = { call_id: string; output: string };
type Turn = {
  role: 'user' | 'assistant';
  text?: string;
  toolCalls?: ToolCall[];
  toolOutputs?: ToolOutput[];
};

async function* parseSSE(resp: Response): AsyncGenerator<unknown> {
  if (!resp.body) return;
  const reader = resp.body.getReader();
  const dec = new TextDecoder();
  let buf = '';
  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buf += dec.decode(value, { stream: true });
    let idx;
    while ((idx = buf.indexOf('\n\n')) >= 0) {
      const chunk = buf.slice(0, idx).trim();
      buf = buf.slice(idx + 2);
      if (!chunk.startsWith('data:')) continue;
      const data = chunk.slice(5).trim();
      if (data === '[DONE]') return;
      try {
        yield JSON.parse(data);
      } catch {
        // ignore non-JSON keep-alive frames
      }
    }
  }
}

export default function InterruptPage() {
  const [threadId] = useState(
    () => `t-${(globalThis.crypto?.randomUUID?.() ?? Math.random().toString(36).slice(2))}`,
  );
  const [turns, setTurns] = useState<Turn[]>([]);
  const [input, setInput] = useState('');
  const [busy, setBusy] = useState(false);
  const [pending, setPending] = useState<ToolCall | null>(null);
  const [editing, setEditing] = useState<string | null>(null);
  const [editError, setEditError] = useState<string | null>(null);

  async function runStream(body: Record<string, unknown>) {
    setBusy(true);
    setPending(null);

    // Start (or extend) the current assistant turn we're filling in.
    setTurns((prev) => {
      const last = prev[prev.length - 1];
      if (last?.role === 'assistant') return prev;
      return [...prev, { role: 'assistant' }];
    });

    let unmatched: ToolCall | null = null;
    // When resuming (approve/reject/edit), keep the prior tool calls and outputs
    // on this turn so the rendered history stays coherent.
    const prevAssistant = turns[turns.length - 1];
    const isContinuation = prevAssistant?.role === 'assistant';
    const newToolCalls: ToolCall[] = isContinuation ? [...(prevAssistant.toolCalls ?? [])] : [];
    const newToolOutputs: ToolOutput[] = isContinuation ? [...(prevAssistant.toolOutputs ?? [])] : [];
    let assistantText = isContinuation ? (prevAssistant.text ?? '') : '';

    try {
      const resp = await fetch('/invocations', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
      });
      if (!resp.ok) {
        const errText = await resp.text();
        throw new Error(`HTTP ${resp.status}: ${errText.slice(0, 200)}`);
      }
      for await (const raw of parseSSE(resp)) {
        const ev = raw as {
          type?: string;
          delta?: string;
          item?: Record<string, string>;
          error?: string;
        };
        if (ev.error) continue;
        if (ev.type === 'response.output_text.delta' && typeof ev.delta === 'string') {
          assistantText += ev.delta;
          const snapshot = assistantText;
          setTurns((prev) => {
            const last = prev[prev.length - 1];
            return [...prev.slice(0, -1), { ...last, text: snapshot }];
          });
        } else if (ev.type === 'response.output_item.done' && ev.item) {
          const item = ev.item;
          if (item.type === 'function_call') {
            const tc: ToolCall = {
              id: item.call_id || item.id,
              name: item.name,
              arguments: item.arguments ?? '{}',
            };
            newToolCalls.push(tc);
            unmatched = tc;
            setTurns((prev) => {
              const last = prev[prev.length - 1];
              return [...prev.slice(0, -1), { ...last, toolCalls: [...newToolCalls] }];
            });
          } else if (item.type === 'function_call_output') {
            const out: ToolOutput = { call_id: item.call_id, output: item.output };
            newToolOutputs.push(out);
            if (unmatched && unmatched.id === item.call_id) unmatched = null;
            setTurns((prev) => {
              const last = prev[prev.length - 1];
              return [...prev.slice(0, -1), { ...last, toolOutputs: [...newToolOutputs] }];
            });
          }
        }
      }
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      setTurns((prev) => {
        const last = prev[prev.length - 1];
        const prevText = last?.text ?? '';
        const errLine = `${prevText ? prevText + '\n\n' : ''}_error: ${msg}_`;
        return [...prev.slice(0, -1), { ...last, text: errLine }];
      });
    } finally {
      setBusy(false);
      if (unmatched) setPending(unmatched);
    }
  }

  async function send() {
    const text = input.trim();
    if (!text || busy || pending) return;
    setInput('');
    setTurns((prev) => [...prev, { role: 'user', text }]);
    await runStream({
      input: [{ role: 'user', content: text }],
      stream: true,
      custom_inputs: { thread_id: threadId },
    });
  }

  async function decide(action: 'approve' | 'reject' | 'edit', editedArgs?: unknown) {
    if (!pending) return;
    // Reflect the edit in the rendered history so the user sees the args they actually approved.
    if (action === 'edit' && editedArgs !== undefined) {
      const newArgs = JSON.stringify(editedArgs);
      setTurns((prev) => {
        const last = prev[prev.length - 1];
        if (last?.role !== 'assistant' || !last.toolCalls) return prev;
        const updated = {
          ...last,
          toolCalls: last.toolCalls.map((tc) =>
            tc.id === pending.id ? { ...tc, arguments: newArgs } : tc,
          ),
        };
        return [...prev.slice(0, -1), updated];
      });
    }
    const body: Record<string, unknown> = {
      input: [],
      stream: true,
      custom_inputs: {
        thread_id: threadId,
        action,
        tool_call_id: pending.id,
        ...(editedArgs !== undefined ? { edited_args: editedArgs } : {}),
      },
    };
    setEditing(null);
    setEditError(null);
    await runStream(body);
  }

  function onEditSave() {
    if (editing === null) return;
    try {
      const args = JSON.parse(editing);
      decide('edit', args);
    } catch (e) {
      setEditError(`Invalid JSON: ${e instanceof Error ? e.message : String(e)}`);
    }
  }

  return (
    <div className="mx-auto flex h-screen max-w-3xl flex-col gap-4 p-6">
      <header className="flex flex-col gap-1 border-b pb-3">
        <h1 className="font-semibold text-lg">LangGraph interrupt demo</h1>
        <p className="text-muted-foreground text-xs">
          Every tool call pauses for your approval before running. Powered by{' '}
          <code className="rounded bg-muted px-1 py-0.5 text-[10px]">interrupt_before=["tools"]</code>
          {' '}in <code className="rounded bg-muted px-1 py-0.5 text-[10px]">create_agent</code>.
          Thread: <code className="text-[10px]">{threadId.slice(0, 16)}…</code>
        </p>
      </header>

      <div data-testid="interrupt-log" className="flex-1 space-y-3 overflow-y-auto pr-2">
        {turns.length === 0 && !pending && (
          <div className="rounded-lg border border-dashed p-6 text-center text-muted-foreground text-sm">
            Try asking <em>"what time is it?"</em> — the agent will request to call the
            <code className="mx-1 rounded bg-muted px-1 py-0.5 text-xs">get_current_time</code>
            tool, and you'll be prompted to approve, reject, or edit it.
          </div>
        )}
        {turns.map((turn, i) => (
          <TurnView key={i} turn={turn} />
        ))}
        {pending && !busy && (
          <ApprovalCard
            call={pending}
            editing={editing}
            editError={editError}
            disabled={busy}
            onApprove={() => decide('approve')}
            onReject={() => decide('reject')}
            onEditStart={() => {
              setEditing(prettyJson(pending.arguments));
              setEditError(null);
            }}
            onEditChange={(v) => {
              setEditing(v);
              setEditError(null);
            }}
            onEditSave={onEditSave}
            onEditCancel={() => {
              setEditing(null);
              setEditError(null);
            }}
          />
        )}
      </div>

      <form
        onSubmit={(e) => {
          e.preventDefault();
          send();
        }}
        className="flex gap-2 border-t pt-3"
      >
        <input
          data-testid="interrupt-input"
          className="flex-1 rounded-md border bg-background px-3 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-ring"
          placeholder={
            pending
              ? 'Decide on the pending tool call above first…'
              : 'Ask the agent…'
          }
          value={input}
          onChange={(e) => setInput(e.target.value)}
          disabled={busy || !!pending}
        />
        <Button
          data-testid="interrupt-send"
          type="submit"
          disabled={busy || !input.trim() || !!pending}
        >
          <SendIcon className="mr-1.5 size-4" /> Send
        </Button>
      </form>
    </div>
  );
}

function prettyJson(s: string): string {
  try {
    return JSON.stringify(JSON.parse(s), null, 2);
  } catch {
    return s || '{}';
  }
}

function TurnView({ turn }: { turn: Turn }) {
  const isUser = turn.role === 'user';
  return (
    <div className={cn('flex items-start gap-2', isUser ? 'justify-end' : 'justify-start')}>
      {!isUser && <BotIcon className="mt-1.5 size-4 shrink-0 text-muted-foreground" />}
      <div
        className={cn(
          'flex max-w-[85%] flex-col gap-2 rounded-lg px-3 py-2 text-sm',
          isUser ? 'bg-primary text-primary-foreground' : 'bg-muted',
        )}
      >
        {turn.text && <div className="whitespace-pre-wrap">{turn.text}</div>}
        {turn.toolCalls?.map((tc) => {
          const out = turn.toolOutputs?.find((o) => o.call_id === tc.id);
          return (
            <div
              key={tc.id}
              className="rounded-md border bg-background/60 px-2 py-1.5 font-mono text-xs text-foreground"
              data-testid={`turn-tool-${tc.id}`}
            >
              <div>
                <span className="text-muted-foreground">tool: </span>
                <span className="font-medium">{tc.name}</span>
                <span className="text-muted-foreground"> args: </span>
                <span>{tc.arguments || '{}'}</span>
              </div>
              {out && (
                <div className="mt-0.5 text-emerald-700 dark:text-emerald-400">
                  → {out.output}
                </div>
              )}
            </div>
          );
        })}
      </div>
      {isUser && <UserIcon className="mt-1.5 size-4 shrink-0 text-muted-foreground" />}
    </div>
  );
}

type ApprovalCardProps = {
  call: ToolCall;
  editing: string | null;
  editError: string | null;
  disabled: boolean;
  onApprove: () => void;
  onReject: () => void;
  onEditStart: () => void;
  onEditChange: (v: string) => void;
  onEditSave: () => void;
  onEditCancel: () => void;
};

function ApprovalCard({
  call,
  editing,
  editError,
  disabled,
  onApprove,
  onReject,
  onEditStart,
  onEditChange,
  onEditSave,
  onEditCancel,
}: ApprovalCardProps) {
  return (
    <div
      data-testid="approval-card"
      className="overflow-hidden rounded-lg border border-amber-300 shadow-sm dark:border-amber-700"
    >
      <div className="flex items-center gap-2 bg-amber-50 px-3 py-2 text-xs text-amber-900 dark:bg-amber-950/40 dark:text-amber-200">
        <ShieldAlertIcon className="size-3.5" />
        <span className="font-medium">Tool call requires your approval</span>
      </div>
      <div className="space-y-1.5 border-amber-200 border-y bg-background px-3 py-2 dark:border-amber-900">
        <div className="text-xs">
          <span className="text-muted-foreground">tool: </span>
          <span className="font-mono font-medium">{call.name}</span>
        </div>
        {editing === null ? (
          <pre className="max-h-40 overflow-auto rounded bg-muted/40 px-2 py-1 font-mono text-xs">
            {prettyJson(call.arguments)}
          </pre>
        ) : (
          <div className="space-y-1">
            <textarea
              data-testid="approval-edit"
              value={editing}
              onChange={(e) => onEditChange(e.target.value)}
              rows={5}
              className="w-full rounded border bg-background p-2 font-mono text-xs focus:outline-none focus:ring-2 focus:ring-ring"
            />
            {editError && (
              <div className="text-red-600 text-xs dark:text-red-400">{editError}</div>
            )}
          </div>
        )}
      </div>
      <div className="flex flex-wrap gap-2 bg-amber-50/60 p-3 dark:bg-amber-950/20">
        {editing === null ? (
          <>
            <Button
              data-testid="approval-approve"
              size="sm"
              onClick={onApprove}
              disabled={disabled}
              className="bg-green-600 hover:bg-green-700"
            >
              <ShieldCheckIcon className="mr-1.5 size-4" /> Approve
            </Button>
            <Button
              data-testid="approval-reject"
              size="sm"
              variant="outline"
              onClick={onReject}
              disabled={disabled}
            >
              <ShieldXIcon className="mr-1.5 size-4" /> Reject
            </Button>
            <Button
              data-testid="approval-edit-start"
              size="sm"
              variant="outline"
              onClick={onEditStart}
              disabled={disabled}
            >
              <PencilIcon className="mr-1.5 size-4" /> Edit
            </Button>
          </>
        ) : (
          <>
            <Button
              data-testid="approval-edit-save"
              size="sm"
              onClick={onEditSave}
              disabled={disabled}
              className="bg-green-600 hover:bg-green-700"
            >
              <CheckIcon className="mr-1.5 size-4" /> Save & approve
            </Button>
            <Button
              data-testid="approval-edit-cancel"
              size="sm"
              variant="outline"
              onClick={onEditCancel}
              disabled={disabled}
            >
              <XIcon className="mr-1.5 size-4" /> Cancel
            </Button>
          </>
        )}
      </div>
    </div>
  );
}
