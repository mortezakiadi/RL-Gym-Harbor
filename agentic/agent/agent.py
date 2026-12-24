"""The agent: a deliberately thin loop between the model and the gym.

It is the harness from the "agent or model?" guide, kept thin on purpose:
no retries, no format fixing, no hints. If the model writes a broken tool call,
the episode ends and the verifier sees it. That keeps the reward honest about
the MODEL, which is what Stage 3 trains.

Each turn:
  1. send the conversation and the gym's tool list to the model (vLLM, OpenAI API)
  2. if the model asked for tools, call them on the gym over MCP
  3. append the results and go again, until the model stops or MAX_TURNS

Everything is recorded in /logs/agent/trajectory.json, including the exact
token ids the model generated, so the trainer can compute GRPO gradients on
exactly the tokens that were sampled.
"""
import asyncio
import json
import os
import time
from pathlib import Path

from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client
from openai import OpenAI

LOGS = Path(os.environ.get("LOGS_DIR", "/logs"))
MAX_TURNS = int(os.environ.get("MAX_TURNS", "4"))
GYM_URL = os.environ.get("GYM_URL", "http://127.0.0.1:8000/mcp")
llm = OpenAI(base_url=os.environ.get("LLM_BASE_URL", "http://vllm-agent.rl-canvas.svc:8000/v1"),
             api_key="not-needed", timeout=120)


def to_openai_tools(mcp_tools):
    return [{"type": "function",
             "function": {"name": t.name, "description": t.description or "",
                          "parameters": t.inputSchema}} for t in mcp_tools]


async def run_episode(task):
    async with streamablehttp_client(GYM_URL) as (read, write, _):
        async with ClientSession(read, write) as gym:
            await gym.initialize()
            tools = to_openai_tools((await gym.list_tools()).tools)
            messages = [{"role": "user", "content":
                         task["instruction"] + " Use the tools. When you are finished, reply DONE."}]
            # Harness variant (Activity 1 in docs/02): an optional system prompt.
            # The Stage 2 baseline and all Stage 3 training run WITHOUT it.
            if task.get("system_hint"):
                messages.insert(0, {"role": "system", "content": task["system_hint"]})
            turns, stop_reason = [], "max_turns"
            for turn in range(MAX_TURNS):
                prompt_messages = json.loads(json.dumps(messages))
                t0 = time.time()
                try:
                    r = llm.chat.completions.create(
                        model=task["model"], messages=messages, tools=tools, tool_choice="auto",
                        temperature=float(task.get("temperature", 1.0)), max_tokens=int(os.environ.get("MAX_TOKENS", "256")),
                        logprobs=True, extra_body={"return_tokens_as_token_ids": True})
                except Exception as e:                  # e.g. the conversation no longer fits the model's context
                    stop_reason = "model_error: " + type(e).__name__ + ": " + str(e)[:200]
                    break
                choice = r.choices[0]
                token_ids = [int(t.token.split(":", 1)[1]) for t in (choice.logprobs.content or [])]
                raw_text = "".join(t.bytes and bytes(t.bytes).decode("utf-8", "replace") or ""
                                   for t in (choice.logprobs.content or []))
                calls = choice.message.tool_calls or []
                record = {"turn": turn, "prompt_messages": prompt_messages,
                          "completion_token_ids": token_ids,
                          "completion_logprobs": [t.logprob for t in (choice.logprobs.content or [])],
                          "raw_text": raw_text, "content": choice.message.content,
                          "tool_calls": [], "latency_s": round(time.time() - t0, 3),
                          "prompt_tokens": r.usage.prompt_tokens if r.usage else None,
                          "finish_reason": choice.finish_reason}
                # Send the model's own raw text back as its turn, so the next prompt
                # is rendered from exactly what it generated.
                messages.append({"role": "assistant", "content": raw_text})
                if not calls:
                    looks_like_call = "<tool_call>" in raw_text or "{" in raw_text
                    stop_reason = "parse_error" if looks_like_call else "model_stopped"
                    turns.append(record)
                    break
                for c in calls:
                    try:
                        args = json.loads(c.function.arguments or "{}")
                        res = await gym.call_tool(c.function.name, args)
                        text = "".join(getattr(p, "text", "") for p in res.content)
                    except Exception as e:                       # bad args are the model's fault
                        text = json.dumps({"error": f"tool call failed: {type(e).__name__}: {e}"})
                    record["tool_calls"].append({"name": c.function.name,
                                                 "arguments": c.function.arguments, "result": text})
                    messages.append({"role": "tool", "content": text})
                turns.append(record)
                if any("investigation is over" in c["result"] for c in record["tool_calls"]):
                    stop_reason = "submitted"          # the gym ended the try: nothing more to do
                    break
            return {"task_id": task["task_id"], "model": task["model"],
                    "policy_version": task.get("policy_version", 0), "tools": tools,
                    "stop_reason": stop_reason, "turns": turns, "messages": messages}


def main():
    task = json.loads((LOGS / "task.json").read_text())
    if task.get("skip"):
        print("no work in the queue; nothing to do")
        return
    traj = asyncio.run(run_episode(task))
    (LOGS / "agent").mkdir(parents=True, exist_ok=True)
    (LOGS / "agent" / "trajectory.json").write_text(json.dumps(traj, indent=1))
    calls = [c["name"] + "(" + c["arguments"] + ")" for t in traj["turns"] for c in t["tool_calls"]]
    print(f"[agent] {task['task_id']} trial {task['trial']} model={task['model']} "
          f"calls={calls} stop={traj['stop_reason']}")


if __name__ == "__main__":
    main()
