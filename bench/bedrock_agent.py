"""Run the real gym tools and the real grader on this computer, with a model on Amazon Bedrock as the agent.
Usage: python bench/bedrock_agent.py <bedrock model id> <number of held-out incidents>  (AWS credentials with Bedrock access)"""
import json, os, sys, importlib, tempfile, time, random
from pathlib import Path
import boto3
KIT = Path(__file__).resolve().parent.parent / "agentic"
os.environ["TRUTH_FILE"] = str(KIT / "tasks/ground_truth.json")
sys.path.insert(0, str(KIT / "gym")); sys.path.insert(0, str(KIT / "runner"))
br = boto3.client("bedrock-runtime", region_name=os.environ.get("AWS_REGION", "us-west-2"))
INSTR = json.load(open(KIT / "tasks/instructions.json"))
MAX_TURNS = 10
def run(model, task_id, temp=1.0):
    d = Path(tempfile.mkdtemp()); os.environ["LOGS_DIR"] = str(d); os.environ["INCIDENTS"] = str(KIT / "tasks/incidents.json")
    task = {**INSTR[task_id], "task_id": task_id, "trial": 0}
    (d / "task.json").write_text(json.dumps(task))
    if "server" in sys.modules: del sys.modules["server"]
    srv = importlib.import_module("server")
    tools = {"list_services": srv.list_services, "get_metrics": srv.get_metrics, "search_logs": srv.search_logs,
             "recent_deploys": srv.recent_deploys, "get_config": srv.get_config, "submit_diagnosis": srv.submit_diagnosis}
    specs = []
    for name, fn in tools.items():
        tl = asyncio_free_tool(srv, name)
        specs.append({"toolSpec": {"name": name, "description": tl.description, "inputSchema": {"json": tl.parameters}}})
    msgs = [{"role": "user", "content": [{"text": task["instruction"] + " Use the tools. When you are finished, reply DONE."}]}]
    turns = []
    for turn in range(MAX_TURNS):
        for k in range(4):
            try:
                r = br.converse(modelId=model, messages=msgs, toolConfig={"tools": specs}, inferenceConfig={"maxTokens": 600, "temperature": temp}); break
            except Exception as e:
                if "Throttl" in str(e): time.sleep(5 * (k + 1)); continue
                raise
        out = r["output"]["message"]; msgs.append(out)
        calls = [c["toolUse"] for c in out["content"] if "toolUse" in c]
        rec = {"tool_calls": []}
        if not calls:
            turns.append(rec); break
        res = []
        for c in calls:
            try: val = tools[c["name"]](**c["input"])
            except Exception as e: val = {"error": f"tool call failed: {type(e).__name__}: {e}"}
            txt = json.dumps(val); rec["tool_calls"].append({"name": c["name"], "arguments": json.dumps(c["input"]), "result": txt})
            res.append({"toolResult": {"toolUseId": c["toolUseId"], "content": [{"text": txt}]}})
        msgs.append({"role": "user", "content": res}); turns.append(rec)
        if srv.state["over"]: break
    (d / "agent").mkdir(exist_ok=True)
    (d / "agent/trajectory.json").write_text(json.dumps({"turns": turns, "stop_reason": "model_stopped"}))
    import verify; importlib.reload(verify); verify.TRUTH = json.load(open(KIT / "tasks/ground_truth.json"))
    verify.LOGS = d
    _, result = verify.verify()
    return result
def asyncio_free_tool(srv, name):
    t = srv.mcp._tool_manager.get_tool(name); return t
if __name__ == "__main__":
    model, n = sys.argv[1], int(sys.argv[2])
    ev = [k for k, v in INSTR.items() if v["split"] == "eval"][:n]
    out = []
    for k in ev:
        try: r = run(model, k)
        except Exception as e: r = {"reward": 0.0, "reason": "harness error " + str(e)[:120], "tool_calls": [], "evidence_first": False}
        out.append({"task": k, **{x: r.get(x) for x in ("reward", "reason", "tool_calls", "evidence_first", "diagnosis")}})
        print(k, r["reward"], r.get("reason", "")[:110], len(r.get("tool_calls", [])), "calls", flush=True)
    m = sum(x["reward"] for x in out) / len(out); s = sum(x["reward"] == 1 for x in out) / len(out)
    print(f"MODEL {model}: mean outcome {m:.2f}, fully right {s:.2f}, n={len(out)}")
    json.dump(out, open(f"results/bench_{model.replace(':','_').replace('/','_')}.json", "w"), indent=1)
