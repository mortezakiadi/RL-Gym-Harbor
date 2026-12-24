"""The gym, served over MCP: an on-call investigation of one broken online shop.
Runs as a sidecar container in every trial pod. It owns the incident's world (built by world.py
from the incident's spec and seed) and offers read-only tools. It knows nothing about grading.
The agent talks to it over MCP (streamable HTTP on localhost:8000/mcp). Every call is recorded,
and the record is written to the shared /logs volume so the grader can read it afterwards.
Tools:
  list_services()                     -> every service, what it is and what it calls
  get_metrics(service)                -> the last 60 minutes in 5-minute buckets
  search_logs(service, query, limit)  -> the newest matching log lines and how many matched
  recent_deploys()                    -> deploys of the last 24 hours, newest first
  get_config(service)                 -> the service's current settings
  submit_diagnosis(service, cause, evidence) -> the answer; ends the investigation
The investigation has a budget of MAX_CALLS tool calls, like an on-call engineer's time.
"""
import json
import os
from pathlib import Path
from typing import Literal
from mcp.server.fastmcp import FastMCP
import world

LOGS = Path(os.environ.get("LOGS_DIR", "/logs"))
MAX_CALLS = int(os.environ.get("MAX_CALLS", "14"))
SPECS = {s["incident"]: s for s in json.loads(Path(os.environ.get("INCIDENTS", "/app/incidents.json")).read_text())}
task = json.loads((LOGS / "task.json").read_text())       # written by the fetch step
W = None if task.get("skip") else world.World(SPECS[task["incident"]])
state = {"incident": task.get("incident"), "calls": [], "diagnosis": None, "over": False}
(LOGS / "gym").mkdir(parents=True, exist_ok=True)


def _save():
    (LOGS / "gym" / "state_after.json").write_text(json.dumps(state, indent=1))


_save()
mcp = FastMCP("incident-gym", host="127.0.0.1", port=8000, stateless_http=True, json_response=True)
Cause = Literal[tuple(world.CAUSES)]


def _guard(name, **args):
    state["calls"].append({"tool": name, "args": args})
    if state["over"]:
        return {"error": "the investigation is over"}
    if name != "submit_diagnosis" and sum(1 for c in state["calls"] if c["tool"] != "submit_diagnosis") > MAX_CALLS:
        return {"error": f"investigation budget used up ({MAX_CALLS} calls); call submit_diagnosis now"}
    if "service" in args and name != "submit_diagnosis" and args["service"] not in world.SERVICES:
        return {"error": f"unknown service '{args['service']}'. Call list_services to see the names."}
    return None


@mcp.tool()
def list_services() -> dict:
    """List every service of the shop: what it is and which services it calls."""
    err = _guard("list_services"); _save()
    return err or {"services": [{"name": s, "what": v[0], "calls": v[2]} for s, v in world.SERVICES.items()],
                   "outside": world.EXTERNAL}


@mcp.tool()
def get_metrics(service: str) -> dict:
    """Metrics of one service for the last 60 minutes, oldest first, one value per 5-minute bucket."""
    err = _guard("get_metrics", service=service); _save()
    if err:
        return err
    m = W.metrics[service]
    out = {k: ([round(x) if abs(x) >= 10 else round(x, 1) for x in v] if isinstance(v, list) else v) for k, v in m.items()}
    return {"service": service, "window": f"{W.t0:%H:%M}-{W.now:%H:%M} UTC, 12 buckets of 5 min", **out}


@mcp.tool()
def search_logs(service: str, query: str = "", limit: int = 10) -> dict:
    """Search one service's logs of the last 60 minutes. Returns the newest lines that contain
    the query (case-insensitive; empty query = all lines), at most `limit` (max 15), and the
    number of matching lines."""
    err = _guard("search_logs", service=service, query=query, limit=limit); _save()
    if err:
        return err
    q = (query or "").lower()
    hits = [l for l in W.logs[service] if q in l.lower()]
    k = max(1, min(int(limit or 10), 15))
    return {"service": service, "query": query, "matching_lines": len(hits), "newest": [l[:240] for l in hits[-k:]]}


@mcp.tool()
def recent_deploys() -> dict:
    """Deploys of the last 24 hours, newest first: service, time, version and what changed."""
    err = _guard("recent_deploys"); _save()
    return err or {"now": f"{W.now:%Y-%m-%d %H:%M} UTC", "deploys": [
        {"service": d["service"], "at": f"{d['at']:%Y-%m-%d %H:%M} UTC", "version": d["version"], "change": d["change"]}
        for d in W.deploys]}


@mcp.tool()
def get_config(service: str) -> dict:
    """The current settings of one service (environment and resource limits)."""
    err = _guard("get_config", service=service); _save()
    return err or {"service": service, "config": W.configs[service]}


@mcp.tool()
def submit_diagnosis(service: str, cause: Cause, evidence: str) -> dict:
    """Give your answer and end the investigation: the service at fault (not a service that only
    suffers from it), the cause, and the evidence in one or two sentences. Causes:
    bad_config_deploy, connection_pool_exhausted, expired_certificate, expired_credentials,
    memory_leak, cache_out_of_memory, disk_full, slow_query, cpu_throttling."""
    err = _guard("submit_diagnosis", service=service, cause=cause)
    if err:
        _save()
        return err
    state["diagnosis"] = {"service": service, "cause": cause, "evidence": (evidence or "")[:600]}
    state["over"] = True
    _save()
    return {"status": "diagnosis recorded; the investigation is over"}


if __name__ == "__main__":
    mcp.run(transport="streamable-http")
