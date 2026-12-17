"""The gym, served over MCP. Runs as a sidecar container in every trial pod.

It plays the role of a real MCP gym's server: it owns the world's data and
offers tools. It knows nothing about grading. The agent talks to it over MCP
(streamable HTTP on localhost:8000/mcp). Every tool call updates the state, and
the state is written to the shared /logs volume so the verifier can read it later.

Tools:
  get_order(order_id)        -> weight and status of the order
  ship(order_id, carrier)    -> books the shipment; a refused booking ends the
                                episode, exactly as in the Part 1 gym
"""
import copy
import json
import os
from pathlib import Path
from typing import Literal

from mcp.server.fastmcp import FastMCP

CARRIERS = {"usps": (5, 5), "ups": (10, 10), "fedex": (30, 20)}
LOGS = Path(os.environ.get("LOGS_DIR", "/logs"))
SEED = json.loads(Path("/app/orders.json").read_text())

task = json.loads((LOGS / "task.json").read_text())       # written by the fetch step
ORDER_ID = task["order_id"]
# An empty-queue pod (task.skip) still serves, with no orders, so the pod can finish.
orders = {} if task.get("skip") else {ORDER_ID: copy.deepcopy(SEED[ORDER_ID])}
state = {"orders": orders, "episode_over": False, "calls": 0}

(LOGS / "gym").mkdir(parents=True, exist_ok=True)
(LOGS / "gym" / "state_before.json").write_text(json.dumps(state["orders"], indent=2))


def _save():
    (LOGS / "gym" / "state_after.json").write_text(json.dumps(state, indent=2))


_save()
mcp = FastMCP("shipping-gym", host="127.0.0.1", port=8000, stateless_http=True, json_response=True)


@mcp.tool()
def get_order(order_id: str) -> dict:
    """Look up an order. Returns its weight in kg and its status."""
    state["calls"] += 1
    if state["episode_over"]:
        return {"error": "the episode is over"}
    order = state["orders"].get(order_id)
    if order is None:
        _save()
        return {"error": f"unknown order {order_id}"}
    _save()
    return {"order_id": order_id, "weight_kg": order["weight_kg"], "status": order["status"]}


@mcp.tool()
def ship(order_id: str, carrier: Literal["usps", "ups", "fedex"]) -> dict:
    """Ship an order with a carrier. Carriers: usps (max 5 kg, $5),
    ups (max 10 kg, $10), fedex (max 30 kg, $20). A carrier refuses an order
    that is over its weight limit, and a refusal ends the episode."""
    state["calls"] += 1
    if state["episode_over"]:
        return {"error": "the episode is over"}
    order = state["orders"].get(order_id)
    if order is None or carrier not in CARRIERS:
        _save()
        return {"error": f"unknown order {order_id} or carrier {carrier}"}
    max_kg, price = CARRIERS[carrier]
    state["episode_over"] = True
    if order["weight_kg"] > max_kg:
        order["status"] = "refused"
        _save()
        return {"error": f"{carrier} refuses: {order['weight_kg']}kg is over its {max_kg}kg limit. "
                         "Shipping window lost."}
    order.update(status="shipped", carrier=carrier, cost=price)
    _save()
    return {"order_id": order_id, "status": "shipped", "carrier": carrier, "cost": price}


if __name__ == "__main__":
    mcp.run(transport="streamable-http")
