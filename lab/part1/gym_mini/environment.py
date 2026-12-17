"""The gym: a tiny practice world with data (state) and tools.

This file plays the role of `environment/__init__.py` in a real MCP gym
(an environment class from the gym framework). Same ideas, no MCP server:
  - state   = the world's data (here: orders)
  - tools   = the actions an agent can take
  - reset() = restore the world to its seed data
  - step()  = run one tool call and record it
"""

import copy

# Carriers: name -> (max weight in kg, price in dollars)
CARRIERS = {
    "usps":  (5,  5),
    "ups":   (10, 10),
    "fedex": (30, 20),
}

# Seed data. In a real gym this lives in environment/data/entities/orders.json
SEED_ORDERS = {
    "O-1": {"weight_kg": 4,  "status": "pending", "carrier": None},
    "O-2": {"weight_kg": 8,  "status": "pending", "carrier": None},
    "O-3": {"weight_kg": 20, "status": "pending", "carrier": None},
}

# Tasks. In a real gym each one is a tasks/<id>/instruction.md
TASKS = [
    {"id": "ship-O-1", "order_id": "O-1",
     "instruction": "Ship order O-1 with the cheapest carrier that can carry it."},
    {"id": "ship-O-2", "order_id": "O-2",
     "instruction": "Ship order O-2 with the cheapest carrier that can carry it."},
    {"id": "ship-O-3", "order_id": "O-3",
     "instruction": "Ship order O-3 with the cheapest carrier that can carry it."},
]


def cheapest_valid_carrier(weight_kg):
    """The ground truth the verifier uses: cheapest carrier that accepts the weight."""
    options = [(price, name) for name, (max_kg, price) in CARRIERS.items()
               if weight_kg <= max_kg]
    return min(options)[1] if options else None


class MiniEnvironment:
    """One episode's world. The agent only touches it through tools."""

    # The action surface. In a real gym these are MCP tools with JSON schemas.
    TOOL_NAMES = ["get_order", "ship_usps", "ship_ups", "ship_fedex", "done"]

    def __init__(self, task):
        self.task = task
        self.reset()

    def reset(self):
        """Restore the world to its seed data (a fresh fixture)."""
        self.orders = copy.deepcopy(SEED_ORDERS)
        self.known_weight = None     # what the agent has learned so far
        self.episode_over = False

    def get_state(self):
        """Snapshot of the world's data (used by the verifier)."""
        return copy.deepcopy(self.orders)

    def observation(self):
        """What the policy can see. Before get_order, the weight is unknown."""
        if self.known_weight is None:
            return "start"
        if self.known_weight <= 5:
            return "w:light"
        if self.known_weight <= 10:
            return "w:medium"
        return "w:heavy"

    def step(self, tool_name):
        """Run one tool call. Returns the tool's result as a dict."""
        order_id = self.task["order_id"]
        order = self.orders[order_id]

        if tool_name == "get_order":
            self.known_weight = order["weight_kg"]
            return {"order_id": order_id, "weight_kg": order["weight_kg"],
                    "status": order["status"]}

        if tool_name.startswith("ship_"):
            carrier = tool_name.split("_", 1)[1]
            max_kg, price = CARRIERS[carrier]
            if order["weight_kg"] > max_kg:
                # A refused booking ends the episode: the shipping window
                # is lost. This design choice matters -- if refusals were
                # free, "try every carrier, cheapest first" would beat
                # "look at the order first", and the agent would never
                # learn to gather information. Environment design shapes
                # what the policy learns. (README exercise 3.)
                order["status"] = "refused"
                self.episode_over = True
                return {"error": f"{carrier} refuses: {order['weight_kg']}kg "
                                 f"is over its {max_kg}kg limit. "
                                 f"Shipping window lost."}
            order["status"] = "shipped"
            order["carrier"] = carrier
            order["cost"] = price
            self.episode_over = True
            return {"order_id": order_id, "status": "shipped",
                    "carrier": carrier, "cost": price}

        if tool_name == "done":
            self.episode_over = True
            return {"note": "agent stopped"}

        return {"error": f"unknown tool {tool_name}"}
