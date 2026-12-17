"""The verifier: the grader. Plays the role of tasks/<id>/tests/test.sh.

The contract is the same as Harbor's:
  input : the trajectory (what the agent did) + the final state (how data changed)
  output: a reward, a number from 0 to 1

Note what the verifier does NOT see: the policy, the model, the gym's code.
Only the evidence. That is the Harbor contract.
"""

from .environment import cheapest_valid_carrier, SEED_ORDERS


def verify(task, trajectory, final_state):
    """Score one episode. Returns (reward, reason)."""
    order_id = task["order_id"]
    order = final_state[order_id]
    weight = SEED_ORDERS[order_id]["weight_kg"]
    best = cheapest_valid_carrier(weight)

    if order["status"] == "refused":
        return 0.0, "a carrier refused the package and the window was lost"

    if order["status"] != "shipped":
        return 0.0, "order was never shipped"

    if order["carrier"] == best:
        return 1.0, f"shipped with the cheapest valid carrier ({best})"

    return 0.4, (f"shipped with {order['carrier']}, but {best} "
                 f"was cheaper for {weight}kg")
