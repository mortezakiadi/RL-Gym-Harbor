"""Generates the Stage 2/3 task set for the multi-turn shipping gym.

Same warehouse as the lab: usps (max 5 kg, $5), ups (max 10 kg, $10),
fedex (max 30 kg, $20). Each task is one order. Unlike Part 2, the weight is
NOT in the instruction: the agent must call get_order to learn it, as in Part 1.

Three files are written, one per image, so no container holds more than it needs:
  instructions.json  -> agent image    (task text only, no weights, no answers)
  orders.json        -> gym image      (the world's data: weights)
  ground_truth.json  -> runner image   (the answer key, for the verifier only)

Two splits: "eval" (100 orders, used for benchmarking in Stage 2 and before/after
Stage 3) and "train" (400 different orders, used only for training in Stage 3).
"""
import json
import random
from pathlib import Path

CARRIERS = {"usps": (5, 5), "ups": (10, 10), "fedex": (30, 20)}


def cheapest_valid_carrier(weight_kg):
    return min((price, name) for name, (max_kg, price) in CARRIERS.items() if weight_kg <= max_kg)[1]


def main():
    rng = random.Random(2026)
    out = Path(__file__).parent
    instructions, orders, truth = {}, {}, {}
    for split, start, count in (("eval", 1, 100), ("train", 1001, 400)):
        for i in range(start, start + count):
            oid = f"O-{i:04d}"
            # Balanced on purpose: one third of orders per best carrier. With plain
            # uniform weights (1-28 kg), fedex is best for 2 of every 3 orders, so a
            # model that always says "fedex" without looking would score ~0.8.
            low, high = [(1, 5), (6, 10), (11, 28)][rng.randrange(3)]
            weight = rng.randint(low, high)
            tid = f"ship-{oid}"
            instructions[tid] = {
                "split": split, "order_id": oid,
                "instruction": f"Ship order {oid} with the cheapest carrier that can carry it.",
            }
            orders[oid] = {"weight_kg": weight, "status": "pending", "carrier": None}
            truth[tid] = {"order_id": oid, "weight_kg": weight,
                          "best_carrier": cheapest_valid_carrier(weight)}
    (out / "instructions.json").write_text(json.dumps(instructions, indent=1))
    (out / "orders.json").write_text(json.dumps(orders, indent=1))
    (out / "ground_truth.json").write_text(json.dumps(truth, indent=1))
    best = [t["best_carrier"] for t in truth.values()]
    print(f"{len(truth)} tasks; best carrier mix:",
          {c: best.count(c) for c in CARRIERS})


if __name__ == "__main__":
    main()
