"""Compare defences when 4 of 15 vehicles are compromised."""

import numpy as np
from sensors import CLASSES, fleet, new_model, readings

from fedmurmur import DASA, FedAvg, Federation, Policy, Reveal, Robust, fit, local_sgd, models
from fedmurmur import robust as rules
from fedmurmur.tree import tree_map

VEHICLES, HOSTILE, ROUNDS, SEEDS = 15, 4, 15, 5

STRATEGIES = {
    "FedAvg": (FedAvg(), Reveal.AGGREGATES),
    "DASA": (DASA(), Reveal.SCALARS),
    "Median": (Robust(rules.median), Reveal.EVERYTHING),
    "Trimmed mean": (Robust(rules.trimmed_mean(0.3)), Reveal.EVERYTHING),
    "Krum": (Robust(rules.krum(HOSTILE, keep=5)), Reveal.EVERYTHING),
}


def reverse_update(agent, update):
    """Push the model the wrong way, and report an honest-looking loss."""
    return {**update, "delta": tree_map(lambda d: -3 * d, update["delta"])}


def accuracy(strategy, reveal, threat, seed):
    rng = np.random.default_rng(seed)
    data = fleet(VEHICLES, rng)
    hostile = list(data)[:HOSTILE]
    if threat == "flipped labels":
        for name in hostile:
            x, y = data[name]
            data[name] = x, (y + 1) % CLASSES
    federation = Federation(data, policy=Policy(reveal=reveal), seed=seed)
    if threat == "reversed updates":
        for name in hostile:
            federation.agent(name).attack = reverse_update
    train = local_sgd(models.mlp_loss, learning_rate=0.1, epochs=3)
    result = fit(federation, new_model(rng), train, strategy=strategy, rounds=ROUNDS)
    return models.accuracy(result.weights, *readings(2000, rng))


if __name__ == "__main__":
    threats = ["no attack", "flipped labels", "reversed updates"]
    print(f"{'':14}{'agents reveal':>15}" + "".join(f"{threat:>18}" for threat in threats))
    for name, (strategy, reveal) in STRATEGIES.items():
        scores = [
            np.mean([accuracy(strategy, reveal, threat, seed) for seed in range(SEEDS)])
            for threat in threats
        ]
        print(f"{name:14}{reveal.name.lower():>15}" + "".join(f"{s:>18.1%}" for s in scores))
