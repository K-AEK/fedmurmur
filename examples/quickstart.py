"""Train a shared model without any vehicle showing its data or its update."""

import numpy as np
from sensors import fleet, new_model, readings

from fedmurmur import Faults, Federation, PolicyViolation, fit, local_sgd, models

rng = np.random.default_rng(0)
test_x, test_y = readings(2000, rng)

federation = Federation(fleet(20, rng), faults=Faults(dropout=0.1), seed=0)
train = local_sgd(models.mlp_loss, learning_rate=0.1, epochs=3)

result = fit(
    federation,
    new_model(rng),
    train,
    rounds=10,
    select=lambda fed: fed.sample(12),
    evaluate=lambda weights: models.accuracy(weights, test_x, test_y),
)
for r in result.history:
    print(f"round {r.number:2}  accuracy {r.metric:.1%}{'' if r.completed else '  (aborted)'}")

updates = federation.sample(12).map(train, result.weights)
try:
    updates["delta"].reveal()
except PolicyViolation as refusal:
    print(f"\nAsking for individual updates: {refusal}")

print(f"{federation.traffic.messages} encrypted messages, {federation.traffic.bytes / 1e6:.1f} MB")
print(f"{len(federation.audit)} disclosures logged, log intact: {federation.audit.verify()}")
