"""Train under a fixed privacy budget. Training stops when the budget runs out."""

import numpy as np
from sensors import fleet, new_model, readings

from fedmurmur import Budget, Federation, Gaussian, PrivateFedAvg, fit, local_sgd, models

rng = np.random.default_rng(0)
test_x, test_y = readings(2000, rng)

federation = Federation(fleet(300, rng, samples=40), budget=Budget(epsilon=8, delta=1e-3))
result = fit(
    federation,
    new_model(rng),
    local_sgd(models.mlp_loss, learning_rate=0.1, epochs=3),
    strategy=PrivateFedAvg(Gaussian(noise=1.0, clip=1.0)),
    rounds=100,
    select=lambda fed: fed.sample(rate=0.2),
    evaluate=lambda weights: models.accuracy(weights, test_x, test_y),
)
for r in result.history[::5]:
    print(f"round {r.number:3}  accuracy {r.metric:.1%}  epsilon {r.epsilon:.2f}")
last = result.history[-1]
print(f"\nStopped by the budget: {result.stopped_by_budget}, after round {last.number}")
print(f"Final accuracy {last.metric:.1%}, epsilon {last.epsilon:.2f}")
