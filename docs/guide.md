# User guide

1. [Core ideas](#core-ideas)
2. [Train a model](#train-a-model)
3. [Write your own program](#write-your-own-program)
4. [Choose agents](#choose-agents)
5. [Set the privacy policy](#set-the-privacy-policy)
6. [Pick a strategy](#pick-a-strategy)
7. [Add differential privacy](#add-differential-privacy)
8. [Let agents talk to each other](#let-agents-talk-to-each-other)
9. [Simulate failures and attacks](#simulate-failures-and-attacks)
10. [Use your own model](#use-your-own-model)
11. [Inspect the audit log](#inspect-the-audit-log)
12. [Errors](#errors)
13. [How a secure sum works](#how-a-secure-sum-works)

The examples build on each other, so run them in order.

## Core ideas

| Object | Role |
|---|---|
| `Federation` | The coordinator and all its agents |
| `Agent` | A participant with its own data, keys and policy |
| `Cohort` | The agents taking part in a round |
| `Placed` | A value that exists once per agent and has not left them |

A round always has three steps: **choose** agents, **run** a function inside them, **aggregate** the results.

## Train a model

Each agent owns a private `(x, y)` dataset. Here, 10 vehicles learn to tell 3 classes apart.

```python
import numpy as np
from fedmurmur import Federation, fit, local_sgd, models

rng = np.random.default_rng(0)
centres = rng.normal(0, 2, (3, 5))


def make_data(count):
    y = rng.integers(3, size=count)
    return centres[y] + rng.normal(0, 1, (count, 5)), y


data = {f"car-{i}": make_data(60) for i in range(10)}
test_x, test_y = make_data(500)

federation = Federation(data, seed=0)
weights = models.init_mlp([5, 16, 3], rng)  # 5 inputs, 16 hidden units, 3 classes
train = local_sgd(models.mlp_loss, learning_rate=0.1, epochs=2)

result = fit(
    federation,
    weights,
    train,
    rounds=10,
    evaluate=lambda w: models.accuracy(w, test_x, test_y),
)
print(result.history[-1].metric)
```

| `fit` option | Role | Default |
|---|---|---|
| `strategy` | How updates are combined | `FedAvg()` |
| `rounds` | Number of rounds | `10` |
| `select` | Function that picks the agents of each round | everyone |
| `momentum` | Server momentum | `0.0` |
| `evaluate` | Function that scores the model after each round | none |

`fit` returns the final `weights`, a `history` with one entry per round, and `stopped_by_budget`.

`local_sgd` accepts `learning_rate`, `epochs`, `batch_size` and `proximal`. A positive `proximal` gives FedProx, which helps when agents hold very different data.

## Write your own program

`map` runs a function inside every agent. The first argument is the agent. The others are sent by the coordinator.

```python
def count_above(agent, threshold):
    x, y = agent.data
    return {"above": float((x > threshold).sum()), "samples": float(len(y))}


counts = federation.cohort().map(count_above, 1.5)
totals = counts.sum()
print(totals["above"], totals["samples"])
```

Inside the function you can use `agent.name`, `agent.data`, `agent.tags`, `agent.rng`, and `agent.state`, a private memory that lasts between rounds.

Return numbers, NumPy arrays, or dicts, lists and tuples of them. Refer to one part with `counts["above"]`.

When you need several totals, release them in one sum, as above. It is faster, and it avoids refusals when agents drop out: an agent never releases the same value in two different groups.

## Choose agents

```python
tags = {name: {"region": "north" if i < 5 else "south"} for i, name in enumerate(data)}
federation = Federation(data, tags=tags, seed=0)

federation.cohort()                # everyone
federation.cohort(region="north")  # one region
federation.sample(6)               # 6 random agents
federation.sample(rate=0.5)        # each agent with probability one half

for region, group in federation.cohort().groups("region").items():
    print(region, group.map(lambda agent: float(len(agent.data[1]))).sum())
```

`sample` starts a new round: failed agents come back, and new failures are drawn. `cohort` does not.

## Set the privacy policy

The policy is set when you create the federation and applies to all its agents. Each agent checks it before answering.

| `Policy` option | Role | Default |
|---|---|---|
| `reveal` | Level of detail agents accept to show | `Reveal.AGGREGATES` |
| `min_group` | Smallest group whose sum may be released | `3` |
| `talk_to_peers` | Allows sending values to other agents | `False` |

| Level | Agents show |
|---|---|
| `Reveal.AGGREGATES` | Only sums over a group |
| `Reveal.SCALARS` | Also a few single numbers, 8 at most per request |
| `Reveal.EVERYTHING` | Also their full updates |

```python
from fedmurmur import Policy, PolicyViolation, Reveal

values = federation.cohort().map(lambda agent: float(len(agent.data[1])))
try:
    values.reveal()
except PolicyViolation as refusal:
    print(refusal)  # car-0 only takes part in sums
```

## Pick a strategy

| Strategy | Principle | Level needed |
|---|---|---|
| `FedAvg()` | Mean weighted by sample count | `AGGREGATES` |
| `PrivateFedAvg(Gaussian(...))` | Clipped mean with noise | `AGGREGATES` |
| `DASA()` | Keeps agents whose loss is between the first and third quartiles | `SCALARS` |
| `Robust(robust.median)` | Median of each parameter | `EVERYTHING` |
| `Robust(robust.trimmed_mean(0.2))` | Mean without the highest and lowest 20% | `EVERYTHING` |
| `Robust(robust.krum(hostile=2, keep=3))` | Mean of the updates closest to their neighbours | `EVERYTHING` |

Use `FedAvg` when you trust every agent, `DASA` when some may have bad data, and Krum or the median when some may send false updates.

```python
from fedmurmur import DASA

federation = Federation(data, policy=Policy(reveal=Reveal.SCALARS), seed=0)
result = fit(federation, weights, train, strategy=DASA(), rounds=10)
print(models.accuracy(result.weights, test_x, test_y))
```

DASA keeps about half of the agents, and those must still form a group of `min_group`. Plan for at least 7 agents per round, and more if you simulate failures.

To write a strategy, define a `combine` method that returns the change to apply to the model. `updates` holds what `local_sgd` returns: `delta`, `samples`, `loss` and `reliability`.

```python
class HalfStep:
    """Plain mean, applied at half strength."""

    def combine(self, updates):
        return [
            {key: 0.5 * value for key, value in layer.items()}
            for layer in updates["delta"].mean()
        ]


federation = Federation(data, seed=0)
result = fit(federation, weights, train, strategy=HalfStep(), rounds=3)
```

## Add differential privacy

```python
from fedmurmur import Budget, Gaussian, PrivateFedAvg

federation = Federation(data, budget=Budget(epsilon=20, delta=1e-2))
strategy = PrivateFedAvg(Gaussian(noise=1.0, clip=1.0))
result = fit(federation, weights, train, strategy=strategy, rounds=100)
print(len(result.history), result.stopped_by_budget, federation.accountant.epsilon)
```

- `clip` limits the influence of each agent, and `noise` sets how much noise is added.
- With a budget, sums without noise are refused.
- Training stops before the budget is exceeded.
- `sample(rate=...)` uses less budget, because nobody knows who took part. Each draw then allows a single release.
- You need many agents for good accuracy. `examples/private_training.py` uses 300. With 10, as here, noise dominates.

## Let agents talk to each other

Agents must allow it with `talk_to_peers=True`.

**Messages.** Each agent returns a dict from recipient to message. `deliver()` gives everyone an inbox, a dict from sender to message.

```python
names = list(data)
swarm = Federation(data, policy=Policy(talk_to_peers=True, reveal=Reveal.SCALARS), seed=0)


def write(agent):
    return {name: float(agent.data[0].mean()) for name in names if name != agent.name}


def read(agent, inbox):
    return max(inbox.values())


letters = swarm.cohort().map(write)
print(swarm.cohort().map(read, letters.deliver()).reveal())
```

**Gossip.** Each step moves every agent towards its neighbours, until all of them hold nearly the overall mean. Neighbours must list each other.

```python
ring = {name: [names[i - 1], names[(i + 1) % len(names)]] for i, name in enumerate(names)}
numbers = swarm.cohort().map(lambda agent: float(agent.name[-1]))
print(numbers.gossip(ring, steps=100).reveal())  # about 4.5 everywhere
```

`examples/swarm.py` trains a full model this way.

## Simulate failures and attacks

```python
from fedmurmur import Faults

federation = Federation(data, faults=Faults(dropout=0.1), seed=0)


def exaggerate(agent, update):
    return {**update, "samples": 1000.0}  # lies about how much data it has


federation.agent("car-0").attack = exaggerate
result = fit(federation, weights, train, rounds=5)
print([r.completed for r in result.history])
```

- `dropout` is the chance that an agent fails during a round. If too many fail, the round is abandoned and the model stays as it was.
- `attack` rewrites the result of every function that agent runs.
- `federation.network.tamper` can intercept or change encrypted messages.

## Use your own model

`local_sgd` accepts any function that maps `(weights, x, y)` to the loss of each sample and the gradient of their mean.

```python
def linear_loss(w, x, y):
    error = x @ w["w"] + w["b"] - y
    gradient = {"w": 2 * x.T @ error / len(y), "b": float(2 * error.mean())}
    return error**2, gradient


federation = Federation(data, seed=0)
start = {"w": np.zeros(5), "b": 0.0}
result = fit(federation, start, local_sgd(linear_loss, learning_rate=0.01), rounds=5)
print(result.weights)
```

For PyTorch or TensorFlow, write your own training function instead of using `local_sgd`. It receives `(agent, weights)` and returns `delta` (new weights minus old, as NumPy arrays) and `samples`. DASA also needs `loss` and `reliability`.

## Inspect the audit log

```python
for entry in federation.audit:
    print(entry.kind, entry.what, len(entry.agents))
print(federation.audit.verify())  # True if nobody edited the log
print(federation.traffic.messages, federation.traffic.bytes)
```

The log records everything the coordinator learned, as `sum`, `noisy sum` or `reveal`. Store `federation.audit.head` elsewhere to detect a complete rewrite.

## Errors

All of them inherit from `MurmurError`.

| Error | Meaning | What to do |
|---|---|---|
| `PolicyViolation` | An agent refused the request | Ask for less, or loosen the policy |
| `GroupTooSmall` | The group is too small to hide one agent | Choose more agents |
| `ProtocolAborted` | Too many agents dropped out | Start a new round |
| `BudgetExhausted` | The privacy budget is spent | Stop |
| `SecurityError` | A message was forged, altered or replayed | Find the cause |

`fit` handles `GroupTooSmall`, `ProtocolAborted` and `BudgetExhausted` for you.

## How a secure sum works

Each agent hides its value under random masks that cancel out in the sum.

1. **Advertise.** Each agent creates a key for this sum and signs it.
2. **Share.** It splits its secrets into pieces and sends them, encrypted, to the other agents.
3. **Mask.** It uploads its masked value, which is unreadable alone.
4. **Consent.** The remaining agents sign the same list of survivors.
5. **Unmask.** They hand over the pieces that remove the leftover masks from the sum.

More than two thirds of the group must stay until the end. Otherwise the sum is abandoned and nothing is disclosed.
