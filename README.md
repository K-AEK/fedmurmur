# FedMurmur

[![CI](https://github.com/K-AEK/fedmurmur/actions/workflows/ci.yml/badge.svg)](https://github.com/K-AEK/fedmurmur/actions/workflows/ci.yml)

A Python framework for simulating federated learning and other multi-agent programs. It is in the spirit of TensorFlow Federated, with one difference: **each agent has its own keys and privacy policy, and refuses requests that break it.**

```python
from fedmurmur import Federation, fit, local_sgd, models

federation = Federation({"car-1": (x1, y1), "car-2": (x2, y2), ...})

result = fit(federation, weights, local_sgd(models.mlp_loss), rounds=10)
```

By default, the coordinator only ever learns sums. Asking for more fails:

```
>>> updates["delta"].reveal()
PolicyViolation: car-00 only takes part in sums
```

It runs in plain Python, with NumPy and `cryptography` as the only dependencies.

![Training with secure sums, then an agent refusing to reveal its update](docs/images/quickstart.png)

**Documentation:** [User guide](docs/guide.md) · [Tests and screenshots](docs/testing.md) · [Security model](docs/security.md)

## Install

You need Python 3.12 or later.

```bash
git clone https://github.com/K-AEK/fedmurmur
cd fedmurmur
pip install -e ".[dev]"
python examples/quickstart.py
```

## What it does

- **Secure aggregation.** Updates are masked so that only their sum can be read, even when agents drop out halfway. The protocol follows Bonawitz et al. (2017), in the variant that resists a coordinator who lies about who dropped out.
- **Differential privacy with a hard budget.** Every noisy release is charged to an accountant. Training stops when the budget is spent.
- **Defences against hostile agents.** DASA, median, trimmed mean and Krum, plus a hook to simulate compromised agents.
- **Multi-agent programs.** Agents have private memory, roles and regions. They can write to each other, or average models by gossip with no server in the middle.
- **A hostile network.** Every message is encrypted, authenticated and numbered. You can inject dropouts and tamper with traffic.
- **An audit log.** Each disclosure is recorded in a hash chain.

## Write your own federated program

`map` runs a function inside every agent and leaves the results there. You get a `Placed` value, which is only a handle. To learn something from it, you have to ask the agents.

```python
def measure(agent, threshold):
    return {"over": float((agent.data > threshold).sum()), "total": float(len(agent.data))}


counts = federation.cohort(region="north").map(measure, 120.0)
totals = counts.sum()  # a secure sum: {"over": ..., "total": ...}
```

| Operation | Who learns what |
|---|---|
| `cohort.broadcast(value)` | Agents receive a value |
| `cohort.map(function, ...)` | Nobody learns anything new |
| `placed.sum()`, `placed.mean()` | The coordinator learns the total over the group |
| `placed.sum(privacy=Gaussian(...))` | The same, clipped, with noise added to the result |
| `placed.deliver()`, `placed.gossip(...)` | Chosen peers learn each other's values |
| `placed.reveal()`, `placed.aggregate(rule)` | The coordinator learns individual values |

The last two rows only work if the agents' `Policy` allows them.

## Results

**Compromised vehicles.** Accuracy after 15 rounds with 4 hostile vehicles out of 15, averaged over 5 seeds on synthetic data (`examples/poisoning.py`).

| Strategy | Agents reveal | No attack | Flipped labels | Reversed updates |
|---|---|--:|--:|--:|
| FedAvg | only sums | **91.4%** | 81.7% | 14.6% |
| DASA | one number each | 91.2% | **91.5%** | 71.1% |
| Median | their updates | 91.3% | 89.6% | 87.9% |
| Trimmed mean | their updates | 91.3% | 89.7% | 87.8% |
| Krum | their updates | 90.6% | 90.5% | **90.5%** |

Privacy and robustness pull in opposite directions: the more agents hide, the harder it is to spot a liar. DASA sits in between. It stops bad data while updates stay hidden, but it trusts the loss that agents report, so an attacker who lies about it gets through.

DASA (Data-based Adaptive Selective Aggregation) comes from the 2025 engineering thesis I co-authored on federated learning for autonomous driving. You can watch it work in my [visual simulator](https://github.com/K-AEK/federated-learning-simulator).

**Private training.** 300 vehicles reach about 94% accuracy in 39 rounds, then the budget of ε = 8 (δ = 10⁻³) stops training (`examples/private_training.py`). Results vary a little from run to run, because the noise is never seeded.

**No server.** Ten vehicles that each see 2 of 6 road surfaces reach 32.8% accuracy alone and 69.5% with gossip (`examples/swarm.py`).

**Cost of one secure sum** on a laptop, with all agents in one process (`examples/cost.py`).

| Agents | Parameters | Time | Traffic per agent |
|--:|--:|--:|--:|
| 10 | 100,000 | 0.1 s | 0.8 MB |
| 30 | 100,000 | 0.5 s | 0.8 MB |
| 100 | 100,000 | 5.4 s | 0.9 MB |

The work grows with the square of the group size or faster, so sample a few dozen agents per round rather than thousands.

## Tests

45 tests pass, and many of them play the attacker: forged and replayed messages, a lying coordinator, corrupted shares, and sums built to expose one agent. [See what each attack does](docs/testing.md).

![Secure aggregation tests passing](docs/images/secagg.png)

## Security

[docs/security.md](docs/security.md) lists what is protected, against whom, and what is not. In short: this is a research and simulation tool. It has not been audited, so do not use it to protect real people's data.

## Code map

```
src/fedmurmur/
  federation.py   Federation, Cohort, Placed: the programming model
  agent.py        Agents, and the checks they make before answering
  secagg.py       Secure aggregation, with shamir.py for secret sharing
  network.py      Encrypted in-memory network with failures
  identity.py     Keys, sealed messages, signatures
  privacy.py      Noise and the privacy accountant
  learning.py     Local SGD, strategies, training loop
  robust.py       Median, trimmed mean, Krum
  tree.py         Nested values, and a serializer that never runs code
```

Run the checks with `pytest`, `ruff check .` and `mypy`.

## License

MIT
