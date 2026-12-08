"""Ten vehicles learn together with no server in the middle, then elect a leader.

Each vehicle sees only two of the six road surfaces. It trains alone, then
averages its model with its neighbours on a ring.
"""

import numpy as np
from sensors import fleet, new_model, readings

from fedmurmur import Federation, Policy, local_sgd, models
from fedmurmur.tree import add

rng = np.random.default_rng(0)
test_x, test_y = readings(2000, rng)
data = fleet(10, rng, samples=120, classes_each=2)
names = list(data)
ring = {n: [names[i - 1], names[(i + 1) % len(names)]] for i, n in enumerate(names)}
train = local_sgd(models.mlp_loss, learning_rate=0.05)


def improve(agent, weights):
    return add(weights, train(agent, weights)["delta"])


def score(agent, weights):
    return models.accuracy(weights, test_x, test_y)


def run(gossip_steps):
    swarm = Federation(data, policy=Policy(talk_to_peers=True), seed=0)
    fleet_models = swarm.cohort().broadcast(new_model(np.random.default_rng(1)))
    for _ in range(40):
        fleet_models = swarm.cohort().map(improve, fleet_models)
        if gossip_steps:
            fleet_models = fleet_models.gossip(ring, steps=gossip_steps)
    return swarm, fleet_models


_, alone = run(gossip_steps=0)
swarm, together = run(gossip_steps=3)
print(f"Average accuracy, each vehicle alone: {alone.cohort.map(score, alone).mean():.1%}")
print(f"Average accuracy, with gossip:        {swarm.cohort().map(score, together).mean():.1%}")


def announce(agent, weights):
    """Tell every other vehicle how well my model does on my own roads."""
    agent.state["bid"] = models.accuracy(weights, *agent.data)
    return {name: agent.state["bid"] for name in names if name != agent.name}


def vote(agent, inbox):
    bids = {**inbox, agent.name: agent.state["bid"]}
    leader = max(sorted(bids), key=bids.get)
    return [float(name == leader) for name in names]


votes = swarm.cohort().map(vote, swarm.cohort().map(announce, together).deliver()).sum()
print(
    f"Elected leader: {names[int(np.argmax(votes))]}, with {max(votes):.0f} of {len(names)} votes"
)
