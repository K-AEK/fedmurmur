# Tests

45 tests cover the maths, the protocol and the attacks the framework claims to stop. Run them with:

```bash
pytest -v
```

The images on this page are the recorded output of real runs.

![All 45 tests passing](images/tests.png)

## Attacks under test

Each of these tests plays the attacker, and passes only if the attack fails.

| Attack | Test |
|---|---|
| Read one agent's value | `test_default_policy_hides_individual_values` |
| Sum everyone, then everyone but one, and subtract | `test_differencing_attack_is_refused` |
| Hide text or arrays inside a "single number" | `test_scalar_policy` |
| Alter, redirect or replay a message | `test_tampering_and_replay_are_detected` |
| One agent gives orders to another | `test_agents_obey_only_the_coordinator` |
| Swap an agent's masking key | `test_coordinator_cannot_swap_keys` |
| Tell agents different stories about who dropped out | `test_coordinator_cannot_tell_two_stories_about_survivors` |
| Make an agent repeat a protocol step | `test_agents_refuse_to_repeat_steps` |
| Return wrong secret shares | `test_wrong_shares_are_detected` |
| Send damaged bytes (20,000 random variants) | `test_malformed_bytes_are_rejected` |
| Edit the audit log | `test_audit_log_detects_edits` |
| Poison the model with 3 hostile agents out of 12 | `test_defences_survive_hostile_agents` |

## Secure aggregation

The sum must be exact whichever phase an agent drops out in, and abandoned when too many leave.

![Secure aggregation tests passing](images/secagg.png)

## Maths checked independently

- The privacy cost of one release is compared with a numerical integral.
- The accountant's epsilon is compared with the known exact value for a single release.
- Neural network gradients are compared with finite differences.

## Examples

**Training with secure sums.** The last lines show an agent refusing to reveal its update.

![Output of the quickstart example](images/quickstart.png)

**Four compromised vehicles out of fifteen.**

![Accuracy of each strategy under attack](images/poisoning.png)

**Training until the privacy budget runs out.**

![Accuracy and epsilon during private training](images/private-training.png)

**Learning with no server, then electing a leader.**

![Output of the swarm example](images/swarm.png)

## Continuous integration

Every push runs lint, type checks, all tests and two examples on Python 3.12, 3.13 and 3.14. See [the workflow](../.github/workflows/ci.yml).
