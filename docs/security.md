# Security model

FedMurmur simulates a federation inside one Python process. Agents follow the real protocols, with real cryptography, so you can study what each party learns. The process itself is not a security boundary: code running in it can read any agent's memory.

## What agents defend against

| Threat | Defence |
|---|---|
| Someone reads the traffic | X25519 key agreement and ChaCha20-Poly1305, with one key per pair and direction |
| Someone alters, redirects or replays a message | Sender, recipient, topic and message number are authenticated, and old numbers are refused |
| A message contains hostile bytes | The decoder builds only plain data and arrays of listed types. It never uses pickle |
| The coordinator asks for one agent's value | The agent's policy refuses |
| The coordinator sums a tiny group | Agents require a minimum group, 3 by default |
| The coordinator sums a value over two groups and subtracts | An agent releases each value within one group only |
| The coordinator swaps masking keys | Keys are signed by each agent |
| The coordinator tells agents different stories about who dropped out | Agents sign one list of survivors, and unmask only if more than two thirds of the group signed the same one |
| Agents return wrong shares | Rebuilt secrets are checked against what was advertised |
| Too many agents disappear | The sum is abandoned and nothing is disclosed |

## What you must trust

- **Local functions.** Whoever writes the function passed to `map` decides what it returns. A function that returns zero for everyone except one agent defeats any aggregation. In a real deployment, agents would have to review or approve this code.
- **The key directory.** Agents learn each other's public keys from the network object. A real deployment needs a certificate authority or similar.
- **The coordinator, for differential privacy.** It adds the noise after computing the exact sum. The guarantee protects agents from people who see the released models, not from the coordinator.
- **Other agents, up to a limit.** If the coordinator works with other members of a group, they can subtract their own values from the sum.

## Known limits

- **Secure sums hide attackers too.** Nobody can inspect a masked update, so `FedAvg` has no defence against poisoning. An agent may also lie about its weight.
- **Robust rules and DASA disclose more.** They need a looser policy, and cannot be combined with a privacy budget.
- **No forward secrecy for messages.** Long-term keys encrypt traffic. Masking keys are fresh for every sum.
- **Floating-point noise.** Gaussian noise is sampled in ordinary floating point, which is open to the precision attacks described by Mironov (2012).
- **Privacy amplification assumes the sample is secret.** Sampling with a known `seed` gives repeatable experiments, not privacy.
- **Not constant time.** Secret sharing uses Python integers, which may leak through timing.

The code has not been audited.

## References

- Bonawitz et al., *Practical Secure Aggregation for Privacy-Preserving Machine Learning*, 2017
- McMahan et al., *Communication-Efficient Learning of Deep Networks from Decentralized Data*, 2017
- McMahan et al., *Learning Differentially Private Recurrent Language Models*, 2018
- Mironov, *On Significance of the Least Significant Bits for Differential Privacy*, 2012
- Mironov, Talwar and Zhang, *Rényi Differential Privacy of the Sampled Gaussian Mechanism*, 2019
- Canonne, Kamath and Steinke, *The Discrete Gaussian for Differential Privacy*, 2020
- Blanchard et al., *Machine Learning with Adversarial Tolerance: Byzantine-Tolerant Gradient Descent*, 2017
