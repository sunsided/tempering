# 0006. Asymmetric proposals require a Hastings correction

Status: Accepted
Date: 2026-11-27

## Context

Metropolis acceptance samples the Boltzmann distribution only when proposals are symmetric.
Many useful moves are not (biased relocation, moves from a variable-size neighbourhood), and
silently treating them as symmetric biases the result.

## Decision

`Proposal` is for symmetric moves. Asymmetric moves implement `HastingsProposal`, which also
returns the log of the proposal-probability ratio, and the acceptance rule adds it. Integer
energies get the same correction without floating point, through `FixedLogProbability`
(Q15.16 nats) and `accept_integer_hastings`. The annealer always calls the Hastings form;
a symmetric proposal is passed through the `Symmetric` adapter, which reports a zero
correction.

## Consequences

- Correctness of the sampler does not depend on the caller remembering the correction.
- Heuristic acceptance rules (`Threshold`, `Descent`, `Lexicographic`) ignore the
  correction by design; their documentation says they are not Boltzmann samplers.
