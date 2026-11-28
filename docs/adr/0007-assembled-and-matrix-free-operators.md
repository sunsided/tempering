# 0007. FEM supports assembled and matrix-free operators equally

Status: Accepted
Date: 2026-11-27

## Context

Assembled sparse matrices are the classic path and make preconditioners easy. Matrix-free
operators need no matrix storage, which matters on small targets and for nonlinear problems
whose tangent changes every iteration.

## Decision

Solvers in `femto-solve` are written against operator traits that take `&self` and a scratch
slice, not against a matrix type. Assembly into CSR and matrix-free element loops both
implement those traits. Dirichlet conditions are applied as `P A P + (I - P)` through the
`Constrained` wrapper, which works for both, instead of manipulating matrix rows.
`femto-dynamics` uses the matrix-free path for Newton-CG with Hessian actions.

## Consequences

- Every solver, preconditioner and integrator works with both representations.
- Preconditioners that need matrix entries (Jacobi) are expressed through a diagonal query
  so that matrix-free operators can provide them too.
