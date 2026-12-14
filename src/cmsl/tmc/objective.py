import jax.numpy as np

from src.cmsl.tmc.fwd import (
    DU,
    DUP,
    J_SCALE,
    KQ,
    KS,
    U0,
    dirichlet_reaction_uy,
    solve_hook_load,
)


def _positive_part(x):
    return np.maximum(0.0, x)


def objective_from_reactions(TA, TB, TC):
    """ Load cases (Dirichlet on Γ_D):
      A: (ux, uy) = (0, -U0)
      B: (0, -(U0 + DU))  — extra downward perturbation
      C: (DUP, -U0)       — rightward perturbation at fixed uy
    """
    dTy = TB - TA
    dTx = TC - TA

    pen_v = _positive_part(TA / U0 - dTy / DU)
    pen_h = _positive_part(-dTx / DUP - TA / (10.0 * U0))

    J = J_SCALE * KQ * (
        -TB
        + 0.5 * KS * pen_v ** 2
        + 0.5 * KS * pen_h ** 2
    )
    return J, pen_v, pen_h


def hook_objective(problem, fwd_pred, rho_quad, u_a, u_P, solver_options):
    """Common ramp gives u_A; u_P is shared regularization reference for A/B/C."""
    sol_a = u_a

    sol_b = solve_hook_load(
        problem, fwd_pred, rho_quad, 0.0, -(U0 + DU), u_P,
        solver_options, newton_guess=sol_a,
    )
    sol_c = solve_hook_load(
        problem, fwd_pred, rho_quad, DUP, -U0, u_P,
        solver_options, newton_guess=sol_a,
    )

    ry_a = dirichlet_reaction_uy(
        problem, rho_quad, sol_a, 0.0, -U0, u_P,
    )
    ry_b = dirichlet_reaction_uy(
        problem, rho_quad, sol_b, 0.0, -(U0 + DU), u_P,
    )
    ry_c = dirichlet_reaction_uy(
        problem, rho_quad, sol_c, DUP, -U0, u_P,
    )

    TA = -ry_a
    TB = -ry_b
    TC = -ry_c

    J, pen_v, pen_h = objective_from_reactions(TA, TB, TC)

    dTy = TB - TA
    dTx = TC - TA
    diag = {
        "t0": TA,
        "ty_b": TB,
        "ty_c": TC,
        "d_ty": dTy,
        "d_tx": dTx,
        "ky": dTy / DU,
        "kyx": dTx / DUP,
        "pen_v": pen_v,
        "pen_h": pen_h,
    }
    return J, (sol_a, diag)
