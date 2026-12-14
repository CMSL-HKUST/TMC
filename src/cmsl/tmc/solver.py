# Newton wrapper + ad_wrapper (reuses jax_fem.solver helpers).
# Diagnosis: [Newton] per step; on NaN/Inf call debug_min_j then assert (like jax_fem.solver).
# Rollback on failure is commented below for later recovery.

import time
import logging
import jax
import jax.numpy as np

from src.jax_fem.solver import (
    apply_bc_vec,
    get_A,
    linear_incremental_solver,
    implicit_vjp,
)

logger = logging.getLogger(__name__)


def _debug_j_on_fail(problem, dofs, tag):
    if hasattr(problem, 'debug_min_j'):
        problem.debug_min_j(problem.unflatten_fn_sol_list(dofs), tag=tag)


def solver(problem, solver_options=None):
    if solver_options is None:
        solver_options = {}

    start = time.perf_counter()

    if 'initial_guess' in solver_options:
        initial_guess = jax.lax.stop_gradient(solver_options['initial_guess'])
        dofs = jax.flatten_util.ravel_pytree(initial_guess)[0]
    else:
        if hasattr(problem, 'P_mat'):
            dofs = np.zeros(problem.P_mat.shape[1])
        else:
            dofs = np.zeros(problem.num_total_dofs_all_vars)

    rel_tol = solver_options['rel_tol'] if 'rel_tol' in solver_options else 1e-7
    tol = solver_options['tol'] if 'tol' in solver_options else 5e-6
    max_iter = solver_options.get('max_iter', None)

    problem.last_solve_success = True
    problem.last_failed_sol_list = None
    initial_dofs = dofs.copy()

    def newton_update_helper(dofs_local):
        sol_list = problem.unflatten_fn_sol_list(dofs_local)
        res_list = problem.newton_update(sol_list)
        res_vec = jax.flatten_util.ravel_pytree(res_list)[0]
        res_vec = apply_bc_vec(res_vec, dofs_local, problem)
        if hasattr(problem, 'P_mat'):
            res_vec = problem.P_mat.T @ res_vec
        A = get_A(problem)
        return res_vec, A

    res_vec, A = newton_update_helper(dofs)
    res_val = np.linalg.norm(res_vec)
    res_val_initial = res_val if res_val != 0. else 1.0
    rel_res_val = res_val / res_val_initial
    print(f"[Newton] iter=0, res={float(res_val):.3e}", flush=True)

    iter_count = 0
    while (rel_res_val > rel_tol) and (res_val > tol):
        iter_count += 1
        dofs = linear_incremental_solver(problem, res_vec, A, dofs, solver_options)
        res_vec, A = newton_update_helper(dofs)
        res_val = np.linalg.norm(res_vec)
        rel_res_val = res_val / res_val_initial
        print(f"[Newton] iter={iter_count}, res={float(res_val):.3e}", flush=True)

        if (not np.isfinite(res_val)) or (not np.all(np.isfinite(dofs))):
            _debug_j_on_fail(problem, dofs, tag=f"newton{iter_count}_fail")
            problem.last_solve_success = False
            problem.last_failed_sol_list = problem.unflatten_fn_sol_list(dofs)
            dofs = initial_dofs
            break

        converged = (res_val <= tol) or (rel_res_val <= rel_tol)
        if converged:
            break

        if (max_iter is not None) and (iter_count >= int(max_iter)):
            problem.last_solve_success = False
            problem.last_failed_sol_list = problem.unflatten_fn_sol_list(dofs)
            dofs = initial_dofs
            break

    if not np.isfinite(res_val) or not np.all(np.isfinite(dofs)):
        _debug_j_on_fail(problem, dofs, tag="final_fail")
    # assert np.all(np.isfinite(res_val)), "res_val contains NaN, stop the program!"
    # assert np.all(np.isfinite(dofs)), "dofs contains NaN, stop the program!"

    if hasattr(problem, 'P_mat'):
        dofs = problem.P_mat @ dofs

    sol_list = problem.unflatten_fn_sol_list(dofs)
    jax.block_until_ready(dofs)
    problem.last_newton_iterations = int(iter_count)
    problem.last_solve_wall_time = time.perf_counter() - start
    logger.info(
        f"TM_solver: finished in {problem.last_solve_wall_time:.3f}s, "
        f"iters={iter_count}, success={problem.last_solve_success}"
    )
    return sol_list


def ad_wrapper(problem, solver_options=None, adjoint_solver_options=None):

    @jax.custom_vjp
    def fwd_pred(params):
        problem.set_params(params)
        sol_list = solver(problem, solver_options or {})
        return sol_list

    def f_fwd(params):
        sol_list = fwd_pred(params)
        return sol_list, (params, sol_list)

    def f_bwd(res, v):
        params, sol_list = res
        vjp_result = implicit_vjp(problem, sol_list, params, v, adjoint_solver_options or {})
        return (vjp_result,)

    fwd_pred.defvjp(f_fwd, f_bwd)
    return fwd_pred
