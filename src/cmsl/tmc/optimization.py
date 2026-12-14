import os
import jax
import jax.numpy as np
import numpy as onp

from src.jax_fem.utils import save_sol
from src.jax_fem.mma import optimize as mma_optimize
from src.cmsl.tmc.solver import ad_wrapper
from src.cmsl.tmc.topology_filter import advance_beta
from src.cmsl.tmc.fwd import (
    fields_from_x,
    region_id_field,
    rho_quad_from_x,
    solve_u_ini,
)
from src.cmsl.tmc.objective import hook_objective


class ContactTopologyOptimizer:

    def __init__(
        self,
        problem,
        *,
        volfrac=0.34,
        n_adaptive=10,
        ramp_sparse_start=None,
        ramp_sparse_period=5,
        full_load_only_start=10**9,
        solver_options=None,
        adjoint_solver_options=None,
    ):
        self.problem = problem
        self.fe = problem.fe
        self.volfrac = float(volfrac)
        self.n_adaptive = int(n_adaptive)
        rs = self.n_adaptive if ramp_sparse_start is None else int(ramp_sparse_start)
        self.ramp_sparse_start = rs
        self.ramp_sparse_period = max(1, int(ramp_sparse_period))
        self.full_load_only_start = int(full_load_only_start)
        self.solver_options = solver_options or {'spsolve_solver': {}}
        adj = adjoint_solver_options or self.solver_options
        self.fwd_pred = ad_wrapper(
            problem, solver_options=self.solver_options, adjoint_solver_options=adj
        )
        self.sol_guess = [np.zeros((self.fe.num_total_nodes, self.fe.vec))]
        # iteration_counter: number of completed MMA objective evaluations
        self.iteration_counter = 0
        self.vtk_counter = 0
        problem.topology_filter.beta = 1.0

    def _advance_beta(self):
        tf = self.problem.topology_filter
        tf.beta = advance_beta(tf.beta, self.iteration_counter)

    def _use_ramp(self):
        c = self.iteration_counter
        if c < self.n_adaptive:
            return True
        if c >= self.full_load_only_start:
            return False
        if c < self.ramp_sparse_start:
            return False
        return (c % self.ramp_sparse_period) == 0

    def _solve_mode_label(self):
        if self._use_ramp():
            phase = "adaptive_ramp" if self.iteration_counter < self.n_adaptive else "sparse_ramp"
            return phase
        return "full_load"

    def _solve(self, x_flex):
        rho_quad = rho_quad_from_x(self.problem, x_flex)
        use_ramp = self._use_ramp()
        return solve_u_ini(
            self.problem,
            self.fwd_pred,
            rho_quad,
            self.solver_options,
            use_ramp=use_ramp,
            sol_guess=self.sol_guess[0],
        )

    def _save_state(self, x_flex, output_dir):
        onp.save(f"{output_dir}/x_flex.npy", onp.asarray(x_flex))
        onp.save(f"{output_dir}/sol_guess.npy", onp.asarray(self.sol_guess[0]))
        onp.save(
            f"{output_dir}/optimizer_state.npy",
            {
                "iteration_counter": int(self.iteration_counter),
                "vtk_counter": int(self.vtk_counter),
                "beta": float(self.problem.topology_filter.beta),
                "n_adaptive": int(self.n_adaptive),
                "ramp_sparse_start": int(self.ramp_sparse_start),
                "ramp_sparse_period": int(self.ramp_sparse_period),
                "full_load_only_start": int(self.full_load_only_start),
                "volfrac": float(self.volfrac),
            },
        )
    def _load_state(self, output_dir):
        paths = (
            f"{output_dir}/x_flex.npy",
            f"{output_dir}/sol_guess.npy",
            f"{output_dir}/optimizer_state.npy",
        )
        if not all(os.path.isfile(p) for p in paths):
            return None

        x_flex = np.asarray(onp.load(paths[0]))
        sol = np.asarray(onp.load(paths[1]))
        self.sol_guess = [sol]
        self.solver_options["initial_guess"] = self.sol_guess

        st = onp.load(paths[2], allow_pickle=True).item()
        self.iteration_counter = int(st["iteration_counter"])
        self.vtk_counter = int(st["vtk_counter"])
        self.problem.topology_filter.beta = float(st["beta"])

        print(
            f"[resume] iter={self.iteration_counter} vtk={self.vtk_counter} "
            f"beta={float(self.problem.topology_filter.beta):.3f} "
            f"next_mode={self._solve_mode_label()}",
            flush=True,
        )
        return x_flex

    def _output_vtk(self, x_flex, sol, output_dir):
        rho_phys, _ = fields_from_x(self.problem, x_flex)
        sol_3d = onp.hstack((onp.asarray(sol), onp.zeros((len(sol), 1))))
        path = f"{output_dir}/vtk/opt_{self.vtk_counter:03d}.vtu"
        save_sol(
            self.fe,
            sol_3d,
            path,
            cell_infos=[
                ('rho_hat', onp.asarray(rho_phys[:, 0], dtype=onp.float32)),
                ('region', onp.asarray(region_id_field(self.problem))),
            ],
        )
        self.vtk_counter += 1

    def _create_objective_handle(self, output_dir):
        os.makedirs(f"{output_dir}/vtk", exist_ok=True)

        def objective_handle(x_flex):
            it = self.iteration_counter + 1
            mode = self._solve_mode_label()
            print(f"[mma] iter {it} ({mode}): forward + adjoint", flush=True)

            def J(x):
                u_a, u_P = self._solve(x)
                rho_quad = rho_quad_from_x(self.problem, x)
                return hook_objective(
                    self.problem,
                    self.fwd_pred,
                    rho_quad,
                    u_a,
                    u_P,
                    self.solver_options,
                )

            (J, aux), dJ = jax.value_and_grad(J, has_aux=True)(x_flex)
            sol, _diag = aux
            self.sol_guess = [sol]
            self.solver_options["initial_guess"] = self.sol_guess
            self._output_vtk(x_flex, sol, output_dir)
            self.iteration_counter += 1
            self._advance_beta()
            beta = float(self.problem.topology_filter.beta)
            print(f"[mma] iter {it}: J={float(J):.6e} beta={beta:.3f}", flush=True)
            self._save_state(x_flex, output_dir)
            return J, dJ

        return objective_handle

    def _create_constraint_handle(self, output_dir):
        def constraint_handle(x_flex, epoch):
            def g(x):
                _, rho_vol = fields_from_x(self.problem, x)
                rho_flex = rho_vol[np.asarray(self.fe.flex_inds), 0]
                return np.array([np.mean(rho_flex) / self.volfrac - 1.0])

            vc, dvc = g(x_flex), jax.jacrev(g)(x_flex)
            vf = float((vc[0] + 1.0) * self.volfrac)
            print(f"[mma] vf={vf:.4f}", flush=True)
            return vc, dvc

        return constraint_handle

    def optimize(
        self,
        x_ini,
        *,
        max_iters=500,
        move_limit=0.1,
        output_dir="output_TO",
        resume_flag=False,
    ):
        os.makedirs(output_dir, exist_ok=True)
        x_start = x_ini
        if resume_flag:
            x_loaded = self._load_state(output_dir)
            if x_loaded is not None:
                x_start = x_loaded

        n_done = self.iteration_counter
        n_left = max(0, int(max_iters) - n_done)
        if n_left == 0:
            print(f"[mma] already completed {n_done}/{max_iters} steps, nothing to run.", flush=True)
            return x_start

        print(
            f"[mma] max_iters={max_iters} done={n_done} remaining={n_left}",
            flush=True,
        )
        return mma_optimize(
            self.fe,
            x_start,
            {"maxIters": n_left, "movelimit": move_limit},
            self._create_objective_handle(output_dir),
            self._create_constraint_handle(output_dir),
            numConstraints=1,
        )