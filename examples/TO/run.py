import os
import time
import numpy as onp
import jax.numpy as np

from src.jax_fem.utils import save_sol
from src.cmsl.tmc.solver import ad_wrapper
from src.cmsl.tmc.fwd import (
    density_fields_from_x, ramp_load,
    region_id_field, set_contact_problem, x_ini_from_rho,
)
from src.cmsl.tmc.optimization import ContactTopologyOptimizer


def export_geom_vtk(problem, output_dir, *, rho_act_init=0.7, filename="check_geom.vtu"):
    """Mesh + rho_hat / region only (no solve) for Paraview."""
    os.makedirs(output_dir, exist_ok=True)
    fe = problem.fe
    x_ini = x_ini_from_rho(problem, rho_act_init)
    rho_phys, _, _ = density_fields_from_x(problem, x_ini)
    rho_cell = onp.asarray(rho_phys[:, 0], dtype=onp.float32)
    region = onp.asarray(region_id_field(problem), dtype=onp.float32)
    sol_3d = onp.hstack((
        onp.zeros((fe.num_total_nodes, fe.vec)),
        onp.zeros((fe.num_total_nodes, 1)),
    ))
    path = os.path.join(output_dir, filename)
    save_sol(fe, sol_3d, path, cell_infos=[('rho_hat', rho_cell), ('region', region)])
    n_flex = len(fe.flex_inds)
    n_void = int(onp.sum(problem.pas_void))
    print(
        f"[geom] cells={fe.num_cells} flex={n_flex} void={n_void} "
        f"rho_init={rho_act_init} -> {path}",
        flush=True,
    )
    return path


def run_forward(problem, output_dir="output_forward", n_load_steps=50, rho_act_init=0.35):
    vtk_dir = os.path.join(output_dir, "vtk_fwd")
    os.makedirs(vtk_dir, exist_ok=True)

    fe = problem.fe
    x_ini = x_ini_from_rho(problem, rho_act_init)
    rho_phys, _, rho_quad = density_fields_from_x(problem, x_ini)
    rho_cell = onp.asarray(rho_phys[:, 0], dtype=onp.float32)
    region = onp.asarray(region_id_field(problem), dtype=onp.float32)

    solver_options = {'spsolve_solver': {}, 'line_search_max_backtrack': 3, 'max_iter': 80}
    fwd_pred = ad_wrapper(
        problem, solver_options=solver_options, adjoint_solver_options=solver_options,
    )

    sol = [np.zeros((fe.num_total_nodes, fe.vec))]
    for i, lam in enumerate(onp.linspace(0.0, 1.0, n_load_steps)):
        sol = ramp_load(problem, fwd_pred, rho_quad, sol, solver_options, [lam])
        save_sol(
            fe,
            np.hstack((sol[0], np.zeros((len(sol[0]), 1)))),
            os.path.join(vtk_dir, f"fwd_{i:03d}.vtu"),
            cell_infos=[('rho_hat', rho_cell), ('region', region)],
        )
        print(f"[fwd] step {i:03d} lam={lam:.4f}", flush=True)

    print(f"VTU saved in: {vtk_dir}")


def run_optimize(problem, output_dir="output_TO_0.7", *, max_iters=400, resume_flag=True):
    solver_options = {
        'spsolve_solver': {},
        'line_search_max_backtrack': 3,
        'max_iter': 50,
    }
    optimizer = ContactTopologyOptimizer(
        problem,
        volfrac=0.7,
        n_adaptive=200,
        ramp_sparse_period=1,
        full_load_only_start=400,
        solver_options=solver_options,
        adjoint_solver_options=solver_options,
    )
    x_ini = x_ini_from_rho(problem, 0.7)
    optimizer.optimize(
        x_ini,
        max_iters=max_iters,
        output_dir=output_dir,
        resume_flag=resume_flag,
    )


def main():
    crt_file_path = os.path.dirname(os.path.abspath(__file__))
    output_dir = os.path.join(crt_file_path, 'output_TO')
    vtk_dir = os.path.join(output_dir, 'vtk')

    t0 = time.time()
    problem = set_contact_problem()
    #export_geom_vtk(problem, vtk_dir, rho_act_init=0.5)
    #run_forward(problem, output_dir)
    run_optimize(problem, output_dir)
    print(f"Time: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
