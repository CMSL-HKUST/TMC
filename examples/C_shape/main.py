import jax
import jax.numpy as np
import os
import time
import numpy as onp
import basix

from src.jax_fem.generate_mesh import rectangle_mesh, Mesh, get_meshio_cell_type
from src.cmsl.tmc.solver import ad_wrapper
from src.jax_fem.basis import get_elements
from src.jax_fem.problem import Problem
from src.jax_fem.utils import save_sol

os.environ["CUDA_VISIBLE_DEVICES"] = "2"

crt_file_path = os.path.dirname(__file__)
output_dir = os.path.join(crt_file_path, "output_c_shape_0.0125")
vtk_dir = os.path.join(output_dir, "vtk")
os.makedirs(vtk_dir, exist_ok=True)
length = 1.0
height = 0.5
arm = 0.1

# Unit system: [N], [m]


def reference_cell_center(ele_type):
    _, basix_ele, _, _, _, _ = get_elements(ele_type)
    return onp.mean(basix.geometry(basix_ele), axis=0)


def get_shape_grads_at_xi0(fe, xi0=None, points=None):
    points = fe.points if points is None else points
    if xi0 is None:
        xi0 = reference_cell_center(fe.ele_type).reshape(1, fe.dim)
    element_family, basix_ele, _, _, degree, re_order = get_elements(fe.ele_type)
    element = basix.create_element(element_family, basix_ele, degree)
    vals_and_grads = element.tabulate(1, xi0)[:, :, re_order, :]
    shape_grads_ref_xi0 = onp.transpose(vals_and_grads[1:, :, :, 0], axes=(1, 2, 0))[0]
    physical_coos = np.take(points, fe.cells, axis=0)
    jacobian_dx_deta = np.sum(
        physical_coos[:, :, :, None] * shape_grads_ref_xi0[None, :, None, :],
        axis=1,
        keepdims=True,
    )
    jacobian_deta_dx = np.linalg.inv(jacobian_dx_deta)
    shape_grads = shape_grads_ref_xi0[None, :, None, :] @ jacobian_deta_dx
    return shape_grads[:, :, 0, :]


def rotation_b_rows(dN, vec):
    ndof = dN.shape[-2] * vec
    rows = onp.zeros(dN.shape[:-2] + (ndof,))
    rows[..., 0::vec] = -0.5 * dN[..., :, 1]
    rows[..., 1::vec] = 0.5 * dN[..., :, 0]
    return rows


def precompute_incremental_rotation_stiffness(fe, shape_grads_xi0, thetas, kappa_R):
    shape_grads, _ = fe.get_shape_grads()
    sg = onp.asarray(shape_grads)
    sg0 = onp.asarray(shape_grads_xi0)
    jxw = onp.asarray(fe.JxW)
    vec = fe.vec
    is_third = onp.mean(onp.asarray(thetas), axis=-1) <= 0.5

    B_g = rotation_b_rows(sg, vec)
    B_bar = rotation_b_rows(sg0, vec)
    A = B_g - B_bar[:, None, :]
    K = kappa_R * onp.einsum("cq,cqd,cqe->cde", jxw, A, A)
    K *= is_third[:, None, None]
    return np.asarray(K)


class Contact(Problem):
    def custom_init(self):
        self.fe = self.fes[0]
        self.shape_grads_xi0 = get_shape_grads_at_xi0(self.fe)
        self.K_R_cells = None
        self.K = 40.0
        self.G = 20.0
        self.gamma_c = 1e-5
        self.gamma_e = 1e-5 
        self.kappa_R = 100.0 #200.0
        self.kappa_V_third = self.gamma_c* self.K
        self.E_char = 9.0 * self.K * self.G / (3.0 * self.K + self.G)

    def setup_material_field(self, thetas):
        self.K_R_cells = precompute_incremental_rotation_stiffness(
            self.fe, self.shape_grads_xi0, thetas, self.kappa_R
        )

    def debug_min_j(self, sol_list, tag=None):
        fe = self.fe
        thetas = onp.asarray(self.internal_vars[0])
        sg, _ = fe.get_shape_grads()
        cs = sol_list[0][fe.cells]
        u_grad = np.sum(cs[:, None, :, :, None] * sg[:, :, :, None, :], axis=2)
        f_2d = u_grad + np.eye(fe.vec)[None, None, :, :]
        j_det = onp.asarray(np.linalg.det(f_2d))
        third = thetas <= 0.5
        j_th = j_det[third]
        tag_s = f" ({tag})" if tag else ""
        print(
            f"[J]{tag_s} third: min={j_th.min():.3e}, n_J<=0={int((j_th <= 0).sum())}",
            flush=True,
        )

    def get_tensor_map(self):
        stress_return_map, _, _ = self.get_maps()
        return stress_return_map

    def get_maps(self):
        key = jax.random.PRNGKey(0)
        noise = jax.random.uniform(key, shape=(self.dim, self.dim), minval=-1e-6, maxval=1e-6)
        noise = np.diag(np.diag(noise))

        K_bulk = self.K
        G_solid = self.G
        kappa_V_third = self.kappa_V_third
        gamma_e = self.gamma_e
        E_char = self.E_char

        def rotation(F_3d):
            C = F_3d.T @ F_3d
            eigvals, eigvecs = np.linalg.eigh(C)
            U = eigvecs @ np.diag(np.sqrt(eigvals)) @ eigvecs.T
            return F_3d @ np.linalg.inv(U)

        def psi(F_2d, theta):
            I3 = np.eye(3)
            F_3d = I3.at[:2, :2].set(F_2d)
            J = np.linalg.det(F_3d)
            I1_bar = (J ** (-2.0 / 3.0)) * np.trace(F_3d.T @ F_3d)
            psi_neo = 0.5 * K_bulk * (np.log(J) ** 2) + 0.5 * G_solid * (I1_bar - 3.0)

            psi_vol = 0.5 * kappa_V_third * (J + 1.0 / J - 2.0)
            R = rotation(F_3d)
            U = R.T @ F_3d
            psi_biot = 0.5 * (gamma_e * E_char) * np.sum((U - I3) ** 2)
            return np.where(theta > 0.5, psi_neo, psi_vol + psi_biot)

        P_fn = jax.grad(psi, argnums=0)

        def stresses(u_grad, theta):
            F_2d = u_grad + noise + np.eye(self.fes[0].vec)
            return P_fn(F_2d, theta)

        return stresses, None, None

    def get_laplace_kernel(self, tensor_map):
        num_nodes = self.fes[0].num_nodes
        vec = self.fes[0].vec

        def laplace_kernel(
            cell_sol_flat,
            cell_shape_grads,
            cell_v_grads_JxW,
            thetas_cell,
            u_old_cell,
            k_r_cell,
        ):
            cell_sol = self.unflatten_fn_dof(cell_sol_flat)[0]
            cell_shape_grads = cell_shape_grads[:, :num_nodes, :]
            cell_v_grads_jxw = cell_v_grads_JxW[:, :num_nodes, :, :]

            u_grads = np.sum(
                cell_sol[None, :, :, None] * cell_shape_grads[:, :, None, :],
                axis=1,
            )
            p_quads = jax.vmap(tensor_map)(u_grads, thetas_cell)
            val_hyp = np.sum(
                p_quads[:, None, :, :] * cell_v_grads_jxw, axis=(0, -1)
            )

            delta_d = jax.flatten_util.ravel_pytree(cell_sol - u_old_cell)[0]
            f_reg = k_r_cell @ delta_d
            val_reg = self.unflatten_fn_dof(f_reg)[0]

            return jax.flatten_util.ravel_pytree(val_hyp + val_reg)[0]

        return laplace_kernel

    def set_params(self, params):
        scale_d, thetas, u_old = params
        u_old_cells = u_old[self.fe.cells]
        self.internal_vars = [thetas, u_old_cells, self.K_R_cells]
        self.fe.dirichlet_bc_info[-1][-1] = get_dirichlet_topright(scale_d)
        self.fe.update_Dirichlet_boundary_conditions(self.fe.dirichlet_bc_info)


def get_dirichlet_topright(scale):
    def dirichlet_val_topright(point):
        return -scale * height

    return dirichlet_val_topright


def problem():
    start_time = time.time()
    ele_type = "QUAD4"
    cell_type = get_meshio_cell_type(ele_type)
    h = 0.025 #0.03125 #0.05
    meshio_mesh = rectangle_mesh(
        Nx=int(2.0 * round(length / h) + 2),
        Ny=int(2.0 * round(height / h)),
        domain_x=length + h / 2,
        domain_y=height,
    )
    mesh = Mesh(meshio_mesh.points, meshio_mesh.cells_dict[cell_type])

    def left(point):
        return np.isclose(point[0], 0.0, atol=1e-5)

    def rightmost_node(point):
        return np.isclose(point[0], 1, atol=1e-2) & np.isclose(point[1], height, atol=1e-5)

    dirichlet_bc_info = [
        [left, left, rightmost_node],
        [0, 1, 1],
        [lambda p: 0.0, lambda p: 0.0, get_dirichlet_topright(0)],
    ]

    contact = Contact(
        mesh,
        vec=2,
        dim=2,
        ele_type=ele_type,
        quadrature_rule="Gauss-Lobatto-Legendre",
        quadrature_order=2,
        dirichlet_bc_info=dirichlet_bc_info,
    )

    physical_quad_points = contact.fe.get_physical_quad_points()
    centroids = np.mean(physical_quad_points, axis=1, keepdims=True)
    centroids_q = np.repeat(centroids, repeats=physical_quad_points.shape[1], axis=1)

    thetas = np.ones(centroids_q.shape[:2])
    thetas = np.where(
        (centroids_q[:, :, 0] < length)
        & (
            (centroids_q[:, :, 0] < arm)
            | (centroids_q[:, :, 1] > height - arm)
            | (centroids_q[:, :, 1] < arm)
        ),
        thetas,
        0.0,
    )
    contact.setup_material_field(thetas)

    solver_options = {
        "petsc_solver": {"ksp_type": "tfqmr", "pc_type": "lu"},
        "line_search_flag": True,
        "max_iter": 50,
    }
    fwd_pred = ad_wrapper(
        contact,
        solver_options=solver_options,
        adjoint_solver_options=solver_options,
    )

    def fwd_pred_seq():
        scale_target = 2.0
        scale = 0.0
        sol_list = [np.zeros((contact.fe.num_total_nodes, contact.fe.vec))]
        delta_scale = 0.005
        delta_scale_min = 1e-5
        delta_scale_max = 0.01 #0.015
        step_count = 0
        attempt_count = 0

        while scale < scale_target - 1e-14:
            attempt_count += 1
            scale_try = min(scale + delta_scale, scale_target)
            u_old = sol_list[0]
            solver_options["line_search_flag"] = scale_try >= 3
            solver_options["initial_guess"] = sol_list
            sol_trial = fwd_pred([scale_try, thetas, u_old])
            if not contact.last_solve_success:
                delta_scale *= 0.75
                print(
                    f"Attempt {attempt_count}: scale={scale_try:.6f}, success=False, "
                    f"delta_scale={delta_scale:.2e}",
                    flush=True,
                )
                if delta_scale < delta_scale_min:
                    print("ERROR: step too small, stop.", flush=True)
                    break
                continue

            sol_list = sol_trial
            scale = scale_try
            step_count += 1
            delta_scale = min(delta_scale * 1.1, delta_scale_max)
            print(f"Step {step_count}: scale={scale:.6f}", flush=True)
            save_sol(
                contact.fes[0],
                np.hstack((sol_list[0], np.zeros((len(sol_list[0]), 1)))),
                os.path.join(vtk_dir, f"u_step_{step_count:04d}.vtu"),
                cell_infos=[("theta", onp.mean(onp.asarray(thetas), axis=-1))],
            )

        return sol_list

    sol_list = fwd_pred_seq()
    save_sol(
        contact.fes[0],
        np.hstack((sol_list[0], np.zeros((len(sol_list[0]), 1)))),
        os.path.join(vtk_dir, "u_final.vtu"),
        cell_infos=[("theta", np.mean(thetas, axis=-1))],
    )

    print("\n" + "=" * 50)
    print(f"Time taken: {time.time() - start_time:.1f} s")
    print(f"VTU files saved in: {vtk_dir}")
    print("=" * 50 + "\n")


if __name__ == "__main__":
    problem()
