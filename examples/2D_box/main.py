import os
import time

import basix
import jax
import jax.numpy as np
import numpy as onp

from src.jax_fem.generate_mesh import rectangle_mesh, Mesh, get_meshio_cell_type
from src.jax_fem.basis import get_elements
from src.jax_fem.problem import Problem
from src.jax_fem.utils import save_sol
from src.cmsl.tmc.solver import ad_wrapper

os.environ["CUDA_VISIBLE_DEVICES"] = "2"

crt_file_path = os.path.dirname(os.path.abspath(__file__))
output_dir = os.path.join(crt_file_path, "output2D_box")
vtk_dir = os.path.join(output_dir, "vtk")
os.makedirs(vtk_dir, exist_ok=True)

thick = 0.1
h_box = 5.0 * thick          
length = 20.0 * thick        
height = h_box               
h_cav = height - 2.0 * thick 
pad_x = h_box                  
pad_top = 3.0 * h_box         
pad_bot = 3.5 * h_box          
domain_x = length + 2.0 * pad_x
domain_y = pad_bot + height + pad_top
x0, y0 = pad_x, pad_bot
K_solid = 40.0
G_solid = 20.0
E_char = 9.0 * K_solid * G_solid / (3.0 * K_solid + G_solid)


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
    return (shape_grads_ref_xi0[None, :, None, :] @ jacobian_deta_dx)[:, :, 0, :]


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

        self.K = K_solid
        self.G = G_solid
        self.gamma_c = 1e-6
        self.gamma_e = 1e-6
        self.kappa_R = 10
        self.kappa_V_third = self.gamma_c * self.K
        self.E_char = E_char

    def setup_material_field(self, thetas):
        self.K_R_cells = precompute_incremental_rotation_stiffness(
            self.fe, self.shape_grads_xi0, thetas, self.kappa_R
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
        self.fe.dirichlet_bc_info[-1][-1] = get_dirichlet_load(scale_d)
        self.fe.update_Dirichlet_boundary_conditions(self.fe.dirichlet_bc_info)


def get_dirichlet_load(scale):
    def dirichlet_val_load(point):
        return -scale * thick

    return dirichlet_val_load


def box_theta_field(centroids):
    x, y = centroids[..., 0], centroids[..., 1]
    in_box = (
        (x >= x0)
        & (x <= x0 + length)
        & (y >= y0)
        & (y <= y0 + height)
    )
    in_cavity = (
        (x >= x0 + thick)
        & (x <= x0 + length - thick)
        & (y >= y0 + thick)
        & (y <= y0 + height - thick)
    )
    solid = in_box & ~in_cavity
    return np.where(solid, 1.0, np.where(in_box, 0.0, 2.0))


def problem():
    start_time = time.time()
    ele_type = "QUAD4"
    cell_type = get_meshio_cell_type(ele_type)
    n_wall = 2
    hx, hy = thick / n_wall, thick / n_wall
    Nx, Ny = int(round(domain_x / hx)), int(round(domain_y / hy))
    assert abs(Nx * hx - domain_x) < 1e-12 and abs(Ny * hy - domain_y) < 1e-12
    meshio_mesh = rectangle_mesh(Nx, Ny, domain_x, domain_y)
    mesh = Mesh(meshio_mesh.points, meshio_mesh.cells_dict[cell_type])

    x_mid = x0 + 0.5 * length

    def bottom_corners(point):
        on_bottom = np.isclose(point[1], y0, atol=1e-5)
        on_corner = np.isclose(point[0], x0, atol=1e-5) | np.isclose(
            point[0], x0 + length, atol=1e-5
        )
        return on_bottom & on_corner

    def bottom_mid(point):
        return np.isclose(point[0], x_mid, atol=1e-5) & np.isclose(
            point[1], y0, atol=1e-5
        )

    def outer_boundary(point):
        return (
            np.isclose(point[0], 0.0, atol=1e-5)
            | np.isclose(point[0], domain_x, atol=1e-5)
            | np.isclose(point[1], 0.0, atol=1e-5)
            | np.isclose(point[1], domain_y, atol=1e-5)
        )

    def dirichlet_zero(point):
        return 0.0

    def load(point):
        return np.isclose(point[0], x_mid, atol=1e-5) & np.isclose(
            point[1], y0 + height, atol=1e-5
        )

    dirichlet_bc_info = [
        [outer_boundary, outer_boundary, bottom_corners, bottom_mid, load],
        [0, 1, 1, 0, 1],
        [dirichlet_zero, dirichlet_zero, dirichlet_zero, dirichlet_zero, get_dirichlet_load(0)],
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
    cell_centroids = np.mean(physical_quad_points, axis=1, keepdims=True)
    cell_centroids_repeated = np.repeat(
        cell_centroids, repeats=physical_quad_points.shape[1], axis=1
    )
    theta_vis = box_theta_field(cell_centroids_repeated)
    thetas = np.where(theta_vis == 1.0, 1.0, 0.0)
    contact.setup_material_field(thetas)

    solver_options = {
        #"petsc_solver": {"ksp_type": "tfqmr", "pc_type": "lu"},
        'spsolve_solver': {},
        "line_search_max_backtrack": 3,
        "max_iter": 100,
    }
    fwd_pred = ad_wrapper(
        contact,
        solver_options=solver_options,
        adjoint_solver_options=solver_options,
    )

    def fwd_pred_seq():
        scale_target = 15.0
        scale = 0.0
        sol_list = [np.zeros((contact.fe.num_total_nodes, contact.fe.vec))]
        delta_scale = 0.05
        delta_scale_min = 1e-4
        delta_scale_max = 0.1
        step_count = 0
        attempt_count = 0

        while scale < scale_target - 1e-14:
            attempt_count += 1
            scale_try = min(scale + delta_scale, scale_target)
            u_old = sol_list[0]
            solver_options["line_search_flag"] = scale_try >= 10.0
            solver_options["initial_guess"] = sol_list
            sol_trial = fwd_pred([scale_try, thetas, u_old])
            if not contact.last_solve_success:
                delta_scale *= 0.75
                print(
                    f"Attempt {attempt_count}: scale={scale_try:.6f}, "
                    f"success=False, delta_scale={delta_scale:.2e}",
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
            print(f"Step {step_count}: uy/d={scale:.4f}", flush=True)
            save_sol(
                contact.fes[0],
                np.hstack((sol_list[0], np.zeros((len(sol_list[0]), 1)))),
                os.path.join(vtk_dir, f"u_step_{step_count:04d}.vtu"),
                cell_infos=[
                    ("theta", onp.mean(onp.asarray(thetas), axis=-1))
                ],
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
