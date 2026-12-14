# Import some useful modules.
import jax
import jax.numpy as np
import os
import time
import numpy as onp
import basix

# Import JAX-FEM specific modules.
from src.jax_fem.generate_mesh import box_mesh, Mesh, get_meshio_cell_type
from src.cmsl.tmc.solver import ad_wrapper
from src.jax_fem.basis import get_elements
from src.jax_fem.problem import Problem
from src.jax_fem.utils import save_sol

os.environ["CUDA_VISIBLE_DEVICES"] = "2"

crt_file_path = os.path.dirname(__file__)
input_dir = os.path.join(crt_file_path, 'input')
output_dir = os.path.join(crt_file_path, 'output_muti_rotation_tension')
vtk_dir = os.path.join(output_dir, 'vtk')
os.makedirs(vtk_dir, exist_ok=True)
length = 2.0   
thick = 0.1    
pillar_w = 2 * thick  
height = width = 7 * thick  
I3 = np.eye(3)
X_C = height / 2
Z_C = width / 2
# Unit system: [N], [m]


def in_pillar_axis(coord):
    t = thick
    return ((coord >= t) & (coord < 3 * t)) | ((coord >= 4 * t) & (coord < 6 * t))


def in_pillar_xz(x, z):
    return in_pillar_axis(x) & in_pillar_axis(z)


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
    physical_coos = np.take(points, fe.cells, axis=0)  # (num_cells, num_nodes, dim)
    jacobian_dx_deta = np.sum(
        physical_coos[:, :, :, None] * shape_grads_ref_xi0[None, :, None, :],
        axis=1, keepdims=True)  # (num_cells, 1, dim, dim)
    jacobian_deta_dx = np.linalg.inv(jacobian_dx_deta)
    shape_grads = (
        shape_grads_ref_xi0[None, :, None, :] @ jacobian_deta_dx
    )[:, :, 0, :]  # (num_cells, num_nodes, dim)
    return shape_grads


def rotation_b_matrix(dN, vec):
    n_nodes = dN.shape[-2]
    ndof = n_nodes * vec
    nx, ny, nz = dN[..., :, 0], dN[..., :, 1], dN[..., :, 2]
    prefix = dN.shape[:-2]
    b = onp.zeros(prefix + (3, ndof))
    for a in range(n_nodes):
        i0 = a * vec
        b[..., 0, i0 + 1] = -0.5 * nz[..., a]
        b[..., 0, i0 + 2] = 0.5 * ny[..., a]
        b[..., 1, i0 + 0] = 0.5 * nz[..., a]
        b[..., 1, i0 + 2] = -0.5 * nx[..., a]
        b[..., 2, i0 + 0] = -0.5 * ny[..., a]
        b[..., 2, i0 + 1] = 0.5 * nx[..., a]
    return b


def precompute_incremental_rotation_stiffness(fe, shape_grads_xi0, thetas, kappa_R):
    """K_e^R = kappa_R sum_g w_g A_g^T A_g, A = B_g - B_bar; third-medium cells only."""
    vec = fe.vec
    shape_grads, _ = fe.get_shape_grads()
    sg = onp.asarray(shape_grads)
    sg0 = onp.asarray(shape_grads_xi0)
    jxw = onp.asarray(fe.JxW)
    is_third = onp.mean(onp.asarray(thetas), axis=-1) <= 0.5

    b_g = rotation_b_matrix(sg, vec)
    b_bar = rotation_b_matrix(sg0, vec)
    a = b_g - b_bar[:, None, :, :]
    k = kappa_R * onp.einsum("cq,cqid,cqie->cde", jxw, a, a)
    k *= is_third[:, None, None]
    return np.asarray(k)


class Contact(Problem):
    def custom_init(self):
        self.fe = self.fes[0]
        self.shape_grads_xi0 = get_shape_grads_at_xi0(self.fe)
        self.K_R_cells = None

        self.K = 40
        self.G = 20
        self.gamma_c = 1e-5
        self.gamma_e = 1e-4
        self.kappa_R = 100.0
        self.kappa_V_third = self.gamma_c * self.K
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
        F = u_grad + I3[None, None, :, :]
        J = onp.asarray(np.linalg.det(F))

        third = thetas <= 0.5
        J_th = J[third]
        n_bad = int((J_th <= 0).sum())
        tag_s = f" ({tag})" if tag else ""
        print(f"[J]{tag_s} third: min={J_th.min():.3e}, n_J<=0={n_bad}", flush=True)

        if n_bad > 0:
            bad = onp.argwhere((J <= 0) & third)[:5]
            for ci, qi in bad:
                print(f"  bad cell={ci}, quad={qi}, J={J[ci, qi]:.3e}", flush=True)



    def get_tensor_map(self):
        stress_return_map, _, _ = self.get_maps()
        return stress_return_map

    def get_maps(self):
        key = jax.random.PRNGKey(0)
        noise = jax.random.uniform(
            key, shape=(self.dim, self.dim), minval=-1e-6, maxval=1e-6
        )
        noise = np.diag(np.diag(noise))

        K_bulk = self.K
        G_solid = self.G
        kappa_V_third = self.kappa_V_third
        gamma_e = self.gamma_e
        E_char = self.E_char

        def polar_rotation(F):
            c = F.T @ F
            eigvals, eigvecs = np.linalg.eigh(c)
            u = eigvecs @ np.diag(np.sqrt(eigvals)) @ eigvecs.T
            return F @ np.linalg.inv(u)

        def psi(F, theta):
            eye = np.eye(F.shape[0])
            j = np.linalg.det(F)
            i1_bar = (j ** (-2.0 / 3.0)) * np.trace(F.T @ F)
            psi_neo = 0.5 * K_bulk * (np.log(j) ** 2) + 0.5 * G_solid * (i1_bar - 3.0)

            psi_vol = 0.5 * kappa_V_third * (j + 1.0 / j - 2.0)
            r = polar_rotation(F)
            u = r.T @ F
            psi_biot = 0.5 * (gamma_e * E_char) * np.sum((u - eye) ** 2)
            return np.where(theta > 0.5, psi_neo, psi_vol + psi_biot)

        p_fn = jax.grad(psi, argnums=0)

        def stresses(u_grad, theta):
            f = u_grad + noise + np.eye(self.fes[0].vec)
            return p_fn(f, theta)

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
        scale1, scale2, thetas, u_old = params
        u_old_cells = u_old[self.fe.cells]
        self.internal_vars = [thetas, u_old_cells, self.K_R_cells]
        bc_vals = self.fe.dirichlet_bc_info[2]
        bc_vals[3] = get_dirichlet_twist_x(scale1)
        bc_vals[4] = get_dirichlet_top_y(scale2)
        bc_vals[5] = get_dirichlet_twist_z(scale1)
        self.fe.update_Dirichlet_boundary_conditions(self.fe.dirichlet_bc_info)


def dirichlet_val_zero(point):
    return 0.


def get_dirichlet_twist_x(scale1):
    c, s = np.cos(scale1), np.sin(scale1)

    def dirichlet_val_twist_x(point):
        dx, dz = point[0] - X_C, point[2] - Z_C
        return dx * (c - 1) - dz * s

    return dirichlet_val_twist_x


def get_dirichlet_twist_z(scale1):
    c, s = np.cos(scale1), np.sin(scale1)

    def dirichlet_val_twist_z(point):
        dx, dz = point[0] - X_C, point[2] - Z_C
        return dx * s + dz * (c - 1)

    return dirichlet_val_twist_z


def get_dirichlet_top_y(scale2):
    def fn(point):
        return scale2
    return fn


def pillar_theta_field(centroids):
    x, z = centroids[..., 0], centroids[..., 2]
    return np.where(in_pillar_xz(x, z), 1.0, 0.0)


def problem():
    start_time = time.time()
    ele_type = 'HEX8'
    cell_type = get_meshio_cell_type(ele_type)
    h = 0.05
    Nx = max(1, int(round(height / h)))
    Ny = max(1, int(round(length / h)))
    Nz = max(1, int(round(width / h)))
    hx, hy, hz = height / Nx, length / Ny, width / Nz
    meshio_mesh = box_mesh(Nx, Ny, Nz, height, length, width)
    mesh = Mesh(meshio_mesh.points, meshio_mesh.cells_dict[cell_type])
    print(
        f"Mesh: {Nx}x{Ny}x{Nz} HEX8, domain=({height}, {length}, {width}) xyz, "
        f"h=({hx:.4f}, {hy:.4f}, {hz:.4f})",
        flush=True,
    )

    def on_pillar(point):
        return in_pillar_xz(point[0], point[2])

    def on_bottom(point):
        return np.isclose(point[1], 0., atol=1e-5)

    def on_top(point):
        return np.isclose(point[1], length, atol=1e-5) & on_pillar(point)

    location_fns = [
        on_bottom, on_bottom, on_bottom,
        on_top, on_top, on_top,
    ]
    vecs = [0, 1, 2, 0, 1, 2]
    value_fns = [
        dirichlet_val_zero, dirichlet_val_zero, dirichlet_val_zero,
        get_dirichlet_twist_x(0.), get_dirichlet_top_y(0.), get_dirichlet_twist_z(0.),
    ]
    dirichlet_bc_info = [location_fns, vecs, value_fns]

    problem = Contact(
        mesh, vec=3, dim=3, ele_type=ele_type,
        quadrature_rule='Gauss-Lobatto-Legendre', quadrature_order=1,
        dirichlet_bc_info=dirichlet_bc_info,
    )

    physical_quad_points = problem.fe.get_physical_quad_points()
    cell_centroids = np.mean(physical_quad_points, axis=1, keepdims=True)
    cell_centroids_repeated = np.repeat(
        cell_centroids, repeats=physical_quad_points.shape[1], axis=1,
    )
    thetas = pillar_theta_field(cell_centroids_repeated)
    problem.setup_material_field(thetas)

    solver_options = {
        'petsc_solver': {'ksp_type': 'tfqmr', 'pc_type': 'lu'},
        'line_search_flag': True,
        'max_iter': 200,
    }
    fwd_pred = ad_wrapper(problem, solver_options=solver_options, adjoint_solver_options=solver_options)

    def fwd_pred_seq():
        scale1_target = 5.5
        scale2_target = 1
        scale1, scale2 = 0.0, 0.0
        sol_list = [np.zeros((problem.fe.num_total_nodes, problem.fe.vec))]
        step_count = 0
        delta_min = 1e-5

        def load_step(scale1_try, scale2_try, delta, delta_max):
            nonlocal step_count, sol_list
            u_old = sol_list[0]
            solver_options['initial_guess'] = sol_list
            sol_trial = fwd_pred([scale1_try, scale2_try, thetas, u_old])
            success = getattr(problem, 'last_solve_success', True)
            if success:
                sol_list = sol_trial
                step_count += 1
                delta = min(delta * 1.1, delta_max)
                print(
                    f"Step {step_count}: scale1={scale1_try:.4f}, scale2={scale2_try:.5f}",
                    flush=True,
                )
                save_sol(
                    problem.fes[0],
                    sol_list[0],
                    os.path.join(vtk_dir, f'u_step_{step_count:04d}.vtu'),
                    cell_infos=[("theta", onp.mean(onp.asarray(thetas), axis=-1))],
                )
            else:
                delta *= 0.75
                print(
                    f"Failed: scale1={scale1_try:.4f}, scale2={scale2_try:.5f}, "
                    f"delta={delta:.2e}",
                    flush=True,
                )
            return success, sol_list, delta

        delta = 0.04
        while scale1 < scale1_target - 1e-14:
            scale1_try = min(scale1 + delta, scale1_target)
            solver_options['line_search_flag'] = scale1_try >= 0.25 * scale1_target
            success, sol_list, delta = load_step(scale1_try, scale2, delta, 0.08)
            if success:
                scale1 = scale1_try
            elif delta < delta_min:
                break

        delta = 0.05
        while abs(scale2) < abs(scale2_target) - 1e-14:
            scale2_try = min(scale2 + delta, scale2_target)
            #scale2_try = max(scale2 - delta, scale2_target)
            solver_options['line_search_flag'] = True
            success, sol_list, delta = load_step(scale1, scale2_try, delta, 0.005)
            if success:
                scale2 = scale2_try
            elif delta < delta_min:
                break

        return sol_list


    try:
        sol_list = fwd_pred_seq()
        save_sol(
            problem.fes[0],
            sol_list[0],
            os.path.join(vtk_dir, 'u_final.vtu'),
            cell_infos=[("theta", onp.mean(onp.asarray(thetas), axis=-1))],
        )
    finally:
        print("\n" + "=" * 50)
        print(f"Time taken: {time.time() - start_time:.1f} s")
        print(f"VTU files saved in: {vtk_dir}")
        print("=" * 50 + "\n")


if __name__ == "__main__":
    problem()