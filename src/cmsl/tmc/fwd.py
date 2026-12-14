import os
import jax
import jax.numpy as np
import numpy as onp
import basix

from src.jax_fem.generate_mesh import rectangle_mesh, Mesh, get_meshio_cell_type
from src.jax_fem.basis import get_elements
from src.jax_fem.problem import Problem
from src.cmsl.tmc.topology_filter import TopologyFilter
from src.cmsl.tmc.solver import solver as tm_solver

os.environ["CUDA_VISIBLE_DEVICES"] = "2"

# Frederiksen et al. hook example (Table 3), units: mm, MPa (N/mm^2).
Lx, Ly = 56.0, 32.0
D = 0.7 * Lx
t = 0.45 * Ly
nelx, nely = 120, 60  # mesh size
hx, hy = Lx / nelx, Ly / nely
DU = 0.01 * t   # vertical perturbation Δu on Γ_D (Table 3)
DUP = DU        # horizontal perturbation Δu' (Table 3, same magnitude)
U0 = 3.0 * t
KQ = 1.0e2
KS = 1.0e2
J_SCALE = 0.01

# ---------------------------------------------------------------------------
RHO_MIN = 1e-6 
SIMP_P = 3.0            # m = rho_min + (1-rho_min)*s^p
GAMMA_C = 1e-5
GAMMA_E = 1e-4


def normalize_rho(rho, rho_min=RHO_MIN):
    rho_c = np.clip(rho, rho_min, 1.0)
    return (rho_c - rho_min) / (1.0 - rho_min)


def simp_mix(rho, rho_min=RHO_MIN, p=SIMP_P):
    s = normalize_rho(rho, rho_min)
    m = rho_min + (1.0 - rho_min) * s ** p
    return m, 1.0 - m


def region_id_field(problem):
    rid = onp.ones(problem.fe.num_cells, dtype=onp.float32)
    rid[onp.asarray(problem.pas_solid)] = 2.0
    rid[onp.asarray(problem.pas_void)] = 0.0
    return rid


def region_masks(fe):
    quad_pts = fe.get_physical_quad_points()
    nq = quad_pts.shape[1]
    x, y = onp.mean(quad_pts, axis=1).T
    atol = 0.5 * min(hx, hy)

    in_lower = (x <= D + atol) & (y <= t + atol)
    in_upper = (x >= Lx - D - atol) & (y >= Ly - t - atol)
    act_cell = in_upper | in_lower
    pas_solid = onp.zeros(fe.num_cells, dtype=bool)
    pas_void = ~act_cell
    pas_vr = onp.zeros(fe.num_cells, dtype=bool)
    flex_inds = onp.where(act_cell)[0]

    def to_quad(mask):
        return onp.repeat(mask[:, None], nq, axis=1)
    return (
        flex_inds, pas_void, pas_solid, pas_vr,
        to_quad(act_cell), to_quad(pas_void), to_quad(pas_solid),
    )


def gamma_d_dirichlet_fns(ux_d, uy_d):
    def gamma_d_ux(_point):
        return ux_d
    def gamma_d_uy(_point):
        return uy_d
    return gamma_d_ux, gamma_d_uy


def fields_from_x(problem, x_flex):
    fe = problem.fe
    tf = problem.topology_filter
    x_full = np.zeros((fe.num_cells, 1))
    x_full = x_full.at[problem.pas_solid].set(1.0)
    x_full = x_full.at[fe.flex_inds].set(np.reshape(x_flex, (-1, 1)))
    rho_tilde = tf.apply_filter(x_full)
    rho_tilde = rho_tilde.at[problem.pas_void].set(0.0)
    rho_phys = tf.heaviside_projection(rho_tilde, tf.eta_B)
    rho_phys = rho_phys.at[problem.pas_solid].set(1.0).at[problem.pas_void].set(0.0)
    rho_vol = tf.heaviside_projection(rho_tilde, tf.eta_D)
    rho_vol = rho_vol.at[problem.pas_solid].set(1.0).at[problem.pas_void].set(0.0)
    return rho_phys, rho_vol


def density_fields_from_x(problem, x_flex):
    rho_phys, rho_vol = fields_from_x(problem, x_flex)
    rho_quad = problem.topology_filter.cell_to_quad(rho_phys)
    return rho_phys, rho_vol, rho_quad


def rho_quad_from_x(problem, x_flex):
    return density_fields_from_x(problem, x_flex)[2]


def params_from_rho_quad(problem, rho_quad, ux_d=0.0, uy_d=-U0, u_old=None):
    fe = problem.fe
    if u_old is None:
        u_old = np.zeros((fe.num_total_nodes, fe.vec))
    dtype = rho_quad.dtype
    return [
        rho_quad,
        np.asarray(ux_d, dtype=dtype),
        np.asarray(uy_d, dtype=dtype),
        u_old,
    ]


def params_from_x(problem, x_flex, ux_d=0.0, uy_d=-U0, u_old=None):
    _, _, rho_quad = density_fields_from_x(problem, x_flex)
    return params_from_rho_quad(problem, rho_quad, ux_d, uy_d, u_old)


def x_ini_from_rho(problem, rho_act_init):
    return rho_act_init * np.ones((len(problem.fe.flex_inds), 1))


def solve_hook_load(
    problem, fwd_pred, rho_quad, ux_d, uy_d, u_old,
    solver_options, *, newton_guess,
):
    solver_options["initial_guess"] = [jax.lax.stop_gradient(newton_guess)]
    params = params_from_rho_quad(problem, rho_quad, ux_d, uy_d, u_old)
    return fwd_pred(params)[0]


def dirichlet_reaction_uy(problem, rho_quad, sol, ux_d, uy_d, u_old):
    problem.set_params(params_from_rho_quad(problem, rho_quad, ux_d, uy_d, u_old))
    return problem.reaction_dirichlet_uy(sol)


def dirichlet_reaction_ux(problem, rho_quad, sol, ux_d, uy_d, u_old):
    problem.set_params(params_from_rho_quad(problem, rho_quad, ux_d, uy_d, u_old))
    return problem.reaction_dirichlet_ux(sol)


def ramp_load(problem, fwd_pred, rho_quad, sol_guess, solver_options, lambdas):
    sol = sol_guess
    for lam in lambdas:
        solver_options['line_search_flag'] = (lam >= 0.7)
        solver_options['initial_guess'] = sol
        u_old = sol[0]
        sol_trial = fwd_pred([
            rho_quad, np.asarray(0.0), np.asarray(lam * (-U0)), u_old,
        ])
        if not problem.last_solve_success:
            continue
        sol = sol_trial
    return sol


def _adaptive_ramp_loop(problem, rho_quad, solver_options, run_step, *,
                        uy_target=-U0, lam_target=0.99, delta_lam=0.02,
                        delta_lam_min=1e-5, delta_lam_max=0.1,
                        initial_sol=None, on_accepted=None):
    fe = problem.fe
    u0 = (
        np.zeros((fe.num_total_nodes, fe.vec))
        if initial_sol is None
        else initial_sol
    )
    sol = [u0]
    u_P = sol[0]
    lam = 0.0
    step_count = 0
    while lam < lam_target - 1e-14:
        step_count += 1
        lam_try = min(lam + delta_lam, lam_target)
        solver_options['line_search_flag'] = (lam_try >= 0.7)
        solver_options['initial_guess'] = sol
        u_old = sol[0]
        params = [
            rho_quad, np.asarray(0.0), np.asarray(lam_try * uy_target), u_old,
        ]
        sol_trial = run_step(params)
        if not problem.last_solve_success:
            delta_lam *= 0.75
            print(
                f"Step {step_count}: lam={lam_try:.6f}, success=False, "
                f"delta_lam={delta_lam:.2e}",
                flush=True,
            )
            if delta_lam < delta_lam_min:
                print("ERROR: step too small, stop.", flush=True)
                raise RuntimeError(
                    f"adaptive ramp: step too small at lam={lam:.4f}"
                )
            continue

        u_P = u_old
        sol = sol_trial
        lam = lam_try
        delta_lam = min(delta_lam * 1.05, delta_lam_max)
        print(f"Step {step_count}: lam={lam_try:.6f}", flush=True)
        if on_accepted is not None:
            on_accepted(lam, sol[0], u_old)
    return sol, u_P


def adaptive_ramp_load(problem, fwd_pred, rho_quad, solver_options, **kwargs):

    def run_step(params):
        return fwd_pred(params)

    return _adaptive_ramp_loop(
        problem, rho_quad, solver_options, run_step, **kwargs
    )


def solve_u_ini(
    problem, fwd_pred, rho_quad, solver_options, *, use_ramp, sol_guess,
):
    """Return (u_A at -U0, u_P) shared K_R reference for A/B/C branches."""
    if use_ramp:
        sol, u_P = adaptive_ramp_load(
            problem, fwd_pred, rho_quad, solver_options, uy_target=-U0,
        )
        return sol[0], u_P

    solver_options["line_search_flag"] = True
    solver_options["initial_guess"] = [sol_guess]
    u_P = jax.lax.stop_gradient(sol_guess)
    params = params_from_rho_quad(problem, rho_quad, 0.0, -U0, u_P)
    u_a = fwd_pred(params)[0]
    if not getattr(problem, "last_solve_success", True):
        raise RuntimeError("full load solve failed")
    return u_a, u_P


def adaptive_ramp_forward(problem, rho_quad, solver_options, **kwargs):
    def run_step(params):
        problem.set_params(params)
        return tm_solver(problem, solver_options)

    return _adaptive_ramp_loop(problem, rho_quad, solver_options, run_step, **kwargs)

def get_shape_grads_at_xi0(fe, xi0=None, points=None):
    points = fe.points if points is None else points
    if xi0 is None:
        xi0 = onp.zeros((1, fe.dim))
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


def rotation_b_rows(dN, vec):
    ndof = dN.shape[-2] * vec
    rows = onp.zeros(dN.shape[:-2] + (ndof,))
    rows[..., 0::vec] = -0.5 * dN[..., :, 1]
    rows[..., 1::vec] = 0.5 * dN[..., :, 0]
    return rows


def build_kr_geometry(fe, shape_grads_xi0):
    shape_grads, _ = fe.get_shape_grads()
    sg = onp.asarray(shape_grads)
    sg0 = onp.asarray(shape_grads_xi0)
    jxw = onp.asarray(fe.JxW)
    b_g = rotation_b_rows(sg, fe.vec)
    b_bar = rotation_b_rows(sg0, fe.vec)
    a = b_g - b_bar[:, None, :]
    return np.asarray(jxw), np.asarray(a)


def k_R_from_rho(rho_hat, jxw, a, kappa_R):
    _, m_tm = simp_mix(rho_hat)
    wq = jxw * m_tm
    return kappa_R * np.einsum("cq,cqd,cqe->cde", wq, a, a)


class Contact(Problem):

    def custom_init(self):
        self.fe = self.fes[0]
        self.shape_grads_xi0 = get_shape_grads_at_xi0(self.fe)
        self._kr_jxw, self._kr_a = build_kr_geometry(self.fe, self.shape_grads_xi0)
        self.K = 40.0
        self.G = 20.0
        self.kappa_R = 100.0
        self.E_char = 9.0 * self.K * self.G / (3.0 * self.K + self.G)
        self.topology_filter = TopologyFilter(
            self.fe, filter_radius=None, beta=1.0, eta_B=0.5, eta_D=0.5
        )
        flex_inds, pas_void, pas_solid, pas_vr, _, _, _ = region_masks(self.fe)
        self.fe.flex_inds = flex_inds
        self.pas_void = pas_void
        self.pas_vr = pas_vr
        self.pas_solid = pas_solid
        # dirichlet_bc_info groups: left ux, left uy, Gamma_D ux, Gamma_D uy
        self.bc_gamma_d_ux = 2
        self.bc_gamma_d_uy = 3

    def get_tensor_map(self):
        stress_return_map, _, _ = self.get_maps()
        return stress_return_map


    def reaction_bc(self, sol, bc_index):
        r = self.compute_residual([sol])[0]
        nodes = self.fe.node_inds_list[bc_index]
        vec = int(onp.asarray(self.fe.vec_inds_list[bc_index])[0])
        return np.sum(r[nodes, vec])

    def reaction_dirichlet_uy(self, sol):
        return self.reaction_bc(sol, self.bc_gamma_d_uy)

    def reaction_dirichlet_ux(self, sol):
        return self.reaction_bc(sol, self.bc_gamma_d_ux)

    def get_maps(self):
        key = jax.random.PRNGKey(0)
        noise = jax.random.uniform(
            key, shape=(self.dim, self.dim), minval=-1e-6, maxval=1e-6
        )
        noise = np.diag(np.diag(noise))
        k_bulk = self.K
        g_solid = self.G
        e_char = self.E_char

        def polar_rotation(F_3d):
            c = F_3d.T @ F_3d
            eigvals, eigvecs = np.linalg.eigh(c)
            u = eigvecs @ np.diag(np.sqrt(eigvals)) @ eigvecs.T
            return F_3d @ np.linalg.inv(u)

        def psi(F_2d, rho_hat):
            i3 = np.eye(3)
            f_3d = i3.at[:2, :2].set(F_2d)
            j = np.linalg.det(f_3d)
            m, m_tm = simp_mix(rho_hat)
            i1_bar = (j ** (-2.0 / 3.0)) * np.trace(f_3d.T @ f_3d)
            psi_neo = 0.5 * k_bulk * (np.log(j) ** 2) + 0.5 * g_solid * (i1_bar - 3.0)

            psi_vol = 0.5 * (GAMMA_C * k_bulk) * (j + 1.0 / j - 2.0)
            u = polar_rotation(f_3d).T @ f_3d
            psi_biot = 0.5 * (GAMMA_E * e_char) * np.sum((u - i3) ** 2)
            return m * psi_neo + m_tm * (psi_vol + psi_biot)

        p_fn = jax.grad(psi, argnums=0)

        def stresses(u_grad, rho_hat):
            f_2d = u_grad + noise + np.eye(self.fes[0].vec)
            return p_fn(f_2d, rho_hat)

        return stresses, None, None

    def get_laplace_kernel(self, tensor_map):
        num_nodes = self.fes[0].num_nodes

        def laplace_kernel(
            cell_sol_flat,
            cell_shape_grads,
            cell_v_grads_JxW,
            rho_hat_cell,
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
            p_quads = jax.vmap(tensor_map)(u_grads, rho_hat_cell)
            val_hyp = np.sum(
                p_quads[:, None, :, :] * cell_v_grads_jxw, axis=(0, -1)
            )

            delta_d = jax.flatten_util.ravel_pytree(cell_sol - u_old_cell)[0]
            f_reg = k_r_cell @ delta_d
            val_reg = self.unflatten_fn_dof(f_reg)[0]

            return jax.flatten_util.ravel_pytree(val_hyp + val_reg)[0]

        return laplace_kernel

    def set_params(self, params):
        rho_hat, ux_d, uy_d, u_old = params
        k_r = k_R_from_rho(rho_hat, self._kr_jxw, self._kr_a, self.kappa_R)
        u_old_cells = u_old[self.fe.cells]
        self.internal_vars = [rho_hat, u_old_cells, k_r]
        self.internal_vars_surfaces = []
        gamma_ux, gamma_uy = gamma_d_dirichlet_fns(ux_d, uy_d)
        dbc = self.fe.dirichlet_bc_info
        dbc[2][2] = gamma_ux
        dbc[2][3] = gamma_uy
        self.fe.update_Dirichlet_boundary_conditions(dbc)


def set_contact_problem():
    ele_type = 'QUAD4'
    cell_type = get_meshio_cell_type(ele_type)
    meshio_mesh = rectangle_mesh(
        Nx=int(round(nelx)), Ny=int(round(nely)),
        domain_x=Lx, domain_y=Ly,
    )
    mesh = Mesh(meshio_mesh.points, meshio_mesh.cells_dict[cell_type])
    atol = 1e-5

    def left_wall(point):
        return np.isclose(point[0], 0.0, atol=atol)

    def gamma_d(point):
        return np.isclose(point[0], Lx, atol=atol)

    def zero_val(point):
        return 0.0

    def gamma_d_uy_init(_point):
        return -U0

    dirichlet_bc_info = [
        [left_wall, left_wall, gamma_d, gamma_d],
        [0, 1, 0, 1],
        [zero_val, zero_val, zero_val, gamma_d_uy_init],
    ]

    return Contact(
        mesh, vec=2, dim=2, ele_type=ele_type,
        quadrature_rule='Gauss-Lobatto-Legendre', quadrature_order=2,
        dirichlet_bc_info=dirichlet_bc_info,
        location_fns=[],
    )