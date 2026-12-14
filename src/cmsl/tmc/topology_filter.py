import jax.numpy as np
import numpy as onp


class TopologyFilter:

    def __init__(self, fe, filter_radius=None, beta=1.0, eta_B=0.5, eta_D=0.45):
        self.fe = fe
        self.beta = beta
        self.eta_B = eta_B   
        self.eta_D = eta_D   # volume constraint projection
        if filter_radius is None:
            h = np.sqrt(np.mean(np.sum(fe.JxW, axis=1)))
            filter_radius = 5 * h
        self.filter_radius = float(filter_radius)
        self.filter_matrix = self._build_filter_matrix()

    def _compute_cell_centroids(self):
        cell_coords = np.take(self.fe.points, self.fe.cells, axis=0)
        return np.mean(cell_coords, axis=1)

    def _build_filter_matrix(self):
        centroids = self._compute_cell_centroids()
        diff = centroids[:, None, :] - centroids[None, :, :]
        distances = np.sqrt(np.sum(diff ** 2, axis=2))
        weights = np.maximum(0.0, self.filter_radius - distances)
        weights = weights / (np.sum(weights, axis=1, keepdims=True) + 1e-12)
        return weights  

    def apply_filter(self, x):
        return self.filter_matrix @ np.reshape(x, (-1, 1))

    def heaviside_projection(self, rho_tilde, eta):
        num = np.tanh(self.beta * eta) + np.tanh(self.beta * (rho_tilde - eta))
        den = np.tanh(self.beta * eta) + np.tanh(self.beta * (1.0 - eta))
        return num / den

    def forward(self, x):
        rho_tilde = self.apply_filter(x)
        rho_phys = self.heaviside_projection(rho_tilde, self.eta_B)
        rho_vol = self.heaviside_projection(rho_tilde, self.eta_D)
        return rho_tilde, rho_phys, rho_vol

    def get_physical_density(self, x):
        _, rho_phys, rho_vol = self.forward(x)
        return rho_phys, rho_vol

    def cell_to_quad(self, rho_cell):
        return np.repeat(np.reshape(rho_cell, (-1, 1)), self.fe.num_quads, axis=1)


def advance_beta(beta, iteration, *, period=8, mult=1.075, beta_max=15.0):
    if iteration > 0 and iteration % period == 0:
        return min(beta * mult, beta_max)
    return beta
