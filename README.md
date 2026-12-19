# Third Medium Contact (TMC)

A differentiable finite element framework for large deformation contact and self-contact, implemented using [JAX](https://github.com/jax-ml/jax) and [JAX-FEM](https://github.com/deepmodeling/jax-fem).

## Overview

The third medium contact (TMC) method models contact implicitly through the constitutive response of a fictitious compliant medium, without explicit contact search or separate contact interface discretization.

<p align="center">
  <img src="images/kinematics.png" width="520" alt="Third medium contact formulation" />
</p>
<p align="center">
  <em>Illustration of two deformable solids interacting through a third medium in the reference and current configurations.</em>
</p>

This framework combines an element-wise regularization based on linearized incremental rotation with a third medium material model comprising a volumetric barrier and a Biot strain energy.

## Key Features

- **Implicit contact:** No explicit contact search or direct enforcement of contact inequality constraints.
- **Incremental rotation regularization:** Controls element distortion without directly penalizing the symmetric part of the incremental displacement gradient.
- **First-order finite elements:** Supports quadrilateral and hexahedral elements without additional degrees of freedom.
- **Constant regularization tangent:** Precomputable and reusable for a fixed reference mesh and regularization parameter.
- **Automatic differentiation:** Leverages JAX-FEM to facilitate gradient-based topology optimization and inverse design.
- **2D and 3D:** Supports large deformation contact and self-contact.

## Installation

Install [JAX](https://docs.jax.dev/en/latest/installation.html) and the required dependencies, including `basix`, `meshio`, `scipy`, and `petsc4py`.

From the repository root, run:

```bash
pip install -e .
```

JAX-FEM is included in `src/jax_fem`. Adjust `CUDA_VISIBLE_DEVICES` in the example scripts to match your hardware configuration.

## Examples

### 1. 2D Closed-Box Self-Contact

A closed-box structure undergoing double self-contact under displacement-controlled loading.

<p align="center">
  <img src="images/2Dbox.png" width="520" alt="Closed-box benchmark" />
</p>
<p align="center">
  <em>Geometry and boundary conditions of the closed-box benchmark.</em>
</p>

```bash
python examples/2D_box/main.py
```

<p align="center">
  <img src="images/box.gif" width="520" alt="Closed-box self-contact simulation" />
</p>
<p align="center">
  <em>Evolution of double self-contact deformation during loading.</em>
</p>

### 2. Contact Between Multiple 3D Columns

Contact between four columns subjected to combined torsional and axial loading.

<p align="center">
  <img src="images/3D.png" width="520" alt="Multiple 3D columns benchmark" />
</p>
<p align="center">
  <em>Geometry, finite element discretization, and loading conditions.</em>
</p>

```bash
python examples/multi_rotation/main.py
```

<p align="center">
  <img src="images/3D.gif" width="520" alt="Contact between multiple 3D columns" />
</p>
<p align="center">
  <em>Contact between multiple columns during torsional and tensile loading.</em>
</p>

### 3. Topology Optimization of a self-contact Hook

Density-based design of a hook whose contact is carried by the third medium. The solid uses a Neo-Hookean energy and the third medium a Biot energy.

<p align="center">
  <img src="images/TO.png" width="520" alt="Hook topology optimization setup" />
</p>
<p align="center">
  <em>Design domain, passive regions, and displacement-controlled loading.</em>
</p>

```bash
python examples/TO/run.py
```

<p align="center">
  <img src="images/TO.gif" width="520" alt="Hook topology optimization" />
</p>
<p align="center">
  <em>Evolution of the material layout during optimization.</em>
</p>

## Citation

If you find this work useful, please consider citing the following paper:

Wang, X., Mou, G., Xu, B., & Xue, T. (2026). Incremental Rotation Regularization for Third Medium Contact with First-Order Finite Elements. arXiv. https://arxiv.org/abs/2612.25850

```bibtex
@article{wang2026incremental,
  title={Incremental Rotation Regularization for Third Medium Contact with First-Order Finite Elements},
  author={Wang, X. and Mou, G. and Xu, B. and Xue, T.},
  journal={arXiv preprint arXiv:2612.25850},
  year={2026},
  url={https://arxiv.org/abs/2612.25850}
}