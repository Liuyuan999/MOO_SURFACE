"""Regression tests for the corrected equal-volume/cache-free M=4 E.2 path."""

import numpy as np
from pymoo.util.ref_dirs import get_reference_directions

from surface.geometry.reconstruction_nd import LocalWendlandP2ND
from surface.geometry.simplex_m4 import tetrahedral_lattice
from surface.transport.bernstein_moser_m4 import (
    _compositions,
    certify_m4,
    face_enriched_simplex_points_m4,
    project_s4_equivariant_coefficients,
    s4_equivariance_error,
    simplex_points,
)
from surface.transport.density_m4 import ContinuousReconstructionDensityM4
from surface.transport.density_nd import ContinuousReconstructionDensityND
from surface.transport.bernstein_moser_nd import (
    _compositions as compositions_nd,
    face_enriched_simplex_points_nd,
    near_face_no_rejection_simplex_points_nd,
    permutation_equivariance_error,
    project_permutation_equivariant_coefficients,
    simplex_points as simplex_points_nd,
)


class _IdentityMap:
    def apply(self, points):
        return np.asarray(points, dtype=float).copy()


def test_p6_identity_passes_unchanged_equal_cell_certificate():
    mesh = tetrahedral_lattice(6)
    assert len(mesh.tetrahedra) == 216
    certificate = certify_m4(
        _IdentityMap(), mesh, lambda points: np.full(len(points), 6.0),
        samples=(1, 2), seed=48007,
    )
    assert certificate["independent_mass_residual_high"] < 1.0e-8
    assert certificate["maximum_face_drift"] < 1.0e-12
    assert certificate["minimum_orientation_ratio"] > 0.0


def test_s4_projection_is_idempotent_and_equivariant():
    degree = 7
    coefficients = np.random.default_rng(7).normal(
        size=3 * len(_compositions(degree - 2)),
    )
    projected = project_s4_equivariant_coefficients(degree, coefficients)
    np.testing.assert_allclose(
        project_s4_equivariant_coefficients(degree, projected), projected,
        atol=1.0e-14,
    )
    assert s4_equivariance_error(
        degree, projected, simplex_points(32, seed=91),
    ) < 1.0e-13
    cloud, diagnostics = face_enriched_simplex_points_m4(240, seed=17)
    assert cloud.shape == (240, 3)
    assert diagnostics["permutation_count_min"] == 10
    assert diagnostics["permutation_count_max"] == 10


def test_continuous_affine_chart_density_is_uniform_without_cache():
    mesh = tetrahedral_lattice(2)
    reconstruction = LocalWendlandP2ND(
        mesh.uvw, mesh.barycentric, stencil_size=10,
    )
    density = ContinuousReconstructionDensityM4.empty(
        alpha=0.2, finite_difference_step=0.02,
    ).append(reconstruction, samples=256, seed=7)
    probes = simplex_points(64, seed=9)
    np.testing.assert_allclose(density(probes), 6.0, atol=1.0e-11)
    assert density.normalization_error(samples=256, seed=11) < 1.0e-12


def test_m6_continuous_affine_density_is_uniform():
    barycentric = np.asarray(
        get_reference_directions("das-dennis", 6, n_partitions=2), dtype=float,
    )
    nodes = barycentric[:, 1:]
    values = nodes @ np.arange(30, dtype=float).reshape(5, 6) + 2.0
    reconstruction = LocalWendlandP2ND(nodes, values, stencil_size=21)
    density = ContinuousReconstructionDensityND.empty(
        alpha=0.3, objectives=6, finite_difference_step=0.02,
    ).append(reconstruction, samples=256, seed=13)
    probes = simplex_points_nd(32, 6, seed=19)
    np.testing.assert_allclose(density(probes), 120.0, rtol=1e-10, atol=1e-9)
    assert density.normalization_error(samples=256, seed=23) < 1e-10


def test_m6_no_rejection_near_face_cloud():
    cloud, diagnostics = near_face_no_rejection_simplex_points_nd(1440, 6, seed=23)
    barycentric = np.column_stack((1.0 - cloud.sum(axis=1), cloud))
    assert cloud.shape == (1440, 5)
    assert diagnostics["sampling_candidates_generated"] == 1440
    assert diagnostics["sampling_points_accepted"] == 1440
    assert diagnostics["sampling_rejections"] == 0
    assert diagnostics["permutation_count_min"] == 2
    assert diagnostics["permutation_count_max"] == 2
    assert np.min(barycentric) > 0.0
    np.testing.assert_allclose(barycentric.sum(axis=1), 1.0, atol=1.0e-14)


def test_m6_balanced_cloud_and_exact_permutation_projection():
    cloud, diagnostics = face_enriched_simplex_points_nd(1440, 6, seed=29)
    assert cloud.shape == (1440, 5)
    assert diagnostics["permutation_count_min"] == 2
    assert diagnostics["permutation_count_max"] == 2
    degree = 3
    coefficients = np.random.default_rng(11).normal(
        size=5 * len(compositions_nd(degree - 2, 6)),
    )
    projected = project_permutation_equivariant_coefficients(6, degree, coefficients)
    np.testing.assert_allclose(
        project_permutation_equivariant_coefficients(6, degree, projected),
        projected, atol=1.0e-13,
    )
    assert permutation_equivariance_error(
        6, degree, projected, simplex_points_nd(4, 6, seed=31),
    ) < 1.0e-12
