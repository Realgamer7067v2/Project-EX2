import numpy as np

from plate_affine_demo import DEV_SEEDS, HOLDOUT_SEEDS, acceptable_affine, measure, mild_pose


def test_affine_bounds_reject_reflection_scale_and_shear():
    assert acceptable_affine(np.array([[1.02, 0.04, 0], [-0.03, 0.99, 0]]))
    assert not acceptable_affine(np.array([[-1., 0, 0], [0, 1, 0]]))
    assert not acceptable_affine(np.array([[1.3, 0, 0], [0, 1, 0]]))
    assert not acceptable_affine(np.array([[1., 0.20, 0], [0, 1, 0]]))


def test_refinement_improves_alignment_on_development_pose():
    assert set(DEV_SEEDS).isdisjoint(HOLDOUT_SEEDS)
    _, crops = mild_pose(DEV_SEEDS[0])
    _, translation = measure(crops, False, False)
    _, affine = measure(crops, True, False)
    assert translation["affine_attempts"] == 0
    assert 0 < affine["affine_attempts"] <= affine["translation_attempts"] <= 33
    assert affine["accepted_non_guide"] > translation["accepted_non_guide"]
    assert affine["median_residual"] < translation["median_residual"]
