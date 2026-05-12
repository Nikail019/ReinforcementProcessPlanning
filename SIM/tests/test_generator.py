import numpy as np

from data.generator import PartGenerator


def test_blind_hole_shapes_and_binary_grids():
    part = PartGenerator(seed=1).generate_blind_hole(
        {"tolerance": "H6", "finish": "Ra0.8"}
    )
    assert part["stock_grid"].shape == (16, 16, 16)
    assert part["target_grid"].shape == (16, 16, 16)
    assert part["pmi_grid"].shape == (16, 16, 16, 2)
    assert set(np.unique(part["stock_grid"])) == {1}
    assert set(np.unique(part["target_grid"])).issubset({0, 1})
    assert np.count_nonzero(part["target_grid"] == 0) > 0


def test_same_geometry_different_pmi():
    gen = PartGenerator(seed=2)
    tight = gen.generate_blind_hole({"tolerance": "H6", "finish": "Ra0.8"}, seed=3)
    loose = gen.generate_blind_hole(
        {"tolerance": "H12", "finish": "Ra6.3"},
        geometry_params=tight["geometry_params"],
    )
    np.testing.assert_array_equal(tight["target_grid"], loose["target_grid"])
    assert not np.array_equal(tight["pmi_grid"], loose["pmi_grid"])


def test_multi_feature_part_generates_labels():
    part = PartGenerator(seed=4).generate_multi_feature_part(n_features=2)
    assert len(part["feature_labels"]) == 2
    assert len(part["geometry_params"]) == 2

