"""Tests for bilateral facial asymmetry math, face alignment, landmark caching, and graph building."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from facial_paralysis.data.graph_builder import GraphBuilder
from facial_paralysis.data.landmark_detector import landmark_cache_path
from facial_paralysis.data.preprocessing import (
    BILATERAL_REGION_PAIRS,
    AsymmetryAnalyzer,
    FacePreprocessor,
    flip_landmarks_horizontally,
)


def make_symmetric_landmarks(center: tuple[float, float] = (112.0, 112.0), scale: float = 1.0) -> np.ndarray:
    """Create a geometrically symmetric 68-landmark face template."""
    cx, cy = center
    lm = np.zeros((68, 2), dtype=np.float32)

    # Midline points
    for idx, y_off in ((8, 55.0), (27, -10.0), (28, 0.0), (29, 10.0), (30, 18.0), (33, 24.0), (51, 34.0), (57, 44.0), (62, 36.0), (66, 41.0)):
        lm[idx] = [cx, cy + y_off * scale]

    # Symmetric bilateral pairs
    pair_coords = {
        # Jaw
        (0, 16): (-50.0, -5.0),
        (1, 15): (-48.0, 8.0),
        (2, 14): (-45.0, 20.0),
        (3, 13): (-40.0, 32.0),
        (4, 12): (-33.0, 42.0),
        (5, 11): (-25.0, 49.0),
        (6, 10): (-16.0, 53.0),
        (7, 9): (-8.0, 55.0),
        # Eyebrows
        (17, 26): (-36.0, -28.0),
        (18, 25): (-30.0, -32.0),
        (19, 24): (-22.0, -33.0),
        (20, 23): (-14.0, -31.0),
        (21, 22): (-8.0, -28.0),
        # Lower nose
        (31, 35): (-10.0, 22.0),
        (32, 34): (-5.0, 23.0),
        # Eyes
        (36, 45): (-30.0, -15.0),
        (37, 44): (-24.0, -18.0),
        (38, 43): (-18.0, -18.0),
        (39, 42): (-13.0, -15.0),
        (40, 47): (-18.0, -12.0),
        (41, 46): (-24.0, -12.0),
        # Mouth outer & inner
        (48, 54): (-20.0, 38.0),
        (49, 53): (-13.0, 35.0),
        (50, 52): (-6.0, 34.0),
        (59, 55): (-13.0, 42.0),
        (58, 56): (-6.0, 43.0),
        (60, 64): (-15.0, 38.0),
        (61, 63): (-7.0, 36.0),
        (67, 65): (-7.0, 40.0),
    }

    for (l_idx, r_idx), (x_off, y_off) in pair_coords.items():
        lm[l_idx] = [cx + x_off * scale, cy + y_off * scale]
        lm[r_idx] = [cx - x_off * scale, cy + y_off * scale]

    return lm


def test_asymmetry_is_zero_for_symmetric_face_and_positive_for_droop() -> None:
    analyzer = AsymmetryAnalyzer()
    sym = make_symmetric_landmarks()

    total_sym, regions_sym = analyzer.calculate_asymmetry_index(sym)
    assert total_sym == pytest.approx(0.0, abs=1e-6)
    assert all(val == pytest.approx(0.0, abs=1e-6) for val in regions_sym.values())

    # Simulate unilateral stroke droop at right mouth corner (landmark 54).
    droopy = sym.copy()
    droopy[54, 1] += 12.0
    total_droop, regions_droop = analyzer.calculate_asymmetry_index(droopy)

    assert total_droop > 0.0
    assert regions_droop["mouth"] > 0.0
    assert regions_droop["eyes"] == pytest.approx(0.0, abs=1e-6)


def test_asymmetry_is_scale_rotation_and_translation_invariant() -> None:
    analyzer = AsymmetryAnalyzer()
    base = make_symmetric_landmarks()
    base[54, 1] += 10.0  # Unilateral mouth droop
    base[45, 1] += 4.0  # Slight eye droop
    base_score, _ = analyzer.calculate_asymmetry_index(base)

    # Scale x3 and translate
    scaled_shifted = base * 3.0 + np.array([500.0, -250.0], dtype=np.float32)
    ss_score, _ = analyzer.calculate_asymmetry_index(scaled_shifted)
    assert ss_score == pytest.approx(base_score, rel=1e-5)

    # Rotate 22 degrees
    theta = np.radians(22.0)
    rot = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]], dtype=np.float32)
    rotated = base @ rot.T
    rot_score, _ = analyzer.calculate_asymmetry_index(rotated)
    assert rot_score == pytest.approx(base_score, rel=1e-5)


def test_asymmetry_invalid_inputs_always_return_consistent_tuple() -> None:
    analyzer = AsymmetryAnalyzer()
    for bad in (None, np.zeros((68, 2), dtype=np.float32), np.ones((10, 2), dtype=np.float32)):
        score, regions = analyzer.calculate_asymmetry_index(bad)
        assert score == 0.0
        assert isinstance(regions, dict)
        assert set(regions.keys()) == set(BILATERAL_REGION_PAIRS.keys())


def test_flip_landmarks_preserves_asymmetry_index() -> None:
    analyzer = AsymmetryAnalyzer()
    lm = make_symmetric_landmarks()
    lm[54, 1] += 10.0
    orig_score, _ = analyzer.calculate_asymmetry_index(lm)

    flipped = flip_landmarks_horizontally(lm, image_width=224)
    flipped_score, _ = analyzer.calculate_asymmetry_index(flipped)
    assert flipped_score == pytest.approx(orig_score, rel=1e-5)


def test_face_preprocessor_aligns_image_and_landmarks() -> None:
    prep = FacePreprocessor(img_size=224, use_clahe=True)
    img = np.full((224, 224, 3), 128, dtype=np.uint8)

    # Rotate symmetric face by 15 degrees so eye line is tilted.
    lm = make_symmetric_landmarks(center=(112.0, 112.0))
    theta = np.radians(15.0)
    rot = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]], dtype=np.float32)
    tilted_lm = ((lm - 112.0) @ rot.T + 112.0).astype(np.float32)

    aligned_img, aligned_lm = prep.align_face(img, tilted_lm, return_landmarks=True)
    assert aligned_img.shape == (224, 224, 3)
    assert aligned_lm is not None

    left_eye = aligned_lm[36:42].mean(axis=0)
    right_eye = aligned_lm[42:48].mean(axis=0)
    residual_angle = abs(np.degrees(np.arctan2(right_eye[1] - left_eye[1], right_eye[0] - left_eye[0])))
    assert residual_angle < 1.0


@pytest.mark.parametrize("topology", ["anatomical", "delaunay", "knn"])
def test_graph_builder_topologies_and_edge_features(topology: str) -> None:
    lm = make_symmetric_landmarks()
    builder = GraphBuilder(topology=topology, add_edge_attr=True)
    graph = builder.build_graph(lm)

    assert graph.num_nodes == 68
    assert graph.x.shape == (68, 2)
    assert graph.edge_index.shape[0] == 2
    assert graph.edge_index.shape[1] > 0
    assert graph.edge_attr.shape == (graph.edge_index.shape[1], 3)

    # Dummy graph for missing landmarks
    dummy = builder.build_graph(None)
    assert dummy.num_nodes == 68
    assert dummy.x.shape == (68, 2)
    assert dummy.edge_index.shape == (2, 0)
    assert dummy.edge_attr.shape == (0, 3)


def test_landmark_cache_path_avoids_cross_class_collisions(tmp_path: Path) -> None:
    stroke_img = tmp_path / "Stroke" / "001.jpg"
    non_stroke_img = tmp_path / "NonStroke" / "001.jpg"
    cache_dir = tmp_path / "landmarks"

    p1 = landmark_cache_path(stroke_img, cache_dir)
    p2 = landmark_cache_path(non_stroke_img, cache_dir)
    assert p1 != p2
