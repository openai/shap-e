from io import BytesIO

import numpy as np

from shap_e.rendering.mesh import TriMesh


def test_save_optional_channels():
    verts = np.eye(3)
    faces = np.array([[0, 1, 2]])
    colors = {"R": np.array([1.0, 0.0, 0.0])}
    labels = {"label": np.array([7])}
    for vertex, face in [(None, None), (colors, None), (None, labels), (colors, labels)]:
        mesh = TriMesh(verts, faces, vertex_channels=vertex, face_channels=face)
        stream = BytesIO()
        mesh.save(stream)
        stream.seek(0)
        restored = TriMesh.load(stream)

        np.testing.assert_array_equal(restored.verts, verts)
        np.testing.assert_array_equal(restored.faces, faces)
        for actual, expected in [
            (restored.vertex_channels, vertex or {}),
            (restored.face_channels, face or {}),
        ]:
            assert actual.keys() == expected.keys()
            for key, values in expected.items():
                np.testing.assert_array_equal(actual[key], values)
