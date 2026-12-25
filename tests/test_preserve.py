"""Converted copies of already rigged models. The importers and exporters are mocked."""
import tempfile, unittest
from pathlib import Path
from types import SimpleNamespace as N
from unittest.mock import MagicMock, patch
import numpy as np
from blender_stubs import install
bpy = install()
import game, preserve

XYZ = np.random.default_rng(0).random((50, 3)).astype(np.float32)


class Vertices(list):
    def foreach_get(self, _, a): a[:] = XYZ.ravel()


def scene(start=0., end=24.):
    action = N(name="walk", frame_range=(start, end), fcurves=[N(data_path='pose.bones["hip"].location')])
    rig = N(type="ARMATURE", data=N(bones=[N(name="hip")]), animation_data=N(action=action))
    mesh = N(type="MESH", name="m", vertex_groups=[N(index=0, name="hip")], matrix_world=np.eye(4), find_armature=lambda: rig,
             data=N(vertices=Vertices([N(groups=[N(group=0, weight=1.)])] * 50)))
    mesh.evaluated_get = lambda graph: mesh
    s = bpy.context.scene
    s.objects, s.render.fps, s.render.fps_base = [rig, mesh], 24, 1
    return action


class GameTests(unittest.TestCase):
    def test_importer_bone_shape_is_not_part_of_the_character(self):
        ball, body = MagicMock(type="MESH"), N(type="MESH", name="body", vertex_groups={})
        bone = lambda i: N(name=f"b{i}", head_local=np.zeros(3), tail_local=np.ones(3), parent=None)
        rig = N(type="ARMATURE", animation_data=None, matrix_world=np.eye(3), pose=N(bones=[N(custom_shape=ball), N(custom_shape=None)]))
        rig.data = N(bones=type("Bones", (dict,), {"__iter__": lambda s: iter(s.values())})({f"b{i}": bone(i) for i in range(21)}))
        bpy.context.scene.objects = [rig, ball, body]
        measured = []
        def snapshot(meshes, bones):
            measured.append(meshes)
            return np.zeros((1, 3)), None
        with tempfile.TemporaryDirectory() as d, patch.object(game, "mapped", lambda n, t: n), \
                patch.object(game, "vertex_snapshot", snapshot), patch.object(game, "verify_exports"), \
                patch.object(game, "export_files", lambda r, m, stage, f: (stage / "character.fbx").write_bytes(b"x")):
            game.convert(Path(d) / "a.glb", "Unity", Path(d) / "b.fbx")
        self.assertEqual(measured, [[body]])


if __name__ == "__main__": unittest.main()
