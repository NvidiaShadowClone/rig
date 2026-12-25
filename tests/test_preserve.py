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


class PreserveTests(unittest.TestCase):
    def convert(self, *formats, suffix=".glb", actions=(), images=()):
        bpy.reset_mock(side_effect=True)
        bpy.data.actions, bpy.data.images = [scene(), *actions], list(images)
        write = lambda filepath, **kw: Path(filepath).write_bytes(b"x")
        bpy.ops.export_scene.fbx.side_effect = bpy.ops.export_scene.gltf.side_effect = write
        bpy.ops.wm.save_as_mainfile.side_effect = write
        # Blender's FBX importer moves every key by anim_offset, 1 unless told otherwise.
        bpy.ops.import_scene.fbx.side_effect = lambda anim_offset=1., **kw: scene(anim_offset, 24 + anim_offset)
        report = {"warnings": []}
        with tempfile.TemporaryDirectory() as d:
            source = Path(d) / ("source" + suffix)
            source.write_bytes(b"x")
            out = Path(d) / "out"
            out.mkdir()
            preserve.preserve(N(markers=None, hands="auto", formats=list(formats), output=out, input=source,
                                original_hash=preserve.digest(source)), report)
        return report

    def test_fbx_check_keeps_source_frames(self):
        self.assertEqual(self.convert("fbx")["export_verification"][0]["frames"], (0, 24))

    def test_fbx_embeds_textures(self):
        self.convert("fbx")
        options = bpy.ops.export_scene.fbx.call_args.kwargs
        self.assertEqual((options.get("path_mode"), options.get("embed_textures")), ("COPY", True))

    def test_left_out_clips_are_named(self):
        run = N(name="run", fcurves=[N(data_path='pose.bones["hip"].location')])
        cube = N(name="spin", fcurves=[N(data_path="location")])
        note, = self.convert("fbx", "blend", actions=[run, cube])["warnings"]
        self.assertIn("run", note)
        self.assertNotIn("spin", note)
        self.assertEqual(self.convert("glb", "blend", actions=[run])["warnings"], [])

    def test_blend_packs_unloaded_textures_and_names_missing_ones(self):
        image = lambda name, **kw: N(name=name, source="FILE", has_data=False, packed_file=None, pack=MagicMock(**kw))
        good, lost = image("skin.png"), image("lost.png", side_effect=RuntimeError("no file"))
        note, = self.convert("blend", images=[lost, good])["warnings"]
        good.pack.assert_called_once()
        self.assertIn("lost.png", note)
        self.assertNotIn("skin.png", note)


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
