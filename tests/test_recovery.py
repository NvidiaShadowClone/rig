"""Check crash recovery policy independently of Blender's native process."""
import io, sys, tempfile, json, unittest
from pathlib import Path
from unittest.mock import patch, MagicMock
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import autorig

class Recovery(unittest.TestCase):
    def run_case(self,exit_code,method="auto",stage="Generating Blender heat weights",names="autorig"):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            cmds=[]
            def popen(cmd,**kwargs):
                cmds.append(cmd)
                p=MagicMock()
                p.stdout=io.StringIO("AUTORIG | "+stage+"\n")
                p.wait.return_value=exit_code
                if len(cmds)==2:
                    dest=Path(cmd[cmd.index("--output")+1])
                    (dest/"character.blend").write_bytes(b"fixture")
                    (dest/"report.json").write_text(json.dumps(dict(status="PASS",exports=["character.blend"])))
                    p.wait.return_value=0
                return p
            with patch.object(autorig.subprocess,'Popen',side_effect=popen):
                _,report=autorig.run_job('blender',root/'model.glb',root,['blend'],method=method,emit=lambda x:None,names=names)
            return cmds,report

    def test_heat_crash(self):
        cmds,r=self.run_case(-11)
        self.assertEqual(len(cmds),2)
        self.assertEqual(cmds[1][cmds[1].index('--method')+1],'geometry')
        self.assertEqual(cmds[1][cmds[1].index('-t')+1],'1')
        self.assertEqual(r['status'],'PASS')
        self.assertIn('recovery',r)

    def test_retry_keeps_the_bone_names(self):
        cmds,_=self.run_case(-11,names="unreal")
        self.assertEqual([c[c.index("--names")+1] for c in cmds],["unreal","unreal"])

    def test_no_recovery_on_cancel_or_other_stages(self):
        for args in [(-15,), (1,), (2,), (-11,'heat'),(-11,'auto','Verifying FBX animation')]:
            cmds,r=self.run_case(*args)
            self.assertEqual(len(cmds),1)
            self.assertEqual(r['status'],'FAIL')
if __name__=='__main__':unittest.main()
