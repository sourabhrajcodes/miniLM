"""Ephemeral unit fixtures only. No collection records are shipped."""
import unittest,tempfile,json
from pathlib import Path
from validate import audit
from rrf import fuse
class Test(unittest.TestCase):
    def test_fusion(self):
        self.assertEqual(fuse(['q','a','b','b'],['q','c','b'],'q'),['b','a','c'])
        self.assertEqual(len(fuse([str(i) for i in range(150)],[])),100)
    def test_audit(self):
        base=dict(project_id="p",split="train",permission_id="r",redaction_checked=True,language="en")
        q=dict(kind="query",**base,query_id="q",editor_id="e",session_id="s",task_id="t",source="log",text="TEST_ONLY",intent="TEST_ONLY",must_have=[],exclude=[],category="visual",used_asset_ids=["a"])
        a=dict(kind="asset",**base,asset_id="a",source_id="v",duplicate_family="d",start_ms=0,end_ms=1,description="TEST_ONLY",description_source="catalog",tags=[],transcript="",orientation="portrait",media_type="video")
        j=dict(kind="judgment",query_id="q",asset_id="a",rater_id="e",stage="blind",grade=2,reason="minor_edit",rubric_version="v1")
        c=dict(kind="coverage",query_id="q",reviewer_id="e",status="answerable",evidence="graded_hit")
        # Workspace-local fixture directory only (TEST_ONLY strings; no real records).
        # This avoids Windows sandbox chmod restrictions on tempfile.TemporaryDirectory cleanup.
        path=Path(__file__).resolve().parents[1]/"_test_tmp"/"case"
        path.mkdir(parents=True,exist_ok=True)
        def write(k,*rows): (path/(k+".jsonl")).write_text("".join(json.dumps(r)+"\n" for r in rows))
        write("assets",a);write("queries",q);write("judgments",j,dict(j,stage="final"));write("coverage",c)
        self.assertEqual(audit(path,True)["answerable"],1)
        write("coverage",dict(c,status="verified_absent",evidence="catalog_audit"))
        with self.assertRaises(ValueError): audit(path,True)
        write("assets",a,dict(a,asset_id="b",project_id="p2",split="test"))
        with self.assertRaises(ValueError): audit(path)
        write("assets",a);write("queries",dict(q,redaction_checked=False))
        with self.assertRaises(ValueError): audit(path)
if __name__=="__main__": unittest.main()
