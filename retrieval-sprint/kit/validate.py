"""Local structural checks. Does not verify permission, provenance or redaction."""
from pathlib import Path
from collections import Counter,defaultdict
import json,sys
from jsonschema import Draft202012Validator
schema=json.loads(Path(__file__).with_name("records.schema.json").read_text())
Draft202012Validator.check_schema(schema)
def check(ok,message):
    if not ok: raise ValueError(message)
def read(directory,key):
    validator=Draft202012Validator(schema["$defs"][key])
    with (directory/(key+".jsonl")).open(encoding="utf-8") as fh:
        for line,row in enumerate(fh,1):
            if not row.strip(): continue
            try: obj=json.loads(row)
            except ValueError: raise ValueError(f"{key} line {line} invalid JSON") from None
            error=next(validator.iter_errors(obj),None)
            check(error is None,f"{key} line {line} invalid field or type at {list(error.path) if error else ''}")
            yield obj
def audit(directory,complete=False):
    projects={}; families={}; assets={}; queries={}; grades=defaultdict(dict); coverage={}
    def bind(table,key,value):
        check(table.setdefault(key,value)==value,"conflicting project or split")
    for a in read(directory,"assets"):
        p=a["project_id"]; aid=a["asset_id"]
        bind(projects,p,a["split"])
        for k in ("source_id","duplicate_family"): bind(families,(k,a[k]),p)
        check(aid not in assets and a["end_ms"]>a["start_ms"],"duplicate asset or bad interval")
        assets[aid]=a
    for q in read(directory,"queries"):
        p=q["project_id"]; qid=q["query_id"]
        bind(projects,p,q["split"])
        for k in ("session_id","task_id"): bind(families,(k,q[k]),p)
        check(qid not in queries,"duplicate query")
        for aid in q["used_asset_ids"]:
            check(aid in assets and assets[aid]["split"]==q["split"],"invalid selected asset")
        queries[qid]=q
    for j in read(directory,"judgments"):
        qid,aid=j["query_id"],j["asset_id"]
        check(qid in queries and aid in assets and queries[qid]["split"]==assets[aid]["split"],"unknown or cross-split judgment")
        key=j["rater_id"] if j["stage"]=="blind" else None
        pair=grades[qid,aid]
        check(key not in pair,"duplicate blind rating or multiple final grades")
        pair[key]=j["grade"]
    for r in read(directory,"coverage"):
        qid=r["query_id"]
        check(qid in queries and qid not in coverage,"unknown or repeated coverage")
        check({"answerable":"graded_hit","verified_absent":"catalog_audit","unresolved":"pool_only"}[r["status"]]==r["evidence"],"coverage evidence mismatch")
        coverage[qid]=r["status"]
    hits=set(); pairs=set(); overlap=0
    for (qid,aid),pair in grades.items():
        if complete: check(None in pair and len(pair)>=2,"need blind and final grades")
        if pair.get(None,-1)>=2: hits.add(qid)
        if len(pair)-int(None in pair)>=2: overlap+=1
        pairs.add(qid)
    if complete:
        check(bool(queries) and bool(assets) and set(coverage)==pairs==set(queries),"missing rows or incomplete coverage")
        check(hits=={q for q,v in coverage.items() if v=="answerable"},"grade and coverage conflict")
    return dict(assets=len(assets),queries=len(queries),projects=len(projects),pairs=len(grades),double_rated=overlap,answerable=len(hits),coverage=Counter(coverage.values()),mix=Counter(q["category"] for q in queries.values()),query_splits=Counter(q["split"] for q in queries.values()),asset_splits=Counter(a["split"] for a in assets.values()))
if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("folder",type=Path)
    parser.add_argument("--complete",action="store_true")
    args=parser.parse_args()
    print(json.dumps(audit(args.folder,args.complete),indent=2))
