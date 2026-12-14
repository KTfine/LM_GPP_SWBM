"""List IDs and maps for the two diagnostics separately from ordinary generation."""
from collections import defaultdict
import json
from pathlib import Path


def inventory(root):
    root = Path(root)
    record = {}
    for split, folder in (("dev", "data_preview"), ("test", "data")):
        record[split] = {}
        ordinary = [json.loads(line) for line in (root / folder / ("dev.jsonl" if split=="dev" else "test.jsonl")).read_bytes().splitlines()]
        def world(row):
            return (tuple(row["start"]), tuple(row["goal"]), tuple(sorted(map(tuple, row["obstacles"]))))
        used = {world(r) for r in ordinary}
        assert all(not r.get("generation_pair_id") for r in ordinary if r["task"] == "generate")
        for purpose, dataset, field in (("generation","gen_diagnostic","generation_pair_id"),
                                        ("verification","diagnostic","pair_id")):
            path = root / folder / (dataset+".jsonl")
            rows = [json.loads(line) for line in path.read_bytes().splitlines()]
            groups = defaultdict(list)
            for row in rows:
                groups[row[field]].append(row)
                assert world(row) not in used
                used.add(world(row))
            assert len(groups) == 8 and len(rows) == 16
            entries = []
            for pair_id, members in sorted(groups.items()):
                assert len(members) == 2
                a, b = members
                assert a["start"]==b["start"] and a["goal"]==b["goal"] and a["layout_id"]!=b["layout_id"]
                if purpose=="generation":
                    assert not set(a["legal_first_steps"]) & set(b["legal_first_steps"])
                else:
                    assert a["candidate"]==b["candidate"]
                    assert {a["execution"]["success"],b["execution"]["success"]}=={False,True}
                cols = ["id","layout_id","difficulty","start","goal","obstacles"]
                cols += ["legal_first_steps"] if purpose=="generation" else ["candidate"]
                entries.append({"pair_id":pair_id, "maps":[{k:m[k] for k in cols} for m in members]})
            record[split][purpose]={"questions":len(rows),"pairs":len(groups),"items":entries}
    return record
