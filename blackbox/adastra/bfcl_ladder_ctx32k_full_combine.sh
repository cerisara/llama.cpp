#!/bin/bash
set -e
BF=/lus/home/CT10/cad18201/ccerisara/bfcl
XP=/lus/home/CT10/cad18201/ccerisara/xp
PY=$BF/venv/bin/python
FINAL=$BF/project_ladder_ctx32k_full
rm -rf "$FINAL"
mkdir -p "$FINAL"
cp "$BF/bfcl_full_ids.json" "$FINAL/test_case_ids_to_generate.json"
echo "=== merging ctx32k full shard result files ==="
$PY - <<'PY'
import os, json, glob
BF="/lus/home/CT10/cad18201/ccerisara/bfcl"
FINAL=os.path.join(BF,"project_ladder_ctx32k_full")
SHARD_DIRS=["project_ladder_ctx32k_full_shard%d"%s for s in list(range(6))+list(range(7,24))]
SHARD_DIRS+=["project_ladder_ctx32k_full_shard6%s"%L for L in "abcd"]
SHARD_DIRS+=["project_ladder_ctx32k_full_repair%d"%i for i in range(60)]
SHARD_DIRS+=["project_ladder_ctx32k_full_fix%d"%i for i in range(11)]
full=json.load(open(os.path.join(BF,"bfcl_full_ids.json")))
all_ids=set(x for v in full.values() for x in v)
merged={}
for sd in SHARD_DIRS:
    root=os.path.join(BF,sd)
    pat=os.path.join(root,"result","mistral5-nano-FC","*","*.json")
    got=0
    for p in glob.glob(pat):
        rel=os.path.relpath(p, root)
        by_id=merged.setdefault(rel, {})
        n=0
        for line in open(p):
            line=line.strip()
            if not line: continue
            try: e=json.loads(line)
            except Exception: continue
            if "id" in e:
                by_id[e["id"]]=e
                n+=1
        got+=n
    print("%s: %d result entries" % (sd, got))
missing=set()
for rel, by_id in sorted(merged.items()):
    outp=os.path.join(FINAL, rel)
    os.makedirs(os.path.dirname(outp), exist_ok=True)
    with open(outp,"w") as f:
        for eid in sorted(by_id):
            f.write(json.dumps(by_id[eid], ensure_ascii=False)+"\n")
    cat=os.path.basename(rel).replace("BFCL_v4_","").replace("_result.json","")
    miss=set(full.get(cat, [])) - set(by_id)
    missing |= miss
    print("merged %s: %d entries (missing %d)" % (rel, len(by_id), len(miss)))
print("MISSING TOTAL:", len(missing), sorted(missing)[:20])
PY
cd "$FINAL"
echo "=== BFCL evaluate combined full set (ctx32k ladder) ==="
BFCL_PROJECT_ROOT="$FINAL" OPENAI_API_KEY=EMPTY OPENAI_BASE_URL=http://127.0.0.1:1/v1 \
    "$BF/venv/bin/bfcl" evaluate --model mistral5-nano-FC \
    --test-category irrelevance,multi_turn --result-dir result --partial-eval \
    > "$FINAL/eval.log" 2>&1 || true
tail -30 "$FINAL/eval.log"
echo "=== summary scores ==="
cat "$FINAL"/score/data_multi_turn.csv "$FINAL"/score/data_non_live.csv "$FINAL"/score/data_overall.csv 2>/dev/null || true
echo "=== score json summary ==="
$PY - <<'PY'
import json, glob, os
BF="/lus/home/CT10/cad18201/ccerisara/bfcl"
root=os.path.join(BF,"project_ladder_ctx32k_full")
for p in sorted(glob.glob(root+"/score/**/*_score.json", recursive=True)):
    lines=open(p).read().splitlines()
    first=json.loads(lines[0]) if lines else {}
    print(os.path.relpath(p,root), first, "failed_entries", len(lines)-1)
SHARD_DIRS=["project_ladder_ctx32k_full_shard%d"%s for s in list(range(6))+list(range(7,24))]
SHARD_DIRS+=["project_ladder_ctx32k_full_shard6%s"%L for L in "abcd"]
SHARD_DIRS+=["project_ladder_ctx32k_full_repair%d"%i for i in range(60)]
SHARD_DIRS+=["project_ladder_ctx32k_full_fix%d"%i for i in range(11)]
tot={"req":0,"prompt":0,"gen":0,"steps":0,"mism":0,"wall_s":0.0,"max_prompt":0,"max_gen":0,"eos":0,"tool_calls":0}
for sd in SHARD_DIRS:
    p=os.path.join(BF,sd,"ladder_requests.jsonl")
    if not os.path.exists(p): continue
    for l in open(p):
        r=json.loads(l)
        tot["req"]+=1
        tot["prompt"]+=r["prompt_tokens"]
        tot["gen"]+=r["gen_tokens"]
        tot["steps"]+=r["steps"]
        tot["mism"]+=int(r.get("mismatch_count") or 0)
        tot["wall_s"]+=r["wall_ms"]/1000.0
        tot["max_prompt"]=max(tot["max_prompt"], r["prompt_tokens"])
        tot["max_gen"]=max(tot["max_gen"], r["gen_tokens"])
        tot["tool_calls"]+=int(r.get("tool_calls") or 0)
        if r.get("stop_reason")=="eos": tot["eos"]+=1
tot["mismatch_rate"]=tot["mism"]/max(1,tot["steps"])
print("TRACE TOTALS:", json.dumps(tot, indent=1))
PY
echo "=== combine done ==="
