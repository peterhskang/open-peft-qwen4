"""생성 결과를 판별기로 집계한다. python scripts/eval/report.py a.jsonl [b.jsonl ...]"""
import collections, json, math, sys
from detect import detect


def wilson(k, n, z=1.96):
    if not n:
        return 0, 0
    c, d = k / n + z * z / (2 * n), 1 + z * z / n
    h = z * math.sqrt(k / n * (1 - k / n) / n + z * z / (4 * n * n))
    return max(0, (c - h) / d), (c + h) / d


for path in sys.argv[1:]:
    rows = [json.loads(l) for l in open(path)]
    by, n, hard, latin, ex = collections.defaultdict(lambda: [0, 0, 0]), 0, 0, 0, []
    empty = sum(not r["answer"].strip() for r in rows)
    for r in rows:
        if r.get("allow_foreign") or not r["answer"].strip():
            continue
        d = detect(r["answer"]); n += 1
        b = by[r["category"]]; b[0] += 1
        hard += bool(d["hard"]); latin += bool(d["latin"])
        b[1] += bool(d["hard"]); b[2] += bool(d["latin"])
        if d["hard"] or d["latin"]:
            ex.append((r["id"], r["seed"], d["hard"][:4], d["latin"][:4]))
    lo, hi = wilson(hard, n)
    print(f"\n# {path}\n답변 {n}, 빈 답변 {empty}, 잘림 {sum(r['truncated'] for r in rows)}")
    print(f"외국 문자 혼입 {hard}/{n} = {hard/max(n,1):.1%} (95% CI {lo:.1%}~{hi:.1%}, 같은 프롬프트 반복은 독립이 아니므로 참고용)")
    print(f"영문 후보 {latin}/{n} = {latin/max(n,1):.1%} (검수 필요)")
    for k, (m, h, l) in sorted(by.items()):
        print(f"  {k:10s} n={m:3d} 외국문자={h:3d} 영문후보={l:3d}")
    for e in ex[:40]:
        print("  ", *e)
