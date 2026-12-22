"""원본(BF16)에서 필요한 텐서만 HTTP Range로 받아 safetensors 하나로 저장한다. 표준 라이브러리와 curl만 쓴다.

  python scripts/mac/download_tensors.py lora work/models/qwen4-bf16-lora.safetensors [--rate 4M] [--dry-run]
  python scripts/mac/download_tensors.py mtp  work/models/qwen4-bf16-mtp.safetensors

lora: 한글 교정 LoRA가 바꾸는 층(attention, linear attention, lm_head). mtp: 추측 디코딩용 MTP 모듈.
한 연결로 순서대로 받고 속도를 제한한다. 끊기면 재시도하고, 다시 실행하면 .part 크기부터 이어받는다.
"""
import argparse, json, os, re, struct, subprocess, sys, time

REPO = "https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve"
SETS = {"lora": r"layers\.\d+\.(linear_attn\.(in_proj_\w+|out_proj)|self_attn\.[qkvo]_proj)\.weight$|lm_head\.weight$", "mtp": r"(^|\.)mtp\."}
CHUNK = 64 << 20
p = argparse.ArgumentParser()
p.add_argument("set", choices=SETS); p.add_argument("out"); p.add_argument("--rate", default="4M"); p.add_argument("--dry-run", action="store_true")
p.add_argument("--rev", default="main", help="시작할 때 커밋으로 고정해 .json에 기록한다")
a = p.parse_args()


def curl(url, *opt, tries=60):
    for i in range(tries):
        r = subprocess.run(["curl", "-fsSL", "--limit-rate", a.rate, "--connect-timeout", "20", "--speed-limit", "1000", "--speed-time", "60", *opt, url], capture_output=True)
        if r.returncode == 0:
            return r.stdout
        print(f"재시도 {i + 1}: curl {r.returncode} {r.stderr.decode()[:120].strip()}", flush=True)
        time.sleep(min(60, 5 * (i + 1)))
    sys.exit("다운로드 실패. 다시 실행하면 이어받는다")


if os.path.exists(a.out):
    sys.exit(f"이미 있음: {a.out}")
plan, part = a.out + ".json", a.out + ".part"
if os.path.exists(plan):
    P = json.load(open(plan))
else:
    rev = json.loads(curl(f"https://huggingface.co/api/models/Qwen/Qwen4-35B-A3B/revision/{a.rev}"))["sha"]
    wm = json.loads(curl(f"{REPO}/{rev}/model.safetensors.index.json"))["weight_map"]
    want = {k: f for k, f in wm.items() if re.search(SETS[a.set], k) and (a.set == "mtp" or "mtp." not in k)}
    items = []
    for f in sorted(set(want.values())):
        n = struct.unpack("<Q", curl(f"{REPO}/{rev}/{f}", "-r", "0-7"))[0]
        h = json.loads(curl(f"{REPO}/{rev}/{f}", "-r", f"8-{7 + n}"))
        for k, v in h.items():
            if want.get(k) == f:
                s, e = v["data_offsets"]
                items.append(dict(name=k, file=f, start=8 + n + s, size=e - s, dtype=v["dtype"], shape=v["shape"]))
    items.sort(key=lambda x: (x["file"], x["start"]))
    P = {"rev": rev, "items": items}
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(P, open(plan, "w"), indent=1)
total = sum(x["size"] for x in P["items"])
print(f"{len(P['items'])}개 텐서, {total / 1e9:.2f} GB, revision {P['rev']}", flush=True)
if a.dry_run:
    sys.exit()
head, off = {}, 0
for x in P["items"]:
    head[x["name"]] = {"dtype": x["dtype"], "shape": x["shape"], "data_offsets": [off, off + x["size"]]}
    off += x["size"]
hb = json.dumps(head).encode(); hb += b" " * (-len(hb) % 8); hb = struct.pack("<Q", len(hb)) + hb
with open(part, "ab") as f:
    if f.tell() < len(hb):
        f.truncate(0); f.write(hb); f.flush()
    pos, base, t0, d0 = f.tell(), len(hb), time.time(), f.tell()
    for x in P["items"]:
        while pos < base + x["size"]:
            s = pos - base; n = min(CHUNK, x["size"] - s)
            b = curl(f"{REPO}/{P['rev']}/{x['file']}", "-r", f"{x['start'] + s}-{x['start'] + s + n - 1}")
            if len(b) != n:
                print("크기 불일치, 다시 받음", x["name"], len(b), n, flush=True); continue
            f.write(b); f.flush(); pos += n
            print(f"{(pos - len(hb)) / 1e9:.2f}/{total / 1e9:.2f} GB, {(pos - d0) / 1e6 / (time.time() - t0):.1f} MB/s {x['name']}", flush=True)
        base += x["size"]
assert os.path.getsize(part) == len(hb) + total
os.replace(part, a.out)
print("ALL DONE", a.out)
