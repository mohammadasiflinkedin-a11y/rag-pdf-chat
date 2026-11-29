import csv, hashlib, pathlib, sys, urllib.request

out = pathlib.Path("eval_docs")
out.mkdir(exist_ok=True)
bad = False

for row in csv.DictReader(open("docs.csv", encoding="utf-8")):
    path = out / row["doc"]
    if not path.exists():
        print("downloading", row["doc"], "...")
        req = urllib.request.Request(row["url"], headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=60) as r:
            path.write_bytes(r.read())
        print("downloaded", row["doc"])
    
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    want = row["sha256"].strip()
    if not want:
        print(row["doc"], "sha256 not set yet:", digest)
    elif digest != want:
        print("MISMATCH", row["doc"], "expected", want, "got", digest)
        bad = True
    else:
        print("ok", row["doc"])

sys.exit(1 if bad else 0)
