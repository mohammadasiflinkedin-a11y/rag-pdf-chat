import re, sys, unicodedata
name, phrase = sys.argv[1], sys.argv[2]
raw = unicodedata.normalize("NFKC", open(f"eval_docs/{name}.txt", encoding="utf-8").read())
parts = re.split(r"\n=== PDF PAGE (\d+) ===\n", raw)
pat = re.compile(r"\s*".join(re.escape(w) for w in phrase.split()), re.I)
hits = 0
for i in range(1, len(parts), 2):
    t = re.sub(r"\s+", " ", parts[i + 1])
    m = pat.search(t)
    if m:
        hits += 1
        print(f"PDF p{int(parts[i])}: ...{t[max(0, m.start()-60): m.end()+80]}...")
print(f"{hits} page(s) match")
