import json
import sys
from pathlib import Path

RAW = Path(__file__).resolve().parents[1] / "data" / "raw" / "project_release"


def schema(x, depth=0, max_depth=4):
    if depth > max_depth:
        return "..."
    if isinstance(x, dict):
        return {k: schema(v, depth + 1) for k, v in list(x.items())[:20]}
    if isinstance(x, list):
        return [f"list(len={len(x)})", schema(x[0], depth + 1) if x else None]
    if isinstance(x, str):
        return f"str(len={len(x)})"
    return type(x).__name__


for name in ["catalog.json", "train_gold.json", "test_queries.json"]:
    p = RAW / name
    with open(p, encoding="utf-8") as f:
        head = f.read(1)
    with open(p, encoding="utf-8") as f:
        if head == "[" or head == "{":
            try:
                data = json.load(f)
                kind = "json"
            except json.JSONDecodeError:
                f.seek(0)
                data = [json.loads(l) for l in f if l.strip()]
                kind = "jsonl"
        else:
            data = [json.loads(l) for l in f if l.strip()]
            kind = "jsonl"
    n = len(data)
    first = data[0] if isinstance(data, list) else next(iter(data.items()))
    print(f"=== {name} ({kind}) n={n}")
    print(json.dumps(schema(first), indent=1, ensure_ascii=False))

tax = (RAW / "category_taxonomy.txt").read_text(encoding="utf-8").splitlines()
print("=== category_taxonomy.txt lines:", len(tax))
print("\n".join(tax[:5]))
