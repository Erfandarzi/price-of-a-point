"""Download and normalize task pools into data/<task>.jsonl.

Each record: {"id": str, "question": str, "answer": str, ...task-specific fields}.
Pools merge the public train/test splits: the experiments draw their own disjoint
selection sets and gold sets from the pool (see sampling in selfimprove.py).
"""
import json
import os
import re

from datasets import load_dataset

OUT = os.path.join(os.path.dirname(__file__), "..", "data")
os.makedirs(OUT, exist_ok=True)


def dump(name, rows):
    path = os.path.join(OUT, f"{name}.jsonl")
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(name, len(rows), "->", path)


def gsm8k():
    rows = []
    for split in ["train", "test"]:
        ds = load_dataset("openai/gsm8k", "main", split=split)
        for i, ex in enumerate(ds):
            ans = ex["answer"].split("####")[-1].strip().replace(",", "")
            rows.append({"id": f"gsm8k-{split}-{i}", "question": ex["question"], "answer": ans})
    dump("gsm8k", rows)


def banking77():
    rows = []
    for split in ["train", "test"]:
        ds = load_dataset("PolyAI/banking77", split=split, revision="refs/convert/parquet")
        names = ds.features["label"].names
        for i, ex in enumerate(ds):
            rows.append({"id": f"b77-{split}-{i}", "question": ex["text"], "answer": names[ex["label"]]})
    dump("banking77", rows)
    with open(os.path.join(OUT, "banking77_labels.json"), "w") as f:
        json.dump(names, f)


def arc():
    rows = []
    for cfg in ["ARC-Challenge", "ARC-Easy"]:
        for split in ["train", "validation", "test"]:
            ds = load_dataset("allenai/ai2_arc", cfg, split=split)
            for ex in ds:
                labels = ex["choices"]["label"]
                if labels != ["A", "B", "C", "D"]:
                    continue  # keep the uniform 4-way A-D items
                opts = "\n".join(f"{l}. {t}" for l, t in zip(labels, ex["choices"]["text"]))
                rows.append({"id": f"{cfg}-{ex['id']}", "question": f"{ex['question']}\n{opts}",
                             "answer": ex["answerKey"], "subset": cfg})
    dump("arc", rows)


def trec():
    rows = []
    ds_all = []
    for split in ["train", "test"]:
        ds = load_dataset("CogComp/trec", split=split, revision="refs/convert/parquet")
        ds_all.append((split, ds))
    names = ds_all[0][1].features["fine_label"].names
    for split, ds in ds_all:
        for i, ex in enumerate(ds):
            rows.append({"id": f"trec-{split}-{i}", "question": ex["text"], "answer": names[ex["fine_label"]]})
    dump("trec", rows)
    with open(os.path.join(OUT, "trec_labels.json"), "w") as f:
        json.dump(names, f)


if __name__ == "__main__":
    for fn in [gsm8k, banking77, arc, trec]:
        try:
            fn()
        except Exception as e:  # keep going; report failures
            print("FAILED", fn.__name__, repr(e)[:300])
