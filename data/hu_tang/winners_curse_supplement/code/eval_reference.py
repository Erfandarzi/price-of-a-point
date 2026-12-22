"""Reference point requested in review: held-out (v2 gold) accuracy of a hand-written TREC instruction that defines
every label (Li & Roth 2002 taxonomy), compared with the one-sentence seed. Writes results/reference_instruction.json."""
import json
import os

import numpy as np

from llm import LLM
from selfimprove import Scorer
from tasks import TASKS, split_pool_v2

SEED = "Classify the question."
MANUAL = (
    "Classify the question by the type of answer it asks for. Output only the label. "
    "ABBR:abb abbreviation; ABBR:exp expansion of an abbreviation. "
    "ENTY: animal; body (organs, body parts); color; cremat (books, films, songs, inventions, creative works); "
    "currency; dismed (diseases, medicine); event; food; instru (musical instrument); lang (language); "
    "letter (letters like a-z); plant; product; religion; sport; substance (elements, materials); symbol; "
    "techmeth (techniques, methods); termeq (equivalent term); veh (vehicle); word (word with a special property); "
    "other (other entity). "
    "DESC:def definition; DESC:desc description; DESC:manner manner of an action (how); DESC:reason reason (why). "
    "HUM:ind individual person; HUM:gr group or organization; HUM:title title of a person; HUM:desc description "
    "of a person. "
    "LOC:city; LOC:country; LOC:state; LOC:mount (mountain); LOC:other (other location). "
    "NUM:code (postcodes, phone codes); count; date; dist (distance); money (price); ord (rank); period (duration); "
    "perc (percentage); speed; temp (temperature); volsize (size, area, volume); weight; other (other number).")

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    task = TASKS["trec"]()
    gold, _ = split_pool_v2(task, 600)
    out = {"manual_words": len(MANUAL.split())}
    for tag, url, model in [("qwen2.5-1.5b-vllm", "http://localhost:18000", "Qwen/Qwen2.5-1.5B-Instruct"),
                            ("qwen2.5-7b-vllm", "http://localhost:18001", "Qwen/Qwen2.5-7B-Instruct")]:
        sc = Scorer(task, LLM(url, tag, concurrency=32, model_name=model))
        s, m = sc.score([SEED, MANUAL], gold)
        out[model] = dict(seed=float(s.mean()), manual=float(m.mean()))
        print(model, out[model], flush=True)
    json.dump(out, open(os.path.join(HERE, "..", "results", "reference_instruction.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
