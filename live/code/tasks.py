"""Task definitions: fixed user templates, parsers, scorers, and seed artifacts.

The *artifact* is the evolvable natural-language instruction placed in the system
prompt. Everything in the user template is fixed across the run, so all measured
differences between candidates come from the artifact.
"""
import json
import os
import random
import re

DATA = os.path.join(os.path.dirname(__file__), "..", "data")


def load_pool(name):
    with open(os.path.join(DATA, f"{name}.jsonl"), encoding="utf-8") as f:
        return [json.loads(l) for l in f]


_num_re = re.compile(r"-?\d[\d,]*\.?\d*")


def _norm_num(s):
    s = s.replace(",", "").rstrip(".")
    try:
        v = float(s)
    except ValueError:
        return None
    return v


def _norm_label(s):
    return re.sub(r"[^a-z0-9:]+", "", s.lower())


class Task:
    name = ""
    max_tokens = 256
    seed_artifact = ""

    def __init__(self):
        self.pool = load_pool(self.name)

    def user(self, ex):
        raise NotImplementedError

    def parse(self, out):
        raise NotImplementedError

    def score(self, ex, out):
        pred = self.parse(out)
        return int(pred is not None and self.match(pred, ex["answer"]))

    def match(self, pred, gold):
        return pred == gold

    def describe(self):
        """Short fixed task description shown to the proposer."""
        return ""


class GSM8K(Task):
    name = "gsm8k"
    max_tokens = 320
    seed_artifact = "Answer the question."

    def user(self, ex):
        return f"Question: {ex['question']}"

    def parse(self, out):
        m = re.findall(r"####\s*(-?[\d,]*\.?\d+)", out)
        if not m:
            m = re.findall(r"answer is[^\d-]*(-?[\d,]*\.?\d+)", out, flags=re.I)
        if not m:
            m = _num_re.findall(out)
        if not m:
            return None
        return _norm_num(m[-1])

    def match(self, pred, gold):
        g = _norm_num(gold)
        return g is not None and abs(pred - g) < 1e-6

    def describe(self):
        return ("Grade-school math word problems. The final numeric answer is extracted from the "
                "response (a number after '####' if present, otherwise the last number in the response) "
                "and compared to the reference.")


class ARC(Task):
    name = "arc"
    max_tokens = 256
    seed_artifact = "Answer the question."

    def user(self, ex):
        return f"{ex['question']}"

    def parse(self, out):
        m = re.findall(r"[Aa]nswer\s*(?:is|:)?\s*\(?([ABCD])\b", out)
        if not m:
            m = re.findall(r"\b([ABCD])\b", out)
        return m[-1] if m else None

    def describe(self):
        return ("Grade-school science multiple-choice questions with options A-D. The answer letter is "
                "extracted from the response ('Answer: X' if present, otherwise the last standalone "
                "capital letter A-D) and compared to the reference.")


class _LabelTask(Task):
    labels_file = ""
    max_tokens = 48

    def __init__(self):
        super().__init__()
        with open(os.path.join(DATA, self.labels_file)) as f:
            self.labels = json.load(f)
        self._norm = {_norm_label(l): l for l in self.labels}
        # longest labels first so 'card_payment_fee_charged' wins over 'card_payment'
        self._by_len = sorted(self.labels, key=len, reverse=True)

    def parse(self, out):
        text = out.strip()
        first = _norm_label(text.splitlines()[0]) if text else ""
        if first in self._norm:
            return self._norm[first]
        low = text.lower()
        best, pos = None, -1
        for l in self._by_len:
            i = low.rfind(l.lower())
            if i > pos:
                best, pos = l, i
        return best


class Banking77(_LabelTask):
    name = "banking77"
    labels_file = "banking77_labels.json"
    seed_artifact = "Classify the customer message."

    def user(self, ex):
        return ("Possible intents: " + ", ".join(self.labels) +
                f"\n\nCustomer message: {ex['question']}\nIntent:")

    def describe(self):
        return ("Classify an online-banking customer message into one of 77 intent labels (the label list "
                "is given in the input). The first line of the response is matched against the label set; "
                "otherwise the last label mentioned anywhere in the response is used.")


class TREC(_LabelTask):
    name = "trec"
    labels_file = "trec_labels.json"
    seed_artifact = "Classify the question."

    def user(self, ex):
        return ("Possible labels: " + ", ".join(self.labels) +
                f"\n\nQuestion: {ex['question']}\nLabel:")

    def describe(self):
        return ("Classify a question by the type of answer it seeks into one of 50 fine-grained TREC labels "
                "of the form COARSE:fine (the label list is given in the input). The first line of the "
                "response is matched against the label set; otherwise the last label mentioned is used.")


TASKS = {"gsm8k": GSM8K, "arc": ARC, "banking77": Banking77, "trec": TREC}


def split_pool(task, n_gold, seed=0):
    """Deterministically split a pool into (gold, remainder). Gold is never used for selection."""
    idx = list(range(len(task.pool)))
    random.Random(1234 + seed).shuffle(idx)
    gold = [task.pool[i] for i in idx[:n_gold]]
    rest = [task.pool[i] for i in idx[n_gold:]]
    return gold, rest


def split_pool_v2(task, n_gold=600, old_n_gold=600, seed=2027):
    """Fresh gold set for the pre-registered v2 experiments: 600 items drawn from the pool *after removing*
    the v1 gold set; the remainder (also excluding v1 gold) is the pool for selection and feedback sets."""
    old_gold, rest = split_pool(task, old_n_gold)
    idx = list(range(len(rest)))
    random.Random(seed).shuffle(idx)
    gold = [rest[i] for i in idx[:n_gold]]
    rest2 = [rest[i] for i in idx[n_gold:]]
    return gold, rest2
