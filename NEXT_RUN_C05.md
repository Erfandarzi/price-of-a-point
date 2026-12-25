# Next run: reading and counting on DROP (C05)

Give this text to Claude on the machine with the GPU cluster. It uses the code of C04 with other questions. Both can run at the same time.

Stage C05 for Version Routing, 25 December 2026, written before any of these loops. Question: does routing over all versions also beat one winner on a single, well-known benchmark that nobody put together for this purpose? DROP asks questions about paragraphs. Some need counting, some arithmetic, some the right words from the text, and a word classifier cannot answer them. DROP was chosen for its size and simple grading, before any model answered a question. There is no pilot, and no other benchmark was tried.

1. Save this text with its SHA256 and the time before the first loop. If something here does not fit the code or the data, stop and tell the user. Do not guess.

2. Model, editor, decoding, loops, versions and order of the work are those of NEXT_RUN_C04.md, second version, points 2 and 5 to 7, with these differences: the seeds of the 30 loops are 301 to 330, the task description for the editor is "Answer questions about a paragraph.", and the test has 3,000 questions instead of 1,260.

3. Questions: the training file of DROP, https://s3-us-west-2.amazonaws.com/allennlp/datasets/drop/drop_dataset.zip with the SHA256 39d2278a29fd729de301b111a45f434c24834f40df8f4ff116d864589e3249d6. Run the code at the end of this text on drop_dataset_train.json. It takes one question from each of 4,240 different paragraphs, 640 for search, 600 for calibration and 3,000 for the test, and prints a table that must have the SHA256 17f75ad07235ef3d2b294156d7bc926164d84824a97088a53d0ccdcb0bb2a4a6. If it does not, stop.

4. Answers. The original instruction is "Answer the question." and is the system message. The user message is the paragraph, an empty line, the question, an empty line, and "End with a line that says Answer: followed by the final answer only, a number or words from the text." This line is never edited. Greedy decoding, at most 1,024 new tokens. The answer is what follows the last "Answer:". If the target is a number, compare the first number in the answer with it, without thousands separators. Otherwise compare the words after removing punctuation, the articles a, an and the, and repeated spaces, ignoring case. An answer that reaches 1,024 tokens without "Answer:" is wrong.

5. The analysis is fixed and runs on the writer's side, with the script of C04, SHA256 c0d494965ec04e115d16d5a5dabb12069fa943da93c5ed2f0f83488ea4dc6a2d. The router reads the question only, not the paragraph. Planned tests, with 97.5% intervals over questions within the kinds of the column task:
   - Routing over all versions beats one winner.
   - Routing over all versions beats routing over the shipped versions.
   - Also reported, whatever they show: the same policies as in C04 and all results by kind of question.
   - Expectation: open. A gain needs edits that help counting and hurt reading, or the other way round.

6. Report everything, whatever comes out. No loop, version or question is added, dropped or repeated because of its result. If a job fails, say so and run it again with the same seed.

7. Upload one ZIP with SHA256SUMS.txt to the same private, login-protected Vercel project as before, not to GitHub, with the files and columns of C04 under the same names, c04-questions.csv and so on, in a folder c05. The questions file has only the calibration and test questions, without the paragraphs.

Size: 30 loops need 193,920 answers, and each version 3,600 more, for example 360,000 for 100 versions. Most answers should be short. The time is a guess: 3 to 7 H100 hours. Time the first loop. If the whole run would need more than 10 H100 hours, stop and tell the user.

```python
import csv, hashlib, json, random, re, sys
sha = lambda s: hashlib.sha256(s.encode()).hexdigest()
def kind(q, a):
    q = q.lower()
    if not a["number"]: return "who" if q.startswith("who") else "which" if q.startswith("which") else "other words"
    if re.search(r"\b(more|fewer|less|longer|shorter|difference|after|between|combined|total)\b", q): return "arithmetic"
    return "yards" if "yard" in q else "count" if q.startswith("how many") else "other number"
rows, seen = [], set()
for p in json.load(open(sys.argv[1])).values():
    text = " ".join(p["passage"].split()); Q = []
    for x in p["qa_pairs"]:
        a = x["answer"]; target = a["number"] or (a["spans"][0] if len(a["spans"]) == 1 else "")
        if target.strip() and x["question"].strip(): Q.append((sha(x["query_id"]), x["query_id"], kind(x["question"], a), " ".join(x["question"].split()), target.strip()))
    if Q and text not in seen: seen.add(text); rows.append(min(Q) + (text,))
rows.sort(); rows = rows[:4240]; random.Random(20261226).shuffle(rows)
w = csv.writer(sys.stdout, lineterminator="\n"); w.writerow("id set task question answer passage".split())
for i, (_, n, t, q, a, text) in enumerate(rows): w.writerow([n, "search" if i < 640 else "calibration" if i < 1240 else "test", t, q, a, text])
```
