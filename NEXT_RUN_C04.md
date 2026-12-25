# Next run: one stream of ten different reasoning tasks (C04)

Give this text to Claude on the machine with the GPU cluster.

This is the second version of the plan, 25 December 2026, written the same day and before any of these loops. Only point 8 has changed: the planned tests use the router of the paper without the guard, because with 600 calibration questions the guard would turn down true gains of up to about five points.

Stage C04 for Version Routing. Question: when a strong model improves one instruction for a mix of different skills, does routing over all versions beat shipping one winner? In C02 routing was level with one winner on two single tasks with this model. Here the questions need different skills, many of them have no fixed set of answers that a word classifier could learn, and answers have room to finish.

1. Save this text with its SHA256 and the time before the first loop. If something here does not fit the code or the data, stop and tell the user. Do not guess.

2. Model: mistralai/Ministral-3-14B-Instruct-2512 at the revision of C01, as solver and as editor. Same software, precision and prompts for the editor as in C01.

3. Questions: BIG-Bench Hard, github.com/suzgunmirac/BIG-Bench-Hard at commit 9ee07bd481feebf959a6b59d61ea57bdcf30964d, folder bbh, 250 questions from each of ten tasks: boolean_expressions, date_understanding, dyck_languages, geometric_shapes, logical_deduction_five_objects, navigate, object_counting, temporal_sequences, tracking_shuffled_objects_five_objects and word_sorting. In each task sort the questions by the SHA256 of their text. The first 64 are for search, the next 60 for calibration, the last 126 for the test. This gives 640, 600 and 1,260 questions. Then shuffle each of the three sets with Python Random(20261225).

4. Answers. The original instruction is "Answer the question." and is the system message. The user message is the question and, after an empty line, "End with a line that says Answer: followed by the final answer only." This line belongs to the question and is never edited. Greedy decoding, at most 1,024 new tokens. The answer is what follows the last "Answer:". An answer is right if it equals the target after removing surrounding spaces, a final full stop and markdown stars, ignoring case and repeated spaces. For options, the letter counts, with or without brackets. For dyck_languages ignore all spaces. For word_sorting treat commas as spaces. An answer that reaches 1,024 tokens without "Answer:" is wrong. Report how often that happens for each version.

5. Search: 30 loops, seeds 201 to 230. Each draws 64 of the 640 search questions with its seed and runs 25 rounds by the rules of C01: four new instructions a round, each at most 180 words, written from up to four current mistakes, all scored on the same 64 questions, the best one kept only if it is strictly better. The editor sees the whole questions and the final answers, not the names of the tasks. Its task description is "Answer questions of several different kinds." A loop never sees calibration or test questions.

6. Versions: the original and every kept instruction, in the order of loops and rounds, without exact copies. Version 0 is the original. An instruction is shipped if a loop held it at its end. There is no floor on the number of versions and there are no extra loops. If there are 64 or fewer, say so.

7. Save the list of versions with its SHA256. Then score every version on the 600 calibration questions, save the table with its SHA256, and only then on the 1,260 test questions. Do not compare any policies on the cluster.

8. The analysis is fixed and runs on the writer's side. The script has the SHA256 c0d494965ec04e115d16d5a5dabb12069fa943da93c5ed2f0f83488ea4dc6a2d. The router is the one of the paper, fitted on the calibration questions only. Planned tests, with 97.5% intervals over questions within tasks:
   - Routing over all versions beats one winner.
   - Routing over all versions beats routing over the shipped versions.
   - Also reported, whatever they show: the original, routing with a guard (route only if the cross-validated gain over one winner is larger than two standard errors), a word classifier, the best single version chosen on the test questions, the best version for each task when the task is known, and all results by task.
   - Expectation: a gain if edits help one task and hurt another. It fails if one instruction serves all tasks, or if the original is already as good as the edits. The mix of tasks makes routing easier than a single task does, and the paper will say so.

9. Report everything, whatever comes out. No loop, version, task or question is added, dropped or repeated because of its result. If a job fails, say so and run it again with the same seed.

10. Upload one ZIP with SHA256SUMS.txt to the same private, login-protected Vercel project as before, not to GitHub.
   - c04-questions.csv: id, set (calibration or test), task, question, answer. The search questions go into a file of their own, c04-search.csv.
   - c04-versions.csv: version (0, 1, 2, ...), original (1 or 0), shipped (1 or 0), seed, round, search_hits, text.
   - c04-checks.csv, one row for every version and every calibration and test question: id, version, right (1 or 0), tokens, truncated (1 or 0).
   - c04-rounds.csv: every proposal of every loop with its score, kept or not. c04-answers.jsonl.gz: the full answers. c04-costs.csv and c04-jobs.csv.

Size: 30 loops need 193,920 answers and about 3,000 proposals. Each version then needs 1,860 answers, for example 186,000 for 100 versions. How long the answers get is not known, so the time is a guess: 3 to 6 H100 hours. Time the first loop. If the whole run would need more than 10 H100 hours, stop and tell the user.
