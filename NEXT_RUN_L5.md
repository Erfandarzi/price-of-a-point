# Next run: a model that learns from its own kept answers (L5)

Give this text to Claude on the machine with the GPU cluster.

This is the second version of the plan (24 December, 21:26). It asks for more programs and more records. The rules, the tests and the script are the same. If the run has already started with the first version, finish it with that one.

Stage L5 for paper 5 (Verdict Memory), 24 December 2026, written before any of these programs. Question: when every new model is trained on the answers that its own system has kept, does it pay to keep verdicts instead of scores? Prompts, sampling, sandbox, checks, adapter and optimizer stay exactly as in G5 and R5. Nothing is tuned, and no teacher is used.

1. Save this text with its SHA256 and the time before the first program is written. If something here does not fit the code or the data, stop and tell the user. Do not guess.

2. Problems. Make 512 training problems and 512 held-out problems with the generators of R5 (integer lists) and G5 (events and words). Each set has 256 problems on integer lists, 128 on events and 128 on words, with equal numbers for 2, 3, 4 and 5 steps. Every problem has 24 checkable and 64 hidden inputs. No two problems behave alike on the audit inputs, and none behaves like a problem of an earlier panel.

3. One run has seven rounds, 0 to 6, and starts with Qwen2.5-7B-Instruct in the revision of G5. In every round the current model writes eight programs for each training problem and four for each held-out problem. In rounds 0 and 6 it writes sixteen instead of four for each held-out problem, because the planned tests compare these two rounds. The sampling seed depends on the run, the round and the problem, never on the rule. Then the rule buys at most two checks for each training problem and stores one answer. Then the model is trained, and the next round begins. Held-out problems are never checked and never used for training.

4. Six rules. All ask the ordinary balanced questions of the policy `balanced` in R5, and break ties between programs in the same way. Only programs that finish all 24 checkable inputs take part.
   - `none`: the verdicts are deleted after every round. The stored answer is the winner of this round.
   - `score_new`: the verdicts stay. The winner of this round replaces the stored answer if it has no more contradictions.
   - `score_old`: the same, but only if it has fewer contradictions.
   - `memory`: the policy `balanced` of R5. The stored answer takes part in the questions and is replaced only when a verdict refutes it.
   - `memory_deleted`: as `memory`, but the verdicts are deleted after every round.
   - `frozen`: as `memory`, but the model is never trained.

5. Training, after rounds 0 to 5. The training set is every stored answer with at least one confirming verdict and no contradicting verdict on its record. A confirming verdict is a yes on an output that this answer gives. A no on another output does not count. When a rule deletes its verdicts after every round, its record holds the verdicts of this round only. Every update has 24 steps of 8 answers. Go through the set in random order, and again in a new order when it is used up. The adapter and the optimizer continue from the round before, with the learning rates of G5 (four warm-up steps to 0.00025, then constant).

6. Five runs, seeds 9173, 10391, 11587, 12853 and 14071. The six rules of a seed share round 0. The five trained rules also share the first update and the programs of round 1, because until then they have stored the same answers. Make these parts once for each seed and copy them. From then on every rule has its own model.

7. The analysis is fixed and runs on the writer's side. The script has the SHA256 6007e4faf97f652b759ce031b2cc8bea20ff3f83bd73735671c1cb86b704bef2. Planned tests, with 99% intervals over problems and at least four of five runs positive:
   - Training problems solved after the last round: `memory` beats `score_new`, `memory` beats `score_old`, and `memory` beats `memory_deleted`.
   - Held-out problems: the last model of `memory` writes more right programs than the first model, and more than the last model of `none`.
   - Predictions of the theorems, without exception: `memory`, `memory_deleted` and `frozen` never give up an answer that is right on all 24 checkable inputs, and no problem costs `memory` or `frozen` more checks than the number of different behaviours seen so far minus one.

8. Do not compare rules before all tables are saved. Report everything, whatever comes out. No rule, round or seed is added, dropped or repeated because of its result. If a job fails, say so and run it again with the same seed.

9. Upload one ZIP with SHA256SUMS.txt to the same private, login-protected Vercel project as before, not to GitHub.
   - l5-answers.csv, one row for every rule, seed, round and training problem, copied rounds included: rule, seed, round, id, domain, steps, offered (1 if a program of this round is right on all 24 checkable inputs), right (1 if the stored answer is), solved (1 if the stored answer passes all 64 hidden inputs), checks (bought in this round), confirmed (yes verdicts on outputs of the stored answer on the record), refuted (1 if a verdict contradicts it), distinct (different behaviours seen so far), used (how often the answer was used in the update after this round). Without a stored answer, right, solved, confirmed, refuted and used are 0.
   - l5-heldout.csv, one row for every rule, seed, round and held-out problem: rule, seed, round, id, domain, steps, programs, passed (programs that pass all 64 hidden inputs).
   - l5-problems, l5-programs (for every program of both problem sets its text, its outputs on the 24 inputs, and whether it passes all 64 hidden inputs), l5-verdicts (every verdict bought), l5-training (the answers of every step), l5-costs and l5-jobs (with the hash of every adapter).
   - Keep all 130 adapters on the cluster, so that the models can be asked other problems later.

Size: about 1,230,000 short programs and 130 small updates. At the speed of G5 this is about 7 H100 hours, or about 25 minutes if the runs go side by side after the shared rounds. Running the programs in the sandbox takes about 40 to 70 CPU hours, spread over many cores. The hidden inputs can wait until the last round is done, because no rule and no update uses them.
