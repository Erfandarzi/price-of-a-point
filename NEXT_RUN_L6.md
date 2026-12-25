# Next run: what the next model learns from (L6)

Give this text to Claude on the machine with the GPU cluster.

Stage L6 for paper 5 (Verdict Memory), 25 December 2026, written before any of these programs. Question: a record of verdicts judges new programs without a new check. Does it also give the next model more to learn from? In L5 every rule trained its model on the answers it had stored, and stored answers are often the same from round to round. Here the model can also learn from new programs that the record confirms. Model, prompts, sampling, sandbox, adapter, optimizer and learning rates stay exactly as in L5. Nothing is tuned, and no teacher is used.

1. Save this text with its SHA256 and the time before the first program is written. If something here does not fit the code or the data, stop and tell the user. Do not guess.

2. Problems. Make two new panels, `a` and `b`, each like the panel of L5: 512 training problems and 512 held-out problems, the same numbers for every domain and number of steps, 24 checkable and 64 hidden inputs. No two problems of both panels together behave alike on the audit inputs, and none behaves like a problem of L5 or of an earlier panel. The ids name the panel, so that no id appears twice.

3. A run is one seed on one panel: 15319, 16381, 17519, 18637 and 19751 on `a`, and 20887, 21991, 23117, 24223 and 25357 on `b`. It has the rounds 0 to 6 of L5, with eight programs for each training problem and four for each held-out problem, sixteen instead of four in rounds 0 and 6. Held-out problems are never checked and never used for training.

4. Checks. In every round a rule visits the training problems in a random order that depends on the seed and the round, not on the rule. A behaviour is live if no verdict on the record contradicts it. While two or more behaviours are live, the rule asks the balanced questions of L5. If exactly one is live and the record holds no yes, it asks one more question: is the output of this behaviour on the first input right? A problem gets at most two checks in a round, and a rule at most 512 in a round for all problems together. Once these are spent, the remaining problems get no check in this round, and the rule decides with what its record says.

5. Five rules. Which programs take part in the questions, how a winner is chosen and how ties between programs are broken stays as in L5.
   - `none_fresh`: `none` of L5. The verdicts are deleted after every round, and the stored answer is the winner of this round.
   - `none_full`: the same, but without the limit of 512, so that every problem can get its two checks.
   - `score_new` and `memory`: as in L5.
   - `memory_fresh`: as `memory`, but its model is trained on new programs (point 6).

6. Training, after rounds 0 to 5. A record confirms a program if no verdict contradicts it and at least one verdict says yes to an output that it gives.
   - `score_new` and `memory` use every stored answer that their record confirms, as in L5.
   - `none_fresh`, `none_full` and `memory_fresh` use new programs. For each problem, take the programs of the round just finished that the record confirms: first those that behave like the stored answer on the 24 inputs, then the others, each in the order in which they were written. The first one whose text this rule has not been trained on in this run joins the set. If there is none, the problem is left out of this update, and its stored answer stays in the store.
   - Every update has 48 steps of 8 answers, twice as many as in L5, because the sets are larger. Go through the set in random order, and again in a new order when it is used up. The random numbers depend on the seed and the round, not on the rule.

7. Shared parts. The five rules of a run share the programs of round 0. The four rules with the limit of 512 also share the checks of round 0, the first update and the programs of round 1, because until then they hold the same answers and choose the same training set. Make these parts once and copy them. If the first training sets of the four rules are not equal, stop and tell the user.

8. The analysis is fixed and runs on the writer's side. The script has the SHA256 80586d9b31156b84773b691f4d225dc1fa78d706c617f2e82844ba141ede36c9. Planned tests, with 99% intervals over runs and problems and a gain on each of the two panels:
   - Held-out problems: the last model of `memory_fresh` writes more right programs than the last model of `none_fresh`, and more than the last model of `memory`.
   - Training problems solved after the last round: `memory_fresh` beats `none_full`, which may buy far more checks.
   - Working answers lost, that is, problems solved after one round and not after the next, over all rounds: `memory_fresh` loses fewer than `score_new`.
   - Predictions of the theorems, without exception: `memory` and `memory_fresh` never give up an answer that is right on all 24 checkable inputs, and up to every round no problem has cost them more checks than the number of different behaviours seen so far.

9. Do not compare rules before all tables are saved. Report everything, whatever comes out. No rule, round, seed or panel is added, dropped or repeated because of its result. If a job fails, say so and run it again with the same seed.

10. Upload one ZIP with SHA256SUMS.txt to the same private, login-protected Vercel project as before, not to GitHub.
   - l6-answers.csv, one row for every rule, run, round and training problem, copied rounds included (179,200 rows): rule, panel, seed, round, id, domain, steps, offered, right, solved, checks, confirmed, refuted, distinct (all as in L5), used (how often the update after this round used an answer to this problem) and, for that answer: used_round and used_index (round and number of the program), used_yes (yes verdicts on the record for its outputs), used_no (1 if a verdict contradicts it), used_before (1 if this rule was trained on the same text after an earlier round) and used_solved (1 if it passes all 64 hidden inputs). Without a training answer, used_round and used_index are -1 and the others 0.
   - l6-heldout.csv, one row for every rule, run, round and held-out problem (179,200 rows): rule, panel, seed, round, id, domain, steps, programs, passed (programs that pass all 64 hidden inputs).
   - l6-problems, l6-programs, l6-verdicts, l6-selections, l6-training, l6-costs and l6-jobs as in L5, with the panel, and l6-orders.csv with the visits of point 4: panel, seed, round, position, id.
   - Keep all 270 adapters on the cluster.

Size: about 2,090,000 short programs and 270 updates. By the times of L5, a run takes about 42 minutes on one H100 and about 12 minutes in the sandbox on 26 cores. The ten runs need about 7 H100 hours, or less than an hour if they go side by side. The hidden inputs can wait until the last round is done, because no rule and no update uses them.
