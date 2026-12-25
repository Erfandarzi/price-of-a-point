# Next run: six rounds of the loop (F5)

Give this text to Claude on the machine with the GPU cluster.

Stage F5 for paper 4 (itemized feedback), 24 December 2026, written before any of these fits. Question: when a system learns from its own attempts round after round, how many rounds with scores does one round with itemized feedback replace? Model, prompts, losses, optimizer, LoRA settings, search and test puzzles stay exactly as in NEXT_BITS, NEXT_OBJECTIVE, NEXT_RECONSTRUCT and F4. The critics keep their names from there. Nothing is tuned.

1. Save this text with its SHA256 and the time before the first fit. If something here does not fit the code or the data, stop and tell the user. Do not guess.

2. One run is one critic and one seed over six rounds. Critics: `four`, `likelihood4`, `local` and `likelihood`, with Qwen2.5-7B-Instruct. Seeds: 1351, 2783, 4259, 5171, 6833 and 7919, as in F4.

3. Round 1 is the critic of F4 that was trained on all 3,840 failed drafts of NEXT_BITS. Use its adapter if it was kept and gives its stored probabilities again to six decimals. Otherwise train it again.

4. Rounds 2 to 6. In every round:
   - New puzzles: 3,840 ordering puzzles with seven letters from the generator of the training puzzles. Every seed and round has its own. None may be equal to a puzzle of an earlier panel, of another round or of the test. The four critics of a seed get the same puzzles.
   - Attempts: every puzzle gets the four designed orders of NEXT_ACQUIRE, with letters renamed at random for each puzzle. The critic of the round before gives the probabilities of their rules, and the fixed search of NEXT_RECONSTRUCT returns one new order. This is the attempt of the round. No verdict enters this step.
   - Records: every attempt is checked, right or wrong. `four` gets the verdicts of four random rules, each at its rule. `likelihood4` gets only how many of the same four rules hold. `local` gets all eleven verdicts, and `likelihood` only their number. The four rules are drawn from the seed, the round and the puzzle, without a look at the verdicts.
   - Training: a new critic from the initial weights of the seed, on all records so far. These are the 3,840 of round 1 and 3,840 from each later round. One pass in a new random order with 24 attempts per update, so 160 updates for each round so far. The two drafts of a pair of round 1 stay in the same update. The learning rate schedule keeps its form: eight warm-up updates, then one cosine over all updates down to 15% of the peak.
   - Test: this critic scores the 7,946 valid drafts of the 2,048 test puzzles, and the search gives one order for each puzzle, as in F4. Test puzzles are never used for training.

5. The analysis is fixed and runs on the writer's side. The script has the SHA256 797ce627d8371dd9d06d2f9875b517dcec25f5bdb69555aabb7fce1c3abbaf31. Planned tests, on the share of the puzzles solved that all four drafts missed (98.75% intervals over puzzles, at least five of six seeds positive):
   - `local` after round 1 beats `likelihood` after round 6.
   - `four` after round 3 beats `likelihood4` after round 6.
   - `four` after round 6 beats `four` after round 1.
   - `four` after round 6 beats `likelihood4` after round 6.
   - Prediction: by the theorem a score is worth less than two attached verdicts, for any number of rules. So one round of `four` needs more than two rounds of `likelihood4` to be matched, and one round of `local` more than 5.5 rounds of `likelihood`.

6. Do not compare critics before all tables are saved. Report everything, whatever comes out. No critic, round or seed is added, dropped or repeated because of its result. If a job fails, say so and run the round again with the same seed.

7. Upload one ZIP with SHA256SUMS.txt to the same private, login-protected Vercel project as before, not to GitHub.
   - f5-answers.csv, one row for every critic, seed, round and test puzzle, round 1 included: seed, critic, round, id, length, missed (1 if all four drafts were wrong), broken (number of rules that the final order breaks).
   - f5-attempts.csv, one row for every critic, seed, round from 2 to 6 and new puzzle: seed, critic, round, puzzle, order, passed (one character for each rule, 1 if it holds and 0 if not), drawn (the numbers of the four drawn rules with spaces between them, empty for `local` and `likelihood`).
   - f5-puzzles (rules and designed orders of every new puzzle), f5-critics.csv (row, seed, critic, round) and f5-probs.npz (critics by conditions of the test drafts, in the order of f4-conditions.csv), f5-costs.csv, f5-curves.csv and f5-jobs.csv (with the hash of every adapter). Keep the adapters on the cluster.
   - f5-recipe.md: the exact loss of the preference critic of NEXT_BITS (`paired`), copied from the training code, and everything in the recipe that differs from this text.

Size: 24 runs of five rounds, 120 fits. By the earlier jobs, a run needs about 9 minutes of training and 9 minutes of scoring on an H100, so about 7 H100 hours in total, or about 25 minutes with loading if the 24 runs go side by side. The search runs about 700,000 times on the CPU.
