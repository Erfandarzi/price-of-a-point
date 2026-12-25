# Next run: the same failed attempts, longer training (F8)

Give this text to Claude on the machine with the GPU cluster.

Stage F8 for paper 4 (itemized feedback), 25 December 2026, written before any of these fits. In F4 every critic took 160 updates, and in F5 the critics that learn from scores caught up in the second round, with twice the attempts and twice the updates. Question: is it the attempts or the updates? Here the attempts stay the 3,840 of F4 and only the training gets longer. Model, prompts, losses, optimizer, LoRA settings, batch, search and test puzzles stay exactly as in F4. The critics keep their names from there. Nothing is tuned, except that the scores also get a second learning rate (point 3).

1. Save this text with its SHA256 and the time before the first fit. If something here does not fit the code or the data, stop and tell the user. Do not guess.

2. Qwen2.5-7B-Instruct on puzzles. Seeds: 1351, 2783, 4259, 5171, 6833 and 7919. For each seed use the same sets of attempts, the same drawn checks and the same first weights of the adapter as in F4. Every fit starts from the frozen base model, not from an earlier adapter.

3. Fits, for every seed. The critics with 160 updates exist from F4 and are not trained again.
   - Lengths: 320, 640 and 1,280 updates of 24 drafts, with a new random order in every pass. This makes 2, 4 and 8 passes over all 3,840 drafts and 32, 64 and 128 passes over a set of 240. A draft keeps its drawn checks in every pass. The learning rate keeps its form for the whole length T: 0.00035 * min(1, (t+1)/8) * (0.15 + 0.85 * cos(t*pi/(2*T))**2).
   - At each length with this rate (peak `full`): `local`, `four`, `one`, `likelihood` and `likelihood4` on all drafts, and `local` on 1/16 of the drafts (part 16 of F4).
   - Only at 1,280 updates, `likelihood` and `likelihood4` on all drafts also with one third of this rate (peak `third`).
   - Together 20 fits for each seed and 120 in all.

4. Score every critic as in F4: the probability of every condition of the 7,946 valid drafts, then the fixed search on the 2,048 test puzzles.

5. The analysis is fixed and runs on the writer's side. The script has the SHA256 fa298be25e5b620ac5a9aba47bfcd4f4d60951a3ea7f5328d7db6c48f074082f. Planned tests, on the share of the puzzles solved that all four earlier drafts missed, each with a 98.75% interval over puzzles and at least five of six seeds positive. The scores get the better training: their length and rate, F4 included, are chosen by their result on the test puzzles themselves.
   - More checks: `local` on all drafts at 1,280 updates beats the best critic that learned from scores.
   - More checks, the same four: `four` at 1,280 updates beats the best `likelihood4`.
   - Fewer attempts, equal training: `local` on 240 drafts at 1,280 updates beats the best critic that learned from scores on 3,840.
   - Fewer attempts, short training: the same with `local` on 240 drafts at 160 updates.
   - Also reported: all critics side by side at every length, and how many updates the scores need to reach what itemized feedback reaches in 160.
   - Expectation: the scores get better with more updates, because in F5 their loss fell soon after update 160. Whether they catch up on the same attempts is open. If the first and the third test fail, the paper will present its two main results as a matter of speed and say so in the main text.

6. Do not compare critics before all tables are saved. Report everything, whatever comes out. No critic, length, rate or seed is added, dropped or repeated because of its result. If a job fails, say so and run it again with the same seed.

7. Upload one ZIP with SHA256SUMS.txt to the same private, login-protected Vercel project as before, not to GitHub.
   - f8-answers.csv, one row for every new critic and test puzzle (245,760 rows): critic, part (1 or 16), updates (320, 640 or 1280), peak (full or third), seed, id, length, missed (1 if all four earlier drafts were wrong), broken (number of conditions that the final answer breaks).
   - f8-critics.csv: row, seed, critic, part, updates, peak. f8-probs.npz: array `p`, float32, critics by conditions, in the order of f8-critics.csv and of f4-conditions.csv.
   - f8-curves.csv (loss, gradient norm and learning rate of every update), f8-costs.csv and f8-jobs.csv, with the hash of every adapter. Keep the adapters on the cluster.

Size: 120 fits of the 7B model. In F4, 160 updates took about 28 seconds and scoring about 35 seconds for each critic on an H100, so one seed needs about an hour and all six about 6 H100 hours, or about an hour if they run side by side. One earlier machine was three times slower. The search runs on the CPU.
