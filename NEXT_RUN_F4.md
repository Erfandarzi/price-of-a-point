# Next run: learning from fewer failed attempts (F4)

Give this text to Claude on the machine with the GPU cluster.

Stage F4 for paper 4 (itemized feedback), 24 December 2026, written before any of these fits. Question: when a learner gets each verdict attached to its check instead of a total, how many fewer failed attempts does it need? Models, prompts, losses, optimizer, LoRA settings, test puzzles, test photos and search stay exactly as in NEXT_BITS, NEXT_OBJECTIVE, NEXT_RECONSTRUCT and NEXT_TARIFF. The critics keep their names from there. Nothing is tuned.

1. Save this text with its SHA256 and the time before the first fit. If something here does not fit the code or the data, stop and tell the user. Do not guess.

2. Photos first, this takes minutes. Use the eight settings of NEXT_TARIFF (birds and scenes, ResNet and DINOv2, mistakes and matched random photos), its six draws and its 1,280 steps. Train `four` and `total` on all, 1/2, 1/4 and 1/8 of the photos of each draw. For each draw, shuffle the list of pairs (a mistake and its matched random photo) once with seed 880000 + draw seed and take the first part, rounded down. So the smaller sets lie inside the larger ones, and both critics get the same photos.

3. Puzzles, with Qwen2.5-7B-Instruct and the 3,840 failed drafts of NEXT_BITS (960 ordering pairs and 960 scheduling pairs).
   - Sets: for each seed, shuffle the pairs once within each kind with seed 880000 + seed. A set of size 1/p holds the first 960/p pairs of each kind.
   - Every fit has 160 updates of 24 drafts and the same learning rate schedule. A set of size 1/p is passed p times, in a new order each time. A draft keeps the same chosen checks in every pass.
   - `four`: all, 1/2, 1/4 and 1/8 of the drafts.
   - `likelihood4`: all, 1/2, 1/4 and 1/8.
   - `local`: all, 1/2, 1/4, 1/8 and 1/16.
   - `two`, which is new: the first two of the four chosen checks, attached, with the loss of `four`. All drafts.
   - `likelihood`, `one`, `paired`, `total` and `perm4`: all drafts.
   - Seeds: 1351, 2783 and 4259 as before, and 5171, 6833 and 7919. For the three old seeds the critics on all drafts exist, except `two`. Use their stored probabilities and answers if the frozen model gives its stored probabilities again to six decimals. Otherwise train them again. This makes 33 new fits for the old seeds and 57 for the new ones.

4. Score every critic as before: the probability of every condition of the 7,946 valid drafts, then the fixed search on the 2,048 puzzles.

5. The analysis is fixed and runs on the writer's side. The script has the SHA256 914e55df8059c2c4af8fcc986ebc7894fb551b0dcc798b13a135eb0640f06201. Planned tests:
   - Photos: `four` on half of the photos beats `total` on all of them, in each of the eight settings (99.375% intervals, all six draws positive).
   - Puzzles, share of the puzzles solved that all four drafts missed: `four` on 1/2 beats `likelihood4` on all, `local` on 1/4 beats `likelihood` on all, and `two` on all beats `likelihood4` on all (98.33% intervals, at least five of six seeds positive).
   - Prediction: the theorem puts a total between one and two attached verdicts. So attached verdicts reach the level of the total on all attempts with 1/4 to 1/2 of the attempts for four checks, and with 0.09 to 0.17 of them for all 11 or 12 checks. On the puzzles it can be even fewer, if passing the same drafts again is almost as good as new drafts.

6. Do not compare critics before all tables are saved. Report everything, whatever comes out. No critic, size or seed is added, dropped or repeated because of its result. If a job fails, say so and run it again with the same seed.

7. Upload one ZIP with SHA256SUMS.txt to the same private, login-protected Vercel project as before, not to GitHub. The column `part` is 1, 2, 4, 8 or 16 for all, 1/2, 1/4, 1/8 or 1/16 of the attempts.
   - f4-answers.csv: seed, critic, part, id, length, missed (1 if all four drafts were wrong), broken (number of conditions the final answer breaks). One row per critic and puzzle, stored critics included.
   - f4-critics.csv: row, seed, critic, part. f4-conditions.csv: row, id, length, writer, draft, condition, kind, truth (1 if the draft satisfies the condition). f4-probs.npz: array `p`, float32, critics by conditions, in the order of these two files. Include every stored 7B critic of NEXT_BITS and NEXT_OBJECTIVE, also `frozen` and `shuffle`.
   - f4-photos.csv and f4-photos-delete.csv: the columns of tariff_*_pairs.csv and tariff_*_delete.csv at step 1,280, plus dataset, encoder and part.
   - f4-sets.csv (which pairs were in which set), f4-costs.csv, f4-curves.csv and f4-jobs.csv.

Size: 90 fits of the 7B model. Earlier jobs took 27 s of training and 34 s of scoring for each critic on an H100, so about 1.5 H100 hours in total, or about 20 minutes plus loading if the six seeds run side by side. One earlier machine was three times slower. The search runs on the CPU. The photo part of NEXT_TARIFF took about 5 minutes for 336 fits, and this one has 384.
