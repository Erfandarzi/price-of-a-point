# Goals: what we want to find out, and what would convince a reader

Give this text to Claude on the machine with the GPU cluster.

These are goals, not recipes. You know the code, the models and the cluster better than we do. Choose the tasks, models, sizes and training yourself, and change the experiment when you learn something. Each goal has a claim that we believe but have not shown, the result that would convince a critical reader, and what we already know against it.

## How to work

1. **Explore freely.** Try tasks, models and settings on development data. Small and cheap first. Follow what looks promising and drop what does not.
2. **Confirm once.** When you have a setting that you believe in, write down the claim, the setting, the comparison and the number of runs, save this with a time stamp, and run it once on questions and seeds that you have never used. This is the number for the paper. If it fails, it has failed. You may go back to exploring, but the next confirmation needs new questions and seeds again, and the failed one is reported too.
3. **Keep a log.** One line for everything you tried: what, why, the result, what you did next. Include what did not work. We need it to know how far a claim reaches.
4. **Strong rivals.** Give the other method the same data, the same compute and the same care in tuning. Look for the simplest rival that could win, and include it.
5. **Tell us when we are wrong.** If the evidence points to a different claim, a narrower one or a better one, say so. That is as useful as a win.
6. Budget: about 15 H100 hours for each goal. Ask the user before you go beyond it.

## Goal A: keep every check apart (paper 4, The Score Bottleneck)

**Claim.** A system that improves itself learns much more from its attempts if it sees which checks passed than if it sees only how many. More checks do not make up for this as long as they are added up.

**What would convince a reader.** A real language model that writes its own attempts, learns from them and writes better ones, over several rounds, on a task that people care about, such as code with unit tests or answers with verifiable requirements. With single verdicts it ends clearly ahead, or gets to the same level with a fraction of the attempts. The lead holds when both train until they stop improving. More checks help it, and hardly help the score.

**What we know against it.** On our puzzles the lead is large after one round and nearly gone after the second. Tests of a program often fail together, and then a score says more than we would like. A good place to look is where the checks of an attempt test different things and where new kinds of checks keep coming.

**Relation to NEXT_RUN_F8.md.** Run that one exactly as written. It tests a known weak point, so its rules must not move.

## Goal B: keep every version (Version Routing)

**Claim.** When a system improves its own instruction, later versions get better at some questions and worse at others. Keeping all versions and sending each question to a suitable one beats shipping the best single version, and the lead grows with the number of versions.

**What would convince a reader.** A strong model, 14B or larger, on one established benchmark that a word classifier cannot solve, such as tool use, code, SQL, verifiable instructions or reading with numbers. Routing beats the best version picked on the checks by several points, and also the best version for each known type of question. The versions come from ordinary self-improvement, not from prompts written to be specialists.

**What we know against it.** With a 14B model our planned test on two tasks was level (+0.2 points, a gain on one and a loss on the other). The large gains came from small models, where a word classifier did even better. First measure how much the versions differ by type of question. If they hardly do, routing cannot win there.

**Relation to NEXT_RUN_C04.md and NEXT_RUN_C05.md.** They are ready examples of a confirmation. Use them, improve them or replace them. If you change one, save your own version before it runs.

## Goal C: remember every verdict (paper 5, Verdict Memory)

**Claim.** A system that keeps the verdicts on its answers, and not only their scores, never loses what works. It can also give its next model better material to learn from.

**What would convince a reader.** A closed loop in which each model learns from the answers that its own system confirmed. After several rounds the system with verdicts solves the most problems, loses almost none, and its model is also the best on new problems.

**What we know against it.** So far its model did worse on new problems (28.4 against 36.1%), probably because it read the same stored answers again and again. NEXT_RUN_L6.md tests one remedy. Run it as written. If it does not work, look for a better way to choose what the model learns from, and confirm that.

## What to send back

For each goal one ZIP with SHA256SUMS.txt to the same private, login-protected Vercel project as before, not to GitHub:
- a page in plain words: what you found, how sure you are, what speaks against it, and what you would do next;
- the log of everything you tried;
- the saved plan of each confirmation, and its raw results, one row for every question, method and seed;
- code and settings that are needed to repeat it.
