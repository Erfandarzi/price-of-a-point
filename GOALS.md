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

## Goal C: keep improving without breaking what works (paper 5, Verdict Memory)

**Claim.** A system that improves itself keeps breaking things that it could already do. If it remembers every verdict it has ever received, and accepts a change only if the change agrees with all of them, it breaks almost nothing, needs far fewer checks, and ends up ahead.

**What would convince a reader.** Real software. A strong open model keeps improving a real codebase, or its own agent code, over many rounds, while new tests and new requirements arrive over time. We count how many working features break, how many checks each method pays for, and how much works at the end. Verdict Memory breaks almost nothing and ends clearly ahead of a system that keeps the version with the best score. The same holds for a second model or a second kind of task.

**What we know so far.** On small programming problems, run L6 is done and need not be repeated. After six rounds the memory had lost 0.6 working answers out of 512 problems, the best score 36 and no memory about 100. It solved more than no memory with about a third of the checks.

**What we know against it.**
- Keeping the best score solved about as many of those problems (341 against 345) with as many checks. We need a setting where a broken feature really costs something, and we need to know when it does not.
- A plain regression suite, which runs all old tests again after every change, also breaks little. It is the rival that every engineer will name. The memory has to match it with far fewer checks, or do something that it cannot.
- Tests can be flaky, and requirements can change, so that an old verdict becomes wrong. Find out what the memory does then.
- On new problems its model was level with no memory (37.2 against 35.3%, within the noise). It was ahead of the best score, but that rule trained on stored answers and ours on new ones. The small run below settles where this lead comes from.

**After the first batch (25 December).** On nine small Python tasks the memory broke no working feature, and the best score broke 3 with one model and 14 with the other. But a full suite, and a suite that stops at the first failure, made exactly the same choices as the memory, which saved about 60% of the verdicts against the second one. With 5% wrong verdicts the memory did much worse than the best score. So what we now want to see is this: as good as running every test again, at a fraction of the cost, and still safe when some verdicts are wrong.
- Use real repositories where a verdict is expensive, such as slow integration tests, a review or a run of an agent. Measure real time and cost, for outputs and for verdicts apart. Include a setting with cheap tests, where we expect no gain.
- Find a way to recover from wrong verdicts, for example a second check before one verdict may reject a change. Give the rivals the same wrong verdicts and the same chance to check twice.
- Keep both suites and the best score as rivals. Confirm once on repositories that you have not used.

**After the second batch (25 December).** On parts of four real projects the memory again lost fewer working features than the best score (4 against 10 with one model, 1 against 5 with the other). But the method called memory in both batches keeps only the verdicts of the current program. That is not the rule of the paper, so please correct it before the next batch:
- Keep every verdict that was ever bought, also those on rejected edits. When the right output of an input is known and only one output can be right, any other output is rejected without a new verdict.
- When the current program and a new one both agree with all verdicts, buy a check on an input where they differ. The current program goes only when a verdict proves it wrong. Which input to check is part of the method, so run it as a policy of its own and do not only count its cost on the checks of another one.
- Always include the suite that stops at the first failure together with an ordinary cache of all judged outputs. In a recount of the logs this rival needed 930 and 1,254 verdicts, the memory as it was run 2,395 and 2,341, and the full record 807 and 1,149. The memory has to beat this rival, by its choice of checks or by what works at the end. If it does not, say so.
- Use a stronger coding model or easier steps. At most 18 of 94 features worked at the end, and where little works, little can break.

**A small run that can go on at the same time.** The best score with training on new answers was tried on two of the ten L6 runs. Its model was as good as that of the memory (38.6 against 37.4%), and it lost 67 working answers against 1. Do the other eight runs, with the same data, seeds and settings as in L6 and the archived controls. Before the first one, save what will be compared: working answers lost, problems solved, and right programs on new problems, paired by run. Report the eight apart from the two that we have seen. We expect fewer losses with the memory and no difference between the models. Say so if it comes out otherwise.

**How to search.** This goal is open on purpose. Spend about a third of the budget on several different settings, each small: for example repositories with a long history of commits and tests, a program that grows by one requirement at a time, or an agent that edits its own tools. First measure how often each setting breaks working features without any memory. Where little breaks, there is nothing to win. Then put the rest into the one or two best settings, and confirm once on fresh repositories or problems. Report the settings that you dropped and why. Model-written programs run only in a sandbox without network or credentials.

## What to send back

For each goal one ZIP with SHA256SUMS.txt to the same private, login-protected Vercel project as before, not to GitHub:
- a page in plain words: what you found, how sure you are, what speaks against it, and what you would do next;
- the log of everything you tried;
- the saved plan of each confirmation, and its raw results, one row for every question, method and seed;
- code and settings that are needed to repeat it.
