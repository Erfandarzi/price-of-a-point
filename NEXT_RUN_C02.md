# Next run: score the versions (C02)

Give this text to Claude on the machine with the GPU cluster.

Stage C02 for Version Routing and Constant Share, 24 December 2026, written before any version is scored on new questions. Keep this order.

1. Drop the floor of 128 versions. Pools with more than 64 count for the main result; report smaller ones separately. Lower the check in gaps/policies.py.
2. Ministral on MMLU-Pro has 62 versions: run ten more short searches (seeds 121 to 130, as PROTOCOL.md v1 allows). Keep every version.
3. Score every kept version of all four pools on the 600 calibration questions.
4. On these 600, fix the choices of routing over all versions, the single best version, routing over the shipped versions, the first prompt with three retrieved examples, and the word classifier. Save them with checksums.
5. Only then open the 3,000 test questions. Answer them with the choices of step 4 and with all 198 versions that the 40 long runs kept.
6. Main test of Version Routing: routing minus the single best version with Ministral, averaged over TREC and MMLU-Pro. Second: the average of all four pools.
7. Main test of Constant Share, unchanged from PROTOCOL.md: correct answers at 262,144 calls, stopping at 4% minus running all 160 rounds, averaged over the four combinations of solver and task.
8. Report every pool, whatever comes out. Upload the tables of right and wrong answers for both question sets, one row per question and one column per version, named by the checksum of its text, and the answers of step 5. Put them on the same private, login-protected Vercel project as C01, not on GitHub.

About 1 million calls, about 3 H100 hours.
