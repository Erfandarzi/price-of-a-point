# Runbook: picking the work up on a GPU machine

Written 2026-12-21; updated 2026-12-22.

**Status, 22 Dec 2026.** The five predictions in `PREREG_live.md` have been scored on the GPU with 32
fresh runs (seeds 201 to 208): four passed and the cost prediction failed (`RESULTS_H100.md`).
Finishing the laptop batch below is therefore optional. The next experiments are in
`RESEARCH_PROGRAM.md`.

## Optional: finish the 32 laptop runs

The laptop finished 5 of the 32 runs in `PREREG_live.md` (TREC, n = 16, seeds 101 to 105;
they are in `live/results/runs/`) and was then stopped. Finish the other 27 on the GPU
machine with the same backend the pre-registration names: llama.cpp serving
Qwen2.5-1.5B-Instruct Q8_0 on port 8081. Do not switch to vLLM for these runs, because vLLM
and llama.cpp decode slightly differently and every run in the comparison must share one
backend.

    # build llama.cpp with CUDA (https://github.com/ggml-org/llama.cpp), then:
    llama-server -hf Qwen/Qwen2.5-1.5B-Instruct-GGUF:Q8_0 --host 127.0.0.1 --port 8081 \
      -np 16 -c 65536 -ngl 99 &
    curl -s http://127.0.0.1:8081/health          # wait for {"status":"ok"}
    pip install numpy scipy pandas aiohttp
    bash live/run_batch.sh                         # skips the 5 finished runs

The batch writes one JSON per run to `live/results/runs/` and a progress line per run to
`live/results/batch.log`. On the laptop a run took 13 to 80 minutes; on a GPU it should be much
faster. When it finishes, zip `live/results/` and upload it, or push it to the repository.

## Paper 2 and scaling

The GPU machine is also for Paper 2, which needs model training (RL and small fine-tunes),
and for the model-size sweep. Runs outside the pre-registered 32 should go in their own,
clearly labelled batch, with their own seeds and backend tag.

## 1. Code and data

Everything is in one archive on the project website: the analysis scripts, results tables,
plans, pre-registrations, the live-run code, task pools and logs, and the packed data
supplement of arXiv 2610.09239 (CC BY 4.0).

    curl -O https://crutch-coefficient.vercel.app/files/price-of-a-point-bundle.tar.gz
    tar xzf price-of-a-point-bundle.tar.gz && cd price-of-a-point
    pip install pandas numpy scipy statsmodels pytest
    python data/hu_tang/winners_curse_supplement/unpack_data.py   # restores 1,058 files, SHA-256 checked
    python scripts/treadmill.py data/hu_tang/winners_curse_supplement/results   # should print 664 runs
    python -m pytest tests                                        # check counter against a replay of all 686 runs

- `live/` is the working copy for new runs: `live/code` is the loop, `live/data` holds the
  rebuilt task pools (Banking77 already restricted to the manifest ids), and
  `live/results` holds the finished live runs and their logs. New runs go there, never into
  the authors' released records, which the analysis scripts read.
- The archive is rebuilt whenever results change; re-download for the latest live runs.
- HyperAgents and Darwin Gödel Machine logs are not in the archive; they are public
  downloads from those projects' releases.

## 2. Serving the model with vLLM

    pip install vllm
    vllm serve Qwen/Qwen2.5-1.5B-Instruct --port 8081

Point the loop at it, passing the model name, which vLLM requires and llama.cpp ignores:

    python code/selfimprove.py --task trec \
      --solver_url http://127.0.0.1:8081 --solver_model Qwen/Qwen2.5-1.5B-Instruct \
      --proposer_url http://127.0.0.1:8081 --proposer_model Qwen/Qwen2.5-1.5B-Instruct \
      --solver_tag qwen2.5-1.5b-vllm --proposer_tag qwen2.5-1.5b-vllm --conc 32 \
      --n 64 --K 4 --T 25 --rule greedy --n_gold 600 --seed 201 --out h100_trec_greedy_n64_s201

The laptop batch runs exactly this with the llama.cpp URL, tags `qwen2.5-1.5b-q8` and
`--conc 16`; see `live/run_batch.sh`.

Use seeds the laptop batch does not use (it uses 101 to 108).

## 3. Paper 2 arms (plan; nothing written yet)

- **Prompt loop and Lean:** the loop above; Lean is computed afterwards from the same records.
- **RL:** GRPO on the same model with the task checker as a 0/1 reward, early stopping on a
  validation split, held-out scoring on the same gold items, logging rewards used (verified
  checks), training compute, and per-query input and output tokens.
- **Weight update:** the model writes its own training examples, a LoRA fine-tune is applied,
  and the result is scored the same way; a variant distils the best prompt into the weights.
- Every arm logs, at every step: checks spent, compute, per-query input and output tokens,
  and held-out accuracy, with at least 6 seeds per arm.
- Write the predictions down before any training run, as for Paper 1.
