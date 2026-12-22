# Paper 2 plan: the lifetime price of a real point, across paradigms

Written 2026-12-21. Builds on Paper 1's measurements; nothing here has been run.

## Question

Prompt and harness loops, reinforcement learning and weight-space updates all turn
verification into capability, but they pay in different places. A harness loop finds its
first points cheaply and then carries them as extra prompt text on every query. RL pays
more up front, and may carry its gains as longer answers. A weight-space update pays up
front and might carry almost nothing. Which paradigm gives the cheapest real point over a
deployment's lifetime, and at what query volume does the answer change?

## The measure

    lifetime price of reaching held-out score S over Q future queries
        = discovery cost to reach S  +  Q x carrying cost per query at S

Discovery cost is counted in verified checks (labels, rewards, test runs) and in compute;
carrying cost is the extra inference per query, input and output tokens together, so long
reasoning traces count. The break-even volume Q* is where two paradigms' lifetime prices
cross.

## Design

One small open model (Qwen2.5-1.5B, local llama.cpp or a rented GPU), the same tasks as
Paper 1 (TREC, Banking77, plus GSM8K for reasoning), the same held-out sets. Arms:

1. Prompt loop: Paper 1's loop and Lean.
2. RL: GRPO with the pass/fail check as reward, with checkpoint early stopping.
3. Weight-space update: the model writes its own fine-tuning data and applies a LoRA
   update (a SEAL-style self-edit), and a distillation variant that compiles the best prompt
   into weights.

Each arm logs checks, compute and per-query tokens at every step, scored on the same
held-out items, with at least 6 seeds per arm.

## Second question: does self-improvement accelerate?

Take an agent at generation 0 and at generation t, give both a fresh task family, and run
the same improvement loop on each. If generation t buys its first points on the new task
more cheaply than generation 0, the improvement transferred to the improver (acceleration).
If it costs more, the loop lost evolvability.

## Predictions, to be written formally before any run

- Prompt loops have the lowest discovery cost for the first points and the highest
  carrying cost.
- RL's carrying cost shows up in output length on GSM8K.
- Weight-space updates have the lowest carrying cost; whether they reach the highest
  held-out score is open.
- A break-even volume Q* exists between the prompt loop and the weight-space update, and
  is estimable from the first third of each run.

## Cost and time

Local runs on the M1 Pro for the small tasks; a rented GPU (about $1–2 per hour, likely
$100–300 in total) for RL and LoRA training. Target: NeurIPS 2027 (May).
