# Testing Strategy

How this repository is tested, what each suite guards, and the honest state
of enforcement.

## The suite (`tests/`, pytest — 120 tests across 9 files)

The test files map one-to-one onto the model's architectural claims, so the
suite doubles as a checklist of what the README promises:

| File | Guards |
| --- | --- |
| `test_model.py` | the core model's construction and forward behaviour, and what `predict_with_uncertainty()` returns: its value on two scripted passes, zero when every pass agrees, and at least a hundred times higher off a narrow training stream |
| `test_sampling.py` | sampling correctness and determinism controls |
| `test_uncertainty.py` | the epistemic layer — the decomposition's values at both extremes (identical passes: all aleatoric; confident disagreeing passes: all epistemic, log(S)), and a model trained on a narrow stream being at least ten times as uncertain off it |
| `test_experience.py` | experience-driven updates, and which seed governs which replay strategy (the generator reproduces stratified; `random.seed` reproduces priority and uniform) |
| `test_voting.py` | ensemble/voting aggregation, the aggregator repeating from the same base, updates and a fresh tracker, and the cosine penalty end to end (reputation 0.81 / 0.99 after one round, the next aggregate closer to the expert) |
| `test_trainer.py` | the training loop, and replay keeping a task learned earlier after training on a disjoint one (the catastrophic-forgetting claim) |
| `test_federated.py` | federated training behaviour, and what the server's global model becomes: the same two updates follow dataset size under FedAvg and validation loss under expertise weighting, and `FederatedConfig.trim_fraction` reaches the aggregator; with `client_ids`, each client keeps its own reputation when the list order changes between rounds |
| `test_p2p.py` | peer-to-peer coordination, gossip pairing reproducing under `random.seed`, and expertise-weighted gossip keeping one expert's task against seven novices (the dilution claim) |
| `test_main.py` | the demo entry point `python -m foundation_model` that the Docker targets run — each `DEMO_MODE` in-process on CPU, and `DEVICE=cuda` falling back to CPU |

Run: `pytest` (config in `pyproject.toml`: `testpaths = ["tests"]`), with
`torch>=2.0` installed — the one heavy dependency. All 87 tests verified
passing locally on 2026-08-24 (an earlier revision of this document recorded
the suite as not-yet-executed; torch was installed the same day and the run
confirmed green, at 88% coverage). The five `test_main.py` tests were added
on 2026-10-19 and the measured total rose to 97.91%. Four value tests for
the uncertainty decomposition were added on 2026-10-30; they cover lines
the shape tests already ran, so the total did not move. The forgetting test
in `test_trainer.py` followed on 2026-11-01 (two 200-step runs from one
seed, about seven seconds, among the slowest); it too runs lines
already covered, so the total is still 97.91%. The dilution test in
`test_p2p.py` followed on 2026-11-05 (two 8-peer runs from one seed, about
seven seconds); it too runs
lines already covered. Its limit is recorded in its docstring and the README:
`val_loss` changes only in `train_step`, so a novice that has absorbed the
expert by gossip is still weighted as a novice and is diluted again by the next
novice, which is why the network mean gains 4.5x where the expert gains 23.4x
at 8 peers (worst of 20 seeds). The determinism tests followed on 2026-11-06
(nine tests); the measured total rose to 98.55%, so the ratchet moved to 98.
The federated server's two value tests followed on 2026-11-22; they run lines
already covered, so the total is still 98.55%. Later the same day, on Dermot's
rulings on PR #24, came an optional `client_ids` argument to
`FederatedServer.aggregate()` with three tests, and three value tests for
`predict_with_uncertainty()`; 117 tests, total 98.57% (the new
validation lines in `federated.py` are covered), so the ratchet stays at 98.
On 2026-11-23 two tests closed the `MCDropout` gap below
(`test_model.py::test_mcdropout_stays_on_in_eval`,
`::test_model_forward_passes_differ_in_eval`); 119 tests, no new lines run.
On 2026-12-21 `test_model.py::test_logits_do_not_depend_on_later_tokens`
closed the causal-mask gap recorded below; 120 tests, no new lines run.

## The coverage ratchet, exactly

CI runs `pytest --cov=foundation_model --cov-fail-under=98`. pytest-cov
compares the total against that figure at coverage's report precision,
which defaults to 0 decimals: a total of 87.62% rounded to 88 and passed the
old ratchet of 88 for the whole of September and early October 2026, while
the same run printed `FAIL Required test coverage of 88% not reached`. The
CI job was green and its log said FAIL. `[tool.coverage.report] precision =
2` in `pyproject.toml` makes the comparison exact (97.91 against 97.92 now
fails, verified locally), and the ratchet is set at the floor of the measured
total, so it can only be passed by coverage that is really there.

## The doc check (`.github/scripts/check_docs.py`)

Added 2026-10-10 with the README-proof convention: every capability row and
bullet in the README names the test that proves it, or says "no test yet".
The script is standard library only and runs as its own `docs` job in CI, so
it needs no torch. It fails on a README citation (`tests/<file>.py::<name>`)
whose file or name does not exist, a relative link in the README or under
`docs/` that resolves to nothing, a front-matter block below the top of any
Markdown file, and a README count or table that disagrees with the code: the
capability count against the overview table, the samplers against the
`*Sampler` classes in `sampling.py`, the scale presets against
`config.py`. What it cannot check is that a cited test proves the claim
beside it; that stays a reviewer's question, and the README says "no test
yet" wherever a test only runs the code without checking the claim. The
out-of-distribution behaviour of epistemic uncertainty and the value of the
aleatoric term have their tests in `test_uncertainty.py`; the robustness of
trimmed aggregation, the last such place, has its tests in `test_voting.py`
since the evening of 2026-10-30 (see the decision below). One more such place
was found on 2026-11-22: the federated row cited two tests that assert only
that the round counter advanced, and nothing read the server's global model
after an aggregate. `test_federated.py` now holds what the model becomes
under each strategy.

## Decision: trimmed aggregation trims by weight (2026-10-30)

`ExpertiseWeightedAggregator(trim_fraction=...)` drops the lowest- and
highest-*weighted* contributors before averaging; it does not look at
parameter values (it is not a coordinate-wise trimmed mean). Dermot kept
that behaviour on 30 October 2026 ("Accept all four", recommendation (a):
keep trimming by weight and test it). Two tests in `test_voting.py` hold it:
`test_trim_excludes_inflated_reputation_and_worst_loss` proves what it buys
(an inflated reputation and a very poor validation loss are both dropped,
leaving the honest update, where without trimming the inflated contributor
wins), and `test_trim_is_by_weight_not_by_parameter_value` records its
limit (a poisoned update at middling weight survives). Changing to
value-based trimming would be a new decision, and the second test is the one
that would change with it.

## Known gaps (candidates for next)

- ~~No CI~~ — **closed 2026-08-24**: `.github/workflows/ci.yml` installs the
  CPU torch wheel with pip caching and runs the suite on Python 3.11 and 3.15 with a
  coverage ratchet at the measured 88% baseline, on every PR and push to
  `main`.
- ~~Determinism deserves explicit property tests~~ — **closed 2026-11-06**:
  nine tests run each mechanism twice and compare. Stratified sampling and
  stratified replay reproduce from the `torch.Generator` alone (the global
  RNG is deliberately perturbed between runs); the priority and uniform
  replay strategies follow Python's `random.seed`, and the generator governs
  the stratified path only; gossip pairing reproduces under `random.seed`;
  aggregation repeats from the same base, updates and a fresh tracker, and
  the tracker moves by cosine. `DiscreteVote.tally` has no randomness, so
  nothing tests it for determinism. The top-up case draws from five
  indices, because a top-up of one is the same under any RNG.
- ~~The Docker path is unexercised~~ — **partly closed 2026-10-30**: a
  `docker` job in CI builds the `cpu` target and runs it once with
  `DEMO_MODE=single`, on push to `main` only, not on pull requests (Dermot,
  30 October 2026, "Accept all four"), so a build that rots shows as a red
  run on `main` after the merge that broke it, not on the PR. It builds with
  the CPU torch index (`TORCH_EXTRA`) to keep the runner's disk and time
  down. What the image *runs* is covered in-process since 2026-10-19
  (`test_main.py`); still untested are the `gpu` target and the `cuda`
  branch on a GPU host.
- ~~Coverage is unmeasured~~ — the CI ratchet above holds it at ≥98%,
  compared exactly (see "The coverage ratchet, exactly").
- **Two measures are both called "epistemic"** (recorded 2026-11-07, no code
  change). `FoundationModel.predict_with_uncertainty()` returns the variance
  of the softmax probabilities across MC passes, averaged over the
  vocabulary; `compute_uncertainty()["epistemic"]` is the mutual
  information, predictive entropy minus mean per-pass entropy, clamped at
  zero. Both are zero when every pass agrees and grow with disagreement, but
  they are on different scales and are not interchangeable: the README's
  values and the out-of-distribution, log(S) and non-negativity tests hold
  for `compute_uncertainty()` only, and
  `tests/test_model.py::test_predict_with_uncertainty_shapes` checks shapes,
  not values. Since 2026-11-22 the variance measure has value tests of its
  own in `test_model.py` (Dermot kept both measures and chose tests for the
  variance one, PR #24): its value on two scripted passes, zero when every
  pass agrees, and higher off the training stream. The two remain different
  measures on different scales.
- ~~The federated server knows a client only by its place in the list~~ —
  **closed 2026-11-22**: `aggregate()` takes an optional `client_ids`, and
  `test_server_keeps_each_clients_reputation_by_client_id_across_rounds`
  holds both cases below (Dermot, option (b) on PR #24). What was recorded,
  and still holds without it: without
  `client_ids`, `FederatedServer.aggregate()` takes
  `(state_dict, n_samples)` pairs and uses each pair's index as the
  contributor id, so reputation carries across rounds only when the same
  clients are listed in the same order every round. Listed the other way round
  in round 2, an aligned and a misaligned client each end on 0.8019 (one boost
  and one penalty apiece) where by client they would be 0.9801 and 0.6561. The
  server tests in `test_federated.py` are one round from fresh reputations
  and do not depend on it.
- ~~Nothing tests that `MCDropout` stays on in `eval()`~~ — **closed
  2026-11-23**: `test_model.py::test_mcdropout_stays_on_in_eval` and
  `::test_model_forward_passes_differ_in_eval`; an `MCDropout` made
  ordinary dropout turns both red. What was recorded (2026-11-22, no code
  change): Both uncertainty functions call `train()`
  before their passes, so an `MCDropout` that behaved as ordinary dropout
  would leave every test green;
  `test_predict_with_uncertainty_is_higher_off_the_training_stream` puts the
  model in `eval()` first and still passes with either half removed, but not
  both.
- ~~Nothing tests that the attention is causal~~ — **closed 2026-12-21**:
  `test_model.py::test_logits_do_not_depend_on_later_tokens` changes one
  token at a time and holds every earlier position's logits still. With the
  causal mask replaced by an all-ones mask, all 119 earlier tests passed
  (measured that day). The new test turns red on that, on a mask one
  position too wide (`diagonal=1`), and on either layer of the tiny model
  left unmasked.

## Extending

- A new architectural capability gets its own `test_<capability>.py`, keeping
  the file-per-claim mapping intact — the suite's legibility is that the
  table above stays true.
- Numerical assertions should use tolerances deliberately
  (`pytest.approx` with a stated rationale), not exact float equality that a
  BLAS change can break.
