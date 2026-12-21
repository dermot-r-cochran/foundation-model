# Foundation Model

An **Epistemic, Experience-Driven Foundation Model** suitable for deployment
on a local device or cloud VM, scalable as needed, with built-in support for
peer-to-peer, distributed, and federated learning.

## Overview

The framework provides six interlocking capabilities:

| Capability | Key idea | Proved by |
|---|---|---|
| **Epistemic uncertainty** | MC-Dropout: the model knows what it doesn't know | `tests/test_uncertainty.py::test_epistemic_higher_out_of_distribution` (a model trained on a narrow token stream is at least ten times as uncertain off it), `::test_epistemic_is_log_s_when_every_pass_is_sure_of_a_different_token`; the quicker measure `predict_with_uncertainty()` returns, `tests/test_model.py::test_predict_with_uncertainty_is_higher_off_the_training_stream`, `::test_predict_with_uncertainty_is_the_variance_of_the_softmax_across_passes`, `::test_predict_with_uncertainty_shapes` |
| **Experience-driven learning** | Priority replay buffer with representative sub-sampling | `tests/test_trainer.py::test_replay_keeps_an_earlier_task_after_training_on_another` (a task learned first is forgotten without replay and kept with it, by a factor of at least five in loss), `tests/test_experience.py::test_stratified_sampling_covers_priority_range`, `tests/test_trainer.py::test_replay_step_after_training` |
| **Representative sub-sampling** | Stratified, diversity (coreset), and uncertainty-driven selection | `tests/test_sampling.py::test_stratified_selects_from_all_strata`, `::test_diversity_maximises_spread`, `::test_uncertainty_returns_top_k` |
| **Federated learning** | FedAvg *and* expertise-weighted aggregation | `tests/test_federated.py::test_server_weighs_by_dataset_size_under_fedavg_and_by_validation_loss_under_expertise` (the same two updates move the global model toward the large client under FedAvg and toward the low-loss client under expertise weighting), `::test_server_keeps_each_clients_reputation_by_client_id_across_rounds` (a client keeps its own reputation when the list order changes between rounds), `::test_server_fedavg_round`, `::test_server_expertise_round` |
| **P2P distributed learning** | Gossip averaging with expertise weighting | `tests/test_p2p.py::test_peer_gossip_expertise_weighted`, `::test_gossip_convergence`, `::test_expertise_weighted_gossip_keeps_the_expert_against_many_novices` |
| **Expertise-weighted voting** | Prevents poorly-performing majorities from overriding expert minorities | `tests/test_voting.py::test_expert_outvotes_majority`, `::test_aggregate_closer_to_expert` |

Every capability row and bullet in this README names the test that proves it
(file and test name), or says it has no test yet (the README-proof convention,
10 October 2026). `.github/scripts/check_docs.py`, run in CI, fails if a cited
test does not exist, a relative link resolves to nothing, a Markdown file has a
second front-matter block, or a count or table here disagrees with the code: the
six capabilities, the four samplers, and the scale presets' dimensions.

---

## Architecture

```
Input tokens ──► Token + Position Embeddings (MC-Dropout)
                 │
                 ▼
           N × Transformer Blocks
           (Causal Self-Attention + Feed-Forward, MC-Dropout)
                 │
                 ▼
           LayerNorm + LM Head
                 │
       ┌─────────┼──────────┐
       ▼         ▼          ▼
  Mean logits  Epistemic  Aleatoric
               uncertainty uncertainty
```

The transformer uses **weight-tied** input and output embeddings. All
`Dropout` modules are replaced by `MCDropout`, which stays active at
inference time so that multiple stochastic forward passes can be used to
estimate uncertainty
(`tests/test_model.py::test_mcdropout_stays_on_in_eval`,
`::test_model_forward_passes_differ_in_eval`). The self-attention is causal:
a position's logits do not change when any later token changes
(`tests/test_model.py::test_logits_do_not_depend_on_later_tokens`).

---

## Scale Presets

| Preset | d\_model | Layers | Heads | d\_ff | Typical target | Proved by |
|--------|---------|--------|-------|------|----------------|-----------|
| `tiny`  | 64  | 2  | 2  | 256  | Unit tests / CI | `tests/test_model.py::test_all_presets_instantiate` |
| `small` | 256 | 4  | 4  | 1024 | Laptop / edge device | `tests/test_model.py::test_all_presets_instantiate` |
| `base`  | 512 | 6  | 8  | 2048 | Mid-range cloud VM | `tests/test_model.py::test_all_presets_instantiate` |
| `large` | 1024| 12 | 16 | 4096 | High-end cloud VM | `tests/test_model.py::test_all_presets_instantiate` |

The test proves each preset builds a model; the dimensions are held to
`foundation_model/config.py` by the doc check; the typical targets are guidance
and have no test.

---

## Features

### 1 · Epistemic Uncertainty (MC-Dropout)

Running *N* stochastic forward passes yields a distribution over predictions.
Total predictive uncertainty is decomposed into:

- **Epistemic** (model uncertainty) = mutual information between weights and
  predictions — high for out-of-distribution inputs.
  (`tests/test_uncertainty.py::test_epistemic_higher_out_of_distribution`
  trains the tiny model on a cycle over 16 tokens and finds it at least ten
  times as uncertain on tokens it never saw;
  `::test_epistemic_is_log_s_when_every_pass_is_sure_of_a_different_token`
  pins the value to log(S) when S confident passes all disagree;
  `::test_epistemic_non_negative` holds the clamp.)
- **Aleatoric** (data uncertainty) = mean entropy of individual MC
  predictions — irreducible noise inherent in the data.
  (`tests/test_uncertainty.py::test_aleatoric_is_mean_of_per_pass_entropies`
  checks the value against per-pass entropies computed by hand;
  `::test_epistemic_is_zero_when_every_pass_agrees` checks that identical
  passes leave the whole of the total in this term.)

```python
from foundation_model import FoundationModel, FoundationModelConfig, compute_uncertainty
import torch

config = FoundationModelConfig.small()
model  = FoundationModel(config)

input_ids = torch.randint(0, config.vocab_size, (1, 64))
result = compute_uncertainty(model, input_ids, n_samples=20)

print("Epistemic:", result["epistemic"].mean().item())
print("Aleatoric:", result["aleatoric"].mean().item())
```

`FoundationModel.predict_with_uncertainty()` is a quicker, separate measure:
it returns the mean logits of the passes and, per token, the variance across
passes of each vocabulary entry's softmax probability, averaged over the
vocabulary. It is not the mutual information above and is on a different
scale; it too is zero when every pass agrees and grows when they disagree.
(`tests/test_model.py::test_predict_with_uncertainty_is_the_variance_of_the_softmax_across_passes`
pins its value on two scripted passes;
`::test_predict_with_uncertainty_is_zero_when_every_pass_agrees` holds the
zero; `::test_predict_with_uncertainty_is_higher_off_the_training_stream`
finds it at least a hundred times higher on tokens the model never saw.)

### 2 · Experience-Driven Continual Learning

An `ExperienceBuffer` stores past inputs weighted by training loss.
The `Trainer` replays these experiences to prevent catastrophic forgetting
(`tests/test_trainer.py::test_replay_keeps_an_earlier_task_after_training_on_another`
trains the tiny model on one token cycle, then on a disjoint one: without
replay the loss on the first climbs back toward guessing; with a stratified
replay step after every new batch it stays at least five times lower, and
the new cycle is still learned).

```python
from foundation_model import FoundationModel, FoundationModelConfig
from foundation_model.trainer import Trainer

model   = FoundationModel(FoundationModelConfig.small())
trainer = Trainer(model, model.config)

for input_ids, labels in my_dataloader:
    trainer.train_step(input_ids, labels)      # auto-stores in buffer
    trainer.replay_step(batch_size=8,
                        strategy="stratified") # replay representative past
```

### 3 · Representative Sub-Sampling

Four samplers prevent large or skewed datasets from dominating training:

| Sampler | Strategy | Proved by |
|---|---|---|
| `StratifiedSampler` | Quantile buckets — equal quota from every priority tier | `tests/test_sampling.py::test_stratified_selects_from_all_strata` |
| `DiversitySampler` | Greedy k-centers — maximise minimum embedding distance | `tests/test_sampling.py::test_diversity_maximises_spread` |
| `UncertaintySampler` | Top-k epistemic uncertainty — most informative examples | `tests/test_sampling.py::test_uncertainty_returns_top_k` |
| `RepresentativeSampler` | Combines diversity + uncertainty in one pass | `tests/test_sampling.py::test_representative_returns_correct_count`, `::test_representative_diversity_fraction_zero` |

```python
from foundation_model import StratifiedSampler, RepresentativeSampler
import torch

# Stratified: equal coverage of easy and hard examples
sampler = StratifiedSampler(n_strata=4)
chosen  = sampler.sample(indices=list(range(10_000)),
                         priorities=loss_per_sample,
                         k=512)

# Combined diversity + uncertainty
rep_sampler = RepresentativeSampler(diversity_fraction=0.5)
chosen = rep_sampler.sample(embeddings=emb,       # [N, D]
                            uncertainties=unc,    # [N]
                            indices=list(range(N)),
                            k=512)
```

Federated clients automatically sub-sample large local datasets before
local training when `max_samples` is passed to `FederatedClient.fit()`
(`tests/test_federated.py::test_client_fit_with_max_samples_subsamples`).

### 4 · Federated Learning

Two aggregation strategies are available:

| Strategy | Description | Proved by |
|---|---|---|
| `"fedavg"` | Classic FedAvg — weight by dataset size | `tests/test_federated.py::test_fedavg_unequal_weights`, `::test_server_weighs_by_dataset_size_under_fedavg_and_by_validation_loss_under_expertise`, `::test_server_fedavg_round` |
| `"expertise"` | Weight by `reputation / validation_loss`; optional Byzantine-robust tail trimming, by expertise weight rather than by parameter values | `tests/test_federated.py::test_server_weighs_by_dataset_size_under_fedavg_and_by_validation_loss_under_expertise`, `::test_server_expertise_round`; reputation is kept per client when `client_ids` is passed, `::test_server_keeps_each_clients_reputation_by_client_id_across_rounds`; `FederatedConfig.trim_fraction` reaches the aggregator, `::test_server_trim_fraction_reaches_the_aggregator`; the trim drops an inflated-reputation contributor and the worst-loss one, `tests/test_voting.py::test_trim_excludes_inflated_reputation_and_worst_loss`; it does not catch a poisoned update at middling weight, `::test_trim_is_by_weight_not_by_parameter_value` |

```python
from foundation_model.federated import FederatedClient, FederatedConfig, FederatedServer

config  = FoundationModelConfig.small()
fed_cfg = FederatedConfig(n_clients=10, strategy="expertise", trim_fraction=0.1)
server  = FederatedServer(config, fed_cfg)
clients = [FederatedClient(i, config) for i in range(10)]

for fl_round in range(num_rounds):
    global_params = server.get_parameters()
    updates, val_losses, client_ids = [], [], []
    for client in clients:
        client.set_parameters(global_params)
        # Large dataset? sub-sample to 256 representative rows per round
        params, n = client.fit(local_ids, local_labels, max_samples=256)
        updates.append((params, n))
        val_losses.append(evaluate(client))
        client_ids.append(client.client_id)
    server.aggregate(updates, val_losses=val_losses, client_ids=client_ids)
```

Under `"expertise"` the server keeps a reputation per client across rounds.
Pass `client_ids` so each reputation follows its client whatever the order
of the list, as when only some clients report in a round; without it the
list position is the identifier, which is right only when every round lists
the same clients in the same order
(`tests/test_federated.py::test_server_keeps_each_clients_reputation_by_client_id_across_rounds`;
a short or repeated `client_ids` is refused,
`::test_server_rejects_client_ids_that_do_not_name_each_update_once`).

### 5 · P2P Gossip Distributed Learning

No central server.  Peers exchange parameters with random neighbours each
round.  With `expertise_weighted=True`, the exchange is biased toward the
better-performing peer — preventing knowledge dilution by many novices.
In peer-to-peer mode a peer's expertise is measured by its most recent
training-batch loss, which `Peer.train_step()` stores as `val_loss` as a
stand-in for validation loss; no held-out set is evaluated.
`tests/test_p2p.py::test_expertise_weighted_gossip_keeps_the_expert_against_many_novices`
shows the effect with one expert and seven novices: after ten rounds the
expert's loss on its task is at least 23 times lower than under uniform
gossip, but the network mean only at least 4.5 times lower (20 seeds, 5 November
2026). The limit: `val_loss` changes only in `train_step`, so a novice that has
absorbed the expert by gossip is still weighted as a novice and is diluted again
by the next novice.

```python
from foundation_model.p2p import P2PNetwork

net = P2PNetwork.create(n_peers=8, model_config=config)

for step in range(1000):
    peer = net.peers[step % len(net.peers)]
    peer.train_step(local_ids, local_labels)
    net.gossip_round(expertise_weighted=True)
```

### 6 · Expertise-Weighted Voting

Any discrete decision (hyperparameter choice, architecture variant,
model update acceptance) can be put to an expertise-weighted vote.
A single expert contributor can legitimately out-weigh a majority of
poorly-performing participants.

```python
from foundation_model.voting import DiscreteVote, ReputationTracker

tracker = ReputationTracker()
# Pre-register contributors with their known validation losses
for cid, loss in zip(contributor_ids, val_losses):
    s = tracker.register(cid)
    s.validation_loss = loss

vote = DiscreteVote(tracker)
winner, scores = vote.tally([
    (expert_id, "option_a"),
    (novice_1,  "option_b"),
    (novice_2,  "option_b"),
])
# winner == "option_a" even though outvoted 2:1
```

---

## Installation

```bash
# CPU (local device)
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e .

# Development (includes pytest)
pip install -e ".[dev]"
```

Install the PyTorch wheel for the machine first, as above. To depend on a release from another project, pin its tag:

```bash
pip install "foundation-model @ git+https://github.com/dermot-r-cochran/foundation-model@v0.1.0"
```

or, in that project's `pyproject.toml`:

```toml
dependencies = ["foundation-model @ git+https://github.com/dermot-r-cochran/foundation-model@v0.1.0"]
```

`v0.1.0` was tagged on 18 November 2026. To depend on a commit after it, put the commit SHA in place of the tag.

---

## Deployment

Every target runs the demo entry point `python -m foundation_model`, which
`DEMO_MODE` steers (`single`, `federated`, `p2p`, or the default `all`); each
mode is run in-process by `tests/test_main.py::test_single_mode_reports_both_uncertainties`,
`::test_federated_mode_runs_both_strategies`, `::test_p2p_mode_runs_uniform_and_expertise`
and `::test_all_mode_is_the_default_and_runs_every_demo`. The `cpu` image
is built and run once (`DEMO_MODE=single`) by the `docker` job in CI on every
push to `main`; the `gpu` image has no test yet.

### Local device (CPU)

```bash
docker build --target cpu -t foundation-model:cpu .
docker run foundation-model:cpu
```

### Cloud VM (GPU)

```bash
docker build --target gpu \
  --build-arg TORCH_EXTRA="--index-url https://download.pytorch.org/whl/cu121" \
  -t foundation-model:gpu .
docker run --gpus all foundation-model:gpu
```

### Docker Compose

```bash
# Single-node demo
docker compose up foundation-model-cpu

# Federated learning demo
docker compose up foundation-model-federated

# P2P gossip demo
docker compose up foundation-model-p2p

# GPU / cloud VM
docker compose up foundation-model-gpu
```

---

## Testing

```bash
pip install -e ".[dev]"
pytest
```

---

## Related

- [swarm](https://github.com/dermot-r-cochran/swarm) (EPISTEME) and [careful-memory](https://github.com/dermot-r-cochran/careful-memory) are the account's other repositories about belief and uncertainty as primitives; they keep beliefs as objects, where this model quantifies its own uncertainty. Neighbouring ideas, independent code.
- How these and the author's other public repositories relate is kept in one map: [RELATED-REPOSITORIES.md](https://github.com/dermot-r-cochran/star-rangers/blob/main/RELATED-REPOSITORIES.md).

---

## License

MIT License — see [LICENSE](LICENSE).