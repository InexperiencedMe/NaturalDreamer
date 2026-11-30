# Dreamer-SAC (a NaturalDreamer fork)

This repository is a fork of [**NaturalDreamer**](https://github.com/InexperiencedMe/NaturalDreamer), a simple and clean PyTorch implementation of [DreamerV3](https://arxiv.org/abs/2301.04104).
In this fork we implement **Dreamer-SAC** ([Li et al., 2026](https://arxiv.org/abs/2608.10386)). Dreamer-SAC keeps the DreamerV3 world model and replaces its on-policy imagination actor-critic with **off-policy Soft Actor-Critic** trained directly in the latent space.

🚧 **Status: work in progress.** The DreamerV3 learner inherited from upstream works. The Dreamer-SAC learner is under development. The plan is to keep both, selected by a config switch, so DreamerV3 remains available as a baseline.

## What is Dreamer-SAC?

DreamerV3 learns a Recurrent State-Space Model (RSSM) from real experience and then trains its actor and critic **only on imagined trajectories** produced by that model. Because the actor-critic is on-policy, it cannot reuse real transitions collected by earlier policies. It also trusts the model over long imagination horizons, where prediction errors accumulate (model bias).

Dreamer-SAC keeps the same world model but trains the behavior with SAC, which is off-policy. That lets it learn from **both** sources at once:

1. **Real transitions.** A batch of real sequences is sampled from the replay buffer. It trains the world model as usual, and the inferred posterior latent states `s_t`, together with the *real* actions, rewards and termination flags, become SAC transitions with a standard **1-step** soft TD target.
2. **Short imagined rollouts.** From **every** posterior state, the current policy rolls the learned dynamics forward for a short horizon `H` (5 in the paper). These transitions use an **n-step** soft target that sums the predicted rewards up to the end of the rollout and then bootstraps from the target critics. The real-to-imagined ratio is therefore always `1:H`, with no extra mixing hyperparameter. Imagined data is regenerated at every step and discarded after the update.

The critic and actor are then updated on the union of both sets, with twin Q-networks, Polyak-averaged target networks and an automatically tuned entropy temperature α. World-model gradients are never affected by the SAC losses: rollout start states are detached.

The paper reports an inverted-U relationship between rollout horizon and performance. With `H = 0` (real data only) the agent fails to learn, short horizons work best, and long horizons degrade because of model bias. It also reports that n-step targets on imagined data beat 1-step ones.

## DreamerV3 vs Dreamer-SAC

| Aspect | DreamerV3 (upstream code) | Dreamer-SAC |
|---|---|---|
| World model | RSSM with categorical latents, decoder, reward and continue heads | Same RSSM, trained the same way on real sequences |
| Policy optimization | On-policy actor-critic | Off-policy **Soft Actor-Critic** in latent space |
| Behavior training data | Imagined trajectories only (horizon 15) | **Real** latent transitions plus **short** imagined rollouts (horizon 5), ratio 1:H |
| Critic | State value `V(s)` | **Twin `Q(s, a)`** with **target networks** (Polyak τ = 0.005) |
| Critic target | λ-return (λ = 0.95) | Real data: **1-step** soft TD target. Imagined data: **n-step** soft TD target up to the rollout end |
| Actor gradient | REINFORCE with return-normalized advantages | **Reparameterized** gradient through `min_i Q_i(s, a)` |
| Exploration | Fixed entropy bonus η = 3·10⁻⁴ | Maximum-entropy objective with **learned temperature α** (target entropy −\|A\|) |
| Return normalization | Percentile-based (5th–95th) EMA scaling | Not needed |
| Real rewards/actions in policy learning | No | Yes |
| Reward model | Single head | Paper: three heads for driving (efficiency and lane, MSE; terminal, symlog-twohot CE) |
| Observations (paper setting) | Images | Image plus vector (LiDAR and ego state), encoded with CNN + MLP |
| Discount γ | 0.997 | 0.99 |

The Dreamer-SAC paper evaluates on the MetaDrive autonomous-driving simulator. This fork first targets the environment already supported upstream (CarRacing-v3), where both learners can be compared directly.

## How to use it

1. Clone the repo
2. Install `requirements.txt`
3. Run `main.py`, which currently trains the DreamerV3 learner:

```bash
python main.py --config car-racing-v3.yml
```

For the available options, see `main.py` and the files in `configs/`. A config switch (`algorithm: dreamer | dreamer-sac`) and a dedicated Dreamer-SAC config are planned.

Note: The code is developed and tested on Linux only.

## Upstream DreamerV3 baseline

Upstream NaturalDreamer solves CarRacing-v3 with the DreamerV3 learner (moving average of 10 values, x-axis in gradient steps, roughly 10 environment steps per gradient step):

<p align="center">
<img src="additionalMaterials/CarRacing-v3.jpg"/>
</p>

To learn how the DreamerV3 part works, see the upstream author's [tutorial](https://www.youtube.com/watch?v=viXppDhx4R0), which covers the paper, diagrams and code from this repo.

## Roadmap

- [ ] Fix base issues: reward/termination alignment in world-model training, splitting `terminated` from `truncated`, continuation predictor, episode boundaries in sampled sequences, buffer rewrite
- [ ] Shared world model with two behavior learners (DreamerV3 / Dreamer-SAC), selected by config
- [ ] SAC components: reparameterized tanh-Gaussian actor, twin Q and target networks, learned α
- [ ] Hybrid real and imagined replay with 1-step (real) and n-step (imagined) targets
- [ ] Step-wise environment interaction
- [ ] CarRacing-v3 comparison: Dreamer-SAC vs DreamerV3
- [ ] Rollout-horizon sweep and the ablations from the paper
- [ ] (Optional) MetaDrive setting with multimodal observations and multi-objective reward heads

## Citation

If you use this code, please cite the Dreamer-SAC paper:

```bibtex
@article{li2026dreamersac,
  title   = {Dreamer-SAC: Off-Policy Learning in Latent World Models for Sample-Efficient Autonomous Driving},
  author  = {Li, Jiazhuo and Cao, Linjiang and Liu, Qi and Xiong, Xi},
  journal = {arXiv preprint arXiv:2608.10386},
  year    = {2026}
}
```

The algorithms it builds on:

```bibtex
@article{hafner2025dreamerv3,
  title   = {Mastering diverse control tasks through world models},
  author  = {Hafner, Danijar and Pasukonis, Jurgis and Ba, Jimmy and Lillicrap, Timothy},
  journal = {Nature},
  volume  = {640},
  number  = {8059},
  pages   = {647--653},
  year    = {2025}
}

@inproceedings{haarnoja2018sac,
  title     = {Soft Actor-Critic: Off-Policy Maximum Entropy Deep Reinforcement Learning with a Stochastic Actor},
  author    = {Haarnoja, Tuomas and Zhou, Aurick and Abbeel, Pieter and Levine, Sergey},
  booktitle = {International Conference on Machine Learning},
  pages     = {1861--1870},
  year      = {2018}
}
```

## Acknowledgements

This fork is built on [NaturalDreamer](https://github.com/InexperiencedMe/NaturalDreamer). All credit for the clean DreamerV3 implementation goes to its author.

The upstream author in turn credits:

- [SimpleDreamer](https://github.com/kc-ml2/SimpleDreamer), the cleanest DreamerV1 implementation they found.
- [SheepRL DreamerV3](https://github.com/Eclectic-Sheep/sheeprl), a performant DreamerV3 they studied for its many small performance tricks.
- [Cameron Redovian](https://github.com/naivoder), whose parallel DreamerV3 work helped clarify how the prior and posterior nets cooperate.
