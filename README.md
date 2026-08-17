# Symbolic equation-solving environment (TMLR 2026)

Environment, benchmark datasets, and terminal verification code for:

> Kevin P. O'Keeffe. **Reinforcement Learning for Symbolic Equation Solving.**
> *Transactions on Machine Learning Research*, 2026.
> <https://openreview.net/forum?id=JlC5BJiikD>

This is an **environment and benchmark release**. It contains everything needed to
instantiate the MDP the paper studies, to inspect the action space, and to check
solutions under the paper's terminal criterion. It does **not** contain the trained
agent — see [Scope](#scope-what-is-and-is-not-here) below.

---

## Install

```bash
pip install -r requirements.txt
python examples/smoke_test.py       # run from the repository root
```

`torch` and `torch_geometric` are required only by the graph observation modes
(`state_rep="graph"`); the integer encodings used for most experiments do not
depend on them, but the module imports them at load time.

Expected output: the environment builds on a closed and a restricted-open dataset,
prints the dynamic action set, exercises the change-of-variables macroaction, and
reports several **verified** solves found by a seeded random policy.

## Quick start

```python
from envs.env_multi_eqn import multiEqn

# closed equations
env = multiEqn(gen="abel_level1", state_rep="integer_1d")

# restricted-open: enables the change-of-variables macroaction
env = multiEqn(gen="mixed_v2_easy", state_rep="integer_1d",
               use_cov=True, max_cov_apps=3)

obs, info = env.reset()
obs, reward, terminated, truncated, info = env.step(action_index)

info["is_solved"]              # set only by the terminal check
info["traj_act"], info["traj_obs"]   # the replayable trace
```

The action set is **re-derived from the state at every step**: `env.actions` is the
list of legal (operation, sub-expression) pairs for the current equation, and
`info["action_mask"]` is the corresponding mask. Action indices are meaningful only
relative to the current state.

## Datasets

`equation_templates/` holds the exact train/test splits used in the paper, plus the
generation script (`build.py`) where one exists.

| directory | paper name | role |
|---|---|---|
| `mixed_v2_easy` | `open_small` | restricted-open headline benchmark (916 train / 91 test) |
| `mixed_v2_large` | `open_large` | 10× scale; the bimodality analysis (10,000 / 1,000) |
| `mixed_v2_small` | `small` | closed |
| `poesia` | `poesia` / CommonCore | closed, ConPoLe comparison |
| `cov_v2_large` | `cov_large` | the four CoV families, separately |
| `abel_level1/2/3` | `abel_level1/2/3` | closed difficulty tiers; `level3` is the hardest |

The four restricted-open families (quadratic, cubic, quartic, exponential) are each
restricted to forms admitting a known closed-form depression substitution; generic
instances that admit no such substitution are excluded by construction. See the
paper, Section 4.2.1.

## Scope: what is and is not here

**Included** — the environment (`envs/env_multi_eqn.py`): the MDP, the dynamic
action space and legal-action mask, the change-of-variables macroaction and its
nesting cap, the curriculum / success-replay / constant-relabel machinery, the
UCB learning-progress curriculum, the observation encoders, and the **terminal
verification check** that defines "solved" in the paper. Plus the datasets above.

**Not included** — the agent: the TreeMLP policy/value network, the GCN/GraphSAGE
baselines, the PPO training loop, launch scripts, and trained checkpoints.

Consequence, stated plainly: this release lets you **reimplement** the method and
**reuse or re-score** the benchmark, and it lets you verify what the paper counts as
a solution. It does **not** let you reproduce the reported seeds exactly. The paper's
Reproducibility Statement says the same thing.

`utils/utils_env.py` here is a subset of the monorepo module of the same name — the
22 top-level names the environment actually calls, copied verbatim. The feature
extractors that lived alongside them are part of the agent and were removed.

## Provenance

See `PROVENANCE.txt` for the source revision. Note that the environment file was
taken from the working tree rather than from the tagged commit, because the UCB
learning-progress curriculum reported in the paper (contribution (c)) had not been
committed at the time the results were produced.

## Citation

```bibtex
@article{okeeffe2026rlsymbolic,
  title   = {Reinforcement Learning for Symbolic Equation Solving},
  author  = {O'Keeffe, Kevin P.},
  journal = {Transactions on Machine Learning Research},
  year    = {2026},
  url     = {https://openreview.net/forum?id=JlC5BJiikD}
}
```

## License

MIT — see `LICENSE`.
