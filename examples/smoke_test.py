#!/usr/bin/env python3
"""Smoke test: build the environment, step it, and exercise the terminal check.

Run from the repository root:

    python examples/smoke_test.py

This is the reproducibility entry point. It does not train anything and does
not need a GPU; it demonstrates the MDP, the dynamic action space, the
change-of-variables macroaction, and -- most importantly -- the terminal
verification criterion that defines "solved" in the paper (Section 3).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from envs.env_multi_eqn import multiEqn


def show(title):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def main():
    # ---------------------------------------------------------------- closed
    show("1. Closed equations (open_small's closed tier: abel_level1)")
    env = multiEqn(gen="abel_level1", state_rep="integer_1d", verbose=False)
    obs, info = env.reset()
    print("main equation      :", env.main_eqn)
    print("observation shape  :", getattr(obs, "shape", type(obs)))
    print("legal actions now  :", len(env.actions))
    print("example actions    :", [str(a) for a in env.actions[:5]])

    obs, reward, terminated, truncated, info = env.step(0)
    print("after one step     : lhs =", env.lhs, " rhs =", env.rhs)
    print("reward             :", reward, " terminated:", terminated)

    # ------------------------------------------------------ restricted-open
    show("2. Restricted-open with the CoV macroaction (open_small)")
    env = multiEqn(gen="mixed_v2_easy", state_rep="integer_1d",
                   use_cov=True, max_cov_apps=3, verbose=False)
    obs, info = env.reset()
    print("main equation      :", env.main_eqn)
    print("legal actions      :", len(env.actions))
    cov = [str(a) for a in env.actions if "cov" in str(a).lower()]
    print("CoV actions present:", cov if cov else "(none in this state)")

    # ------------------------------------------------- terminal verification
    show("3. Terminal verification -- what 'solved' means (paper Section 3)")
    print("The criterion: the tracked lhs is the solve variable, the rhs is")
    print("free of it, and the candidate root verifies to zero on substitution")
    print("into the active equation. One root, not the solution set.\n")

    # A seeded *random* policy is enough to solve some level-1 equations, which
    # is all we need to exercise the terminal check without shipping a network.
    np.random.seed(0)
    env = multiEqn(gen="abel_level1", state_rep="integer_1d", verbose=False)

    solved, episodes = 0, 0
    while solved < 3 and episodes < 400:
        env.reset()
        episodes += 1
        for _ in range(12):
            if not env.actions:
                break
            obs, reward, terminated, truncated, info = env.step(
                np.random.randint(len(env.actions)))
            if terminated or truncated:
                if info.get("is_solved"):
                    solved += 1
                    print("  solved : %-12s ->  %s = %s   (%d steps)"
                          % (env.main_eqn, env.lhs, env.rhs,
                             len(info.get("traj_act", []))))
                break

    print("\n%d verified solves in %d random-policy episodes." % (solved, episodes))
    print("Each carries a replayable trace: info['traj_act'] / info['traj_obs'],")
    print("and info['is_solved'] is set only by the terminal check itself --")
    print("never by reaching a step limit or by the reward being positive.")

    show("OK -- environment, action space, CoV macroaction, and terminal "
         "check all load and run.")


if __name__ == "__main__":
    main()
