# noise_check.py

"""
Tests saved PPO and RecurrentPPO docking agents twice on the study's test
episodes: with the policy's exploration noise switched off, which is how the
study tests, and with it on, which is how the agent was trained.

    python study/noise_check.py gateB --only dock_novel      # every saved agent of a stage
    python study/noise_check.py gateB__dock_novel__ppo_stack__lostpen_fixchange__s0

Why it matters: an agent that is shown its previous command is trained on
commands that carry the noise and tested on commands that do not. If its
policy has come to lean on that input, the two tests disagree, and the
study's test (noise off) understates what the agent does in training. An
agent that is not shown its previous command should score about the same
both ways. A large gap between the two columns is the thing to look for.

Each run of the study saves its best agent of every tenth test to
<output_dir>/saved_agents/<run name>/, next to its normalization statistics.
That agent is what is tested here, on the same 100 episodes as in training
(the first number of a row should match that test's row in the run's
evaluations.csv). Nothing is trained and nothing in the run's folder changes.
The table is also written to <output_dir>/summary/noise_check.csv.

Agents other than PPO and RecurrentPPO are skipped: their exploration noise
is added outside the policy.
"""

import argparse
import csv
import glob
import json
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

import numpy as np
import torch
from sb3_contrib import RecurrentPPO
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from envs.environments import DOCKING_ENV, create_env

LOADERS = {"ppo": PPO, "rppo": RecurrentPPO}

def saved_runs(names, output_dir):
    """Run names with a saved agent: each name is a run or the stage that starts run names."""
    found = []
    for name in names:
        folders = sorted(glob.glob(os.path.join(output_dir, "saved_agents", name))
                         + glob.glob(os.path.join(output_dir, "saved_agents", name + "__*")))
        found += [os.path.basename(folder) for folder in folders]
    return list(dict.fromkeys(found))

def load(run, output_dir):
    """Returns the saved agent of a run, its normalizer, a test env built like the run's, and notes."""
    with open(os.path.join(output_dir, "training_runs", run, "details.json")) as f:
        details = json.load(f)
    agent_type = details["agent_type"]
    if agent_type not in LOADERS:
        return None, f"{agent_type} agents are not covered"
    if details["env_type"] != DOCKING_ENV:
        return None, "not a docking run"
    zips = sorted(glob.glob(os.path.join(output_dir, "saved_agents", run, "agent*", "ver_*.zip")))
    if not zips:
        return None, "no saved agent"

    env = create_env(env_type=details["env_type"], quiet=True,
                     pomdp_type=details["pomdp_type"],
                     stack_size=details["stack_size"],
                     prev_action=(None if details.get("prev_action") is None
                                  else details["prev_action"] == "on"),
                     docking_options={"outage_length": details["outage_length"],
                                      "fix_change": details["fix_change"],
                                      "lost_penalty": details["lost_penalty"],
                                      "crash_ends_episode": details["crash_rule"]})
    agent = LOADERS[agent_type].load(zips[0], device="cpu")
    stats = os.path.join(os.path.dirname(zips[0]), "vecnormalize.pkl")
    normalizer = None
    if os.path.exists(stats):
        normalizer = VecNormalize.load(stats, DummyVecEnv([lambda: env]))
        normalizer.training = False

    test = int(os.path.basename(zips[0])[len("ver_"):-len(".zip")])
    steps = details["num_train"] + (test - 1) * details["training_interval"]
    recorded = None
    with open(os.path.join(output_dir, "training_runs", run, "evaluations.csv")) as f:
        for row in csv.DictReader(f):
            if int(row["test"]) == test - 1:
                recorded = float(row["docked"])
    shown = "on" if previous_command_shown(env) else "off"
    return dict(agent=agent, normalizer=normalizer, env=env, recurrent=agent_type == "rppo",
                test_seed=details["test_seeds"][0], steps=steps, recorded=recorded,
                previous_command=shown,
                noise=float(np.exp(agent.policy.log_std.detach().numpy()).mean())), None

def previous_command_shown(env):
    """Whether the docking env under these wrappers appends the previous command."""
    while env is not None:
        if hasattr(env, "prev_action") and hasattr(env, "fix_change"):
            return bool(env.prev_action)
        env = getattr(env, "env", None)
    return False

def test(loaded, episodes, noise):
    """The study's test episodes, with (noise=True) or without the policy's exploration noise."""
    agent, normalizer, env = loaded["agent"], loaded["normalizer"], loaded["env"]
    torch.manual_seed(0)
    env.reset(seed=loaded["test_seed"])       # as test_agent() does, so the episodes are the study's
    outcomes, returns = [], []
    for _ in range(episodes):
        obs, info = env.reset()
        state, start, done = None, np.array([True]), False
        while not done:
            seen = obs if normalizer is None else normalizer.normalize_obs(obs)
            if loaded["recurrent"]:
                action, state = agent.predict(seen, state=state, episode_start=start,
                                              deterministic=not noise)
            else:
                action, _ = agent.predict(seen, deterministic=not noise)
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            start = np.array([done])
        outcomes.append(info["outcome"]["status"])
        returns.append(float(info["episode"]["r"]))
    return {"docked": outcomes.count("docked") / episodes,
            "lost": outcomes.count("lost") / episodes,
            "timeout": outcomes.count("timeout") / episodes,
            "mean_return": float(np.mean(returns))}

def main():
    parser = argparse.ArgumentParser(description="Test saved docking agents with and without exploration noise.")
    parser.add_argument("names", nargs="+", help="stage names (gateB, ...) or run names")
    parser.add_argument("--only", nargs="+", default=[], metavar="TEXT",
                        help="keep the runs whose name contains every TEXT")
    parser.add_argument("--skip", nargs="+", default=[], metavar="TEXT",
                        help="leave out the runs whose name contains any TEXT")
    parser.add_argument("--output_dir", default="outputs", help="the --output_dir of the runs (default outputs)")
    parser.add_argument("--episodes", type=int, default=100, help="test episodes per agent and test (default 100)")
    args = parser.parse_args()

    os.chdir(REPO)
    torch.set_num_threads(1)
    runs = [run for run in saved_runs(args.names, args.output_dir)
            if all(text in run for text in args.only) and not any(text in run for text in args.skip)]
    if not runs:
        print("No saved agents found under", os.path.join(args.output_dir, "saved_agents"))
        return

    width = max(len(run) for run in runs)
    print(f"{'run':<{width}}  saved at  prev.cmd  noise  | noise off: docked lost timeout return"
          f" | noise on: docked lost timeout return")
    rows = []
    for run in runs:
        loaded, why = load(run, args.output_dir)
        if loaded is None:
            print(f"{run:<{width}}  skipped: {why}")
            continue
        off, on = test(loaded, args.episodes, noise=False), test(loaded, args.episodes, noise=True)
        print(f"{run:<{width}}  {loaded['steps']:>8,}  {loaded['previous_command']:>8}  {loaded['noise']:5.2f}"
              f"  | {off['docked']:17.2f} {off['lost']:4.2f} {off['timeout']:7.2f} {off['mean_return']:6.0f}"
              f" | {on['docked']:16.2f} {on['lost']:4.2f} {on['timeout']:7.2f} {on['mean_return']:6.0f}")
        rows.append({"run": run, "saved_at_steps": loaded["steps"],
                     "previous_command_shown": loaded["previous_command"],
                     "policy_noise": round(loaded["noise"], 4),
                     "docked_recorded_in_training": loaded["recorded"],
                     **{f"{key}_noise_off": value for key, value in off.items()},
                     **{f"{key}_noise_on": value for key, value in on.items()}})
        loaded["env"].close()

    if rows:
        summary = os.path.join(args.output_dir, "summary")
        os.makedirs(summary, exist_ok=True)
        with open(os.path.join(summary, "noise_check.csv"), "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"\n{len(rows)} agents tested on {args.episodes} episodes each way; "
              f"table in {os.path.join(summary, 'noise_check.csv')}")
        print("'noise' is the policy's standard deviation per axis; 'saved at' is the training step of the saved agent.")

if __name__ == "__main__":
    main()
