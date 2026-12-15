# check_pipeline.py

"""
Checks that the training pipeline does what the study assumes. Takes a few
minutes on one core. Run it from the repo root after installing, and again
after any change to the agents, the environments or walkers_v5.py:

    python study/check_pipeline.py

1. Update counts   Off-policy agents make one gradient update per environment
                   step once learning has started (it used to be one per 50).
2. Frame stacking  FrameDDPG, and CustomDDPG on an env wrapped in FrameStack,
                   end up with identical network weights from the same seed,
                   so the wrapper stacks exactly as FrameDDPG does.
3. Test episodes   Every round of testing starts from the same states.
4. Normalization   Testing an agent trained on normalized observations gives
                   the same returns as Stablebaselines3's own evaluation.
5. Step counts     Through walkers_v5.py itself: TD3 trains for exactly the
                   steps asked for, PPO overshoots by less than one rollout,
                   and both are recorded.
"""

import csv
import os
import subprocess
import sys
import tempfile
import warnings

# add project root to path so shared packages are importable
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np
import torch

from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from agents.factory import create_agent
from agents.episodes import run_many_episodes, set_seed
from envs.environments import create_env

DOCKING = "CWHDocking-v0"
OFF_POLICY = {"learning_rate": 0.001, "buffer_size": 100000,
              "learning_starts": 1000, "batch_size": 100, "tau": 0.005,
              "gamma": 0.99, "train_freq": 50, "gradient_steps": -1,
              "action_noise": 0.1}

def make_agent(agent_type, settings, seed=0, **env_options):
    set_seed(seed)
    env = create_env(env_type=DOCKING, quiet=True, **env_options)
    env.reset(seed=seed)
    agent = create_agent(agent_type=agent_type, env=env,
                         param_settings=dict(settings), seed=seed)
    return agent, env

def check_update_counts():
    # count the updates of CustomDDPG by wrapping its update function
    agent, _ = make_agent("customddpg", OFF_POLICY)
    counted = {"updates": 0}
    update_critic = agent._update_critic
    def counting_update(*batch):
        counted["updates"] += 1
        return update_critic(*batch)
    agent._update_critic = counting_update
    for _ in range(3):
        agent.learn(total_timesteps=1000)   # three calls, as walkers_v5.py makes
    assert agent.num_timesteps == 3000
    assert counted["updates"] == 2000, counted

    # Stablebaselines3 keeps its own count
    agent, _ = make_agent("td3", OFF_POLICY)
    agent.learn(total_timesteps=1000)
    for _ in range(2):
        agent.learn(total_timesteps=1000, reset_num_timesteps=False)
    assert agent.num_timesteps == 3000
    assert agent._n_updates == 2000, agent._n_updates

    return "CustomDDPG and TD3: 2,000 updates in the 2,000 steps after learning started"

def check_frame_stacking():
    settings = dict(OFF_POLICY, learning_starts=500)
    own_stack, _ = make_agent("frameddpg", dict(settings, stack_size=4),
                              pomdp_type="remove_velocity")
    own_stack.learn(total_timesteps=2000)
    wrapped, _ = make_agent("customddpg", settings,
                            pomdp_type="remove_velocity", stack_size=4)
    wrapped.learn(total_timesteps=2000)
    for ours, theirs in zip(own_stack.actor.parameters(),
                            wrapped.actor.parameters()):
        assert torch.equal(ours, theirs)
    for ours, theirs in zip(own_stack.critic.parameters(),
                            wrapped.critic.parameters()):
        assert torch.equal(ours, theirs)
    return "FrameDDPG and CustomDDPG + FrameStack: identical weights after 2,000 steps"

def check_test_episodes():
    env = create_env(env_type=DOCKING, quiet=True, pomdp_type="outage")
    rounds = []
    for _ in range(2):
        env.reset(seed=10_000)
        starts = []
        for _ in range(5):
            _, info = env.reset()
            starts.append(info["state"].copy())
        rounds.append(np.array(starts))
    assert np.array_equal(rounds[0], rounds[1])
    assert not np.array_equal(rounds[0][0], rounds[0][1])
    return "two rounds of testing: the same five starting states, all different from each other"

def check_normalization():
    settings = {"normalize": True, "n_steps": 512, "batch_size": 64,
                "policy_kwargs": {"activation_fn": "relu",
                                  "net_arch": {"pi": [64, 64], "vf": [64, 64]}}}
    agent, _ = make_agent("ppo", settings)
    agent.learn(total_timesteps=4096)
    assert agent.get_vec_normalize_env() is not None

    # our testing: a plain env, observations normalized by run_episode()
    test_env = create_env(env_type=DOCKING, quiet=True)
    test_env.reset(seed=10_000)
    infos = []
    run_many_episodes(agent, test_env, num_episodes=5, agent_type="ppo",
                      episode_infos=infos)
    ours = [float(info["episode"]["r"]) for info in infos]

    # Stablebaselines3's testing: an env wrapped like the training env,
    # holding the agent's statistics and not updating them
    sb3_env = VecNormalize(DummyVecEnv([lambda: create_env(env_type=DOCKING, quiet=True)]),
                           training=False, norm_reward=False)
    sb3_env.obs_rms = agent.get_vec_normalize_env().obs_rms
    sb3_env.seed(10_000)
    sb3_env.reset()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")   # "not wrapped with a Monitor": intended
        theirs, _ = evaluate_policy(agent, sb3_env, n_eval_episodes=5,
                                    deterministic=True,
                                    return_episode_rewards=True)
    assert np.allclose(ours, theirs, rtol=1e-5, atol=1e-5), (ours, theirs)

    # and without the normalization the returns differ, so the check has teeth
    test_env.reset(seed=10_000)
    statistics = agent.get_vec_normalize_env()
    agent.get_vec_normalize_env = lambda: None
    raw_infos = []
    run_many_episodes(agent, test_env, num_episodes=5, agent_type="ppo",
                      episode_infos=raw_infos)
    agent.get_vec_normalize_env = lambda: statistics
    raw = [float(info["episode"]["r"]) for info in raw_infos]
    assert not np.allclose(ours, raw, rtol=1e-3)

    return ("PPO with normalized observations: our five test returns match "
            "Stablebaselines3's evaluation")

def check_step_counts():
    with tempfile.TemporaryDirectory() as out:
        results = {}
        for agent, params in (("td3", "td3_params.json"),
                              ("ppo", "docking_ppo_params.json")):
            subprocess.run([sys.executable, "training/walkers_v5.py",
                            "-a", agent, "-e", DOCKING,
                            "-f", f"param_files/{params}",
                            "--seeds", "0", "-i", "3000", "-j", "3000",
                            "-k", "2", "-m", "9000", "-q", "--no_save",
                            "--run_name", agent, "--output_dir", out],
                           cwd=ROOT, check=True, capture_output=True)
            with open(f"{out}/training_runs/{agent}/evaluations.csv") as f:
                results[agent] = [(int(row["asked_steps"]), int(row["steps"]))
                                  for row in csv.DictReader(f)]
    assert results["td3"] == [(3000, 3000), (6000, 6000), (9000, 9000)], results["td3"]
    rollout = 2048   # n_steps in docking_ppo_params.json
    assert [asked for asked, _ in results["ppo"]] == [3000, 6000, 9000]
    assert all(0 <= own - asked < rollout for asked, own in results["ppo"]), results["ppo"]
    return (f"TD3 stopped at {[own for _, own in results['td3']]}, "
            f"PPO at {[own for _, own in results['ppo']]} for 3000, 6000, 9000 asked")

def main():
    torch.set_num_threads(1)
    checks = [("update counts", check_update_counts),
              ("frame stacking", check_frame_stacking),
              ("test episodes", check_test_episodes),
              ("normalization", check_normalization),
              ("step counts", check_step_counts)]
    for name, check in checks:
        print(f"{name:<15} ok: {check()}")
    print("All checks passed.")

if __name__ == "__main__":
    main()
