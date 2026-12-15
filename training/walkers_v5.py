# walkers_v5.py

import array
import platform
import time

import numpy as np
from datetime import datetime as dt
import sys
import os
import shutil

# add project root to path so shared packages are importable
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tqdm import tqdm

import torch
import gymnasium as gym
import stable_baselines3

from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.logger import configure
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from training.config import read_command
from agents.factory import create_agent, save_agent
from agents.factory import read_params_file, save_normalization
from agents.episodes import run_many_episodes, set_seed
from envs.environments import create_env, DOCKING_ENV
from envs.docking_env import summarize_outcomes
from training.write_output import write_output, run_is_finished

def test_agent(agent,
               test_env,
               agent_type: str = None,
               num_test: int = 10,
               test_seed: int = 10_000,
               discount: bool = False,
               ):
    """
    Runs one round of testing.

    The test env is reseeded first, so every round of testing (and
    every agent given the same test seed) runs the same episodes.

    Returns the average returns the way run_many_episodes() does, and
    a dictionary of what else was measured: the spread and length of
    the episodes and, on the docking env, how the episodes ended.
    """

    test_env.reset(seed=test_seed)
    # run_many_episodes() handles resetting
    episode_infos = []
    ep_eval_avg = run_many_episodes(agent,
                                    test_env,
                                    num_episodes=num_test,
                                    agent_type=agent_type,
                                    discount=discount,
                                    episode_infos=episode_infos,
                                    )

    # non-discounted returns and lengths of the test episodes
    returns = [float(info["episode"]["r"]) for info in episode_infos]
    lengths = [float(info["episode"]["l"]) for info in episode_infos]
    measured = {"mean_return": np.mean(returns),
                "std_return": np.std(returns),
                "min_return": np.min(returns),
                "max_return": np.max(returns),
                "mean_length": np.mean(lengths),
                }

    # docking episodes also report how they ended
    outcomes = [info["outcome"] for info in episode_infos
                if "outcome" in info]
    measured.update(summarize_outcomes(outcomes))

    return ep_eval_avg, measured

def main() -> None:
    """
    Runs walkers_v5.py.
    """

    # read in the options from the command line
    args = read_command(sys.argv[1:])
    start_time = time.time()

    # limit PyTorch's CPU threads (several runs usually share a machine)
    torch.set_num_threads(args.threads)

    # filename format: {agent_type}_{env_type}_{ispomdp}_{datetime}/...
    # parse: agent_type, env_type, env_type_short, and ispomdp
    if args.load_agent:
        filename = args.load_agent.split("/")[-3]
        parts = filename.split("_")
        agent_type = parts[0]
        env_type_short = parts[1]
        ispomdp = parts[2]
    else:
        agent_type = args.agent_type.lower()
        env_type_short = args.env_type.split("-")[0].lower()
        ispomdp = "pomdp" if args.pomdp_type is not None else "mdp"

    # create output filename
    current_datetime = dt.now().strftime("%Y-%m-%d_%H-%M-%S")
    if args.hyperparameters_file and "tuned" in args.hyperparameters_file:
        tuned_prefix = "tuned_"
    else:
        tuned_prefix = ""
    output_filename = f"{tuned_prefix}{agent_type}_{env_type_short}_{ispomdp}_{current_datetime}"

    # a given name replaces the generated one
    if args.run_name is not None:
        output_filename = args.run_name

    # nothing to do if this run was already completed
    if args.skip_finished and run_is_finished(output_filename,
                                               args.output_dir):
        print(f"Run '{output_filename}' has already finished. Skipping.")
        return

    # ensure output directory structure exists
    for subdir in ("saved_agents", "eval_callbacks", "training_runs", "videos"):
        os.makedirs(f"{args.output_dir}/{subdir}", exist_ok=True)

    # set the seeds (they are no longer drawn at random, so that a
    # run can be repeated and every agent type gets the same seeds)
    # first half for training, second half for testing
    if args.seeds is not None:
        args.num_agent_env_pairs = len(args.seeds)
        train_seeds = list(args.seeds)
    else:
        train_seeds = list(range(args.num_agent_env_pairs))
    seeds = array.array("i",
                        train_seeds +
                        [args.test_seed] * args.num_agent_env_pairs,
                        )

    # note the train seeds and test seeds
    train_seeds = seeds[:len(seeds)//2]
    test_seeds = seeds[len(seeds)//2:]

    # read the hyperparameters here so they are recorded with the run
    if args.hyperparameters_file is not None:
        param_settings = read_params_file(args.hyperparameters_file)
    else:
        param_settings = {}

    # frame stacking: FrameDDPG keeps its own stack of observations,
    # every other agent gets an env that stacks them
    is_custom = agent_type == "customddpg" or agent_type == "frameddpg"
    if agent_type == "frameddpg":
        if args.stack_size is not None:
            param_settings["stack_size"] = args.stack_size
        env_stack_size = None
    else:
        env_stack_size = args.stack_size

    # how every env of this run is built (training, testing, callback)
    env_options = {"pomdp_type": args.pomdp_type,
                   "stack_size": env_stack_size,
                   "prev_action": (None if args.prev_action is None
                                   else args.prev_action == "on"),
                   }
    if args.env_type == DOCKING_ENV:
        env_options["docking_options"] = {
            "outage_length": args.outage_length,
            "fix_change": args.fix_change,
            "lost_penalty": args.lost_penalty,
            "crash_ends_episode": args.crash_rule,
        }

    # note the details of this program run
    details = {"current_datetime": current_datetime,
               "run_name" : output_filename,
               "finished" : False,
               "seeds" : list(seeds),
               "train_seeds" : list(train_seeds),
               "test_seeds" : list(test_seeds),
               "agent_type" : args.agent_type,
               "load_agent" : args.load_agent,
               "env_type" : args.env_type,
               "pomdp_type" : args.pomdp_type,
               "hyperparameters_file" : args.hyperparameters_file,
               "hyperparameters" : dict(param_settings),
               "num_agent_env_pairs" : args.num_agent_env_pairs,
               "num_train" : args.num_train,
               "training_interval" : args.training_interval,
               "num_test" : args.num_test,
               "max_steps" : args.max_steps,
               "quiet" : args.quiet,
               "discount" : args.discount,
               "no_save" : args.no_save,
               "save_video" : args.save_video,
               "trackbodyid" : args.trackbodyid,
               "stack_size" : args.stack_size,
               "prev_action" : args.prev_action,
               "outage_length" : args.outage_length,
               "fix_change" : args.fix_change,
               "lost_penalty" : args.lost_penalty,
               "crash_rule" : args.crash_rule,
               "eval_callback" : args.eval_callback,
               "threads" : args.threads,
               "command" : " ".join(sys.argv),
               "versions" : {"python": sys.version.split()[0],
                             "numpy": np.__version__,
                             "torch": torch.__version__,
                             "gymnasium": gym.__version__,
                             "stable_baselines3": stable_baselines3.__version__,
                             },
               # where the run was made: the study may be spread over machines
               "machine" : {"host": platform.node(),
                            "system": platform.platform(),
                            "cuda_visible": torch.cuda.is_available(),
                            },
               }

    # prepare array to hold averages of each agent
    num_entries = (args.max_steps - args.num_train) // \
            args.training_interval + 1
    all_agent_avgs = np.zeros([args.num_agent_env_pairs, num_entries],
                              dtype=float,
                              )

    # the number of steps each agent had really trained for at each
    # round of testing, read from the agent's own counter (PPO and
    # RPPO only stop at the end of a rollout, so they can run past
    # the number of steps they were asked for)
    all_agent_steps = np.zeros([args.num_agent_env_pairs, num_entries],
                               dtype=int,
                               )

    # one row per round of testing, for evaluations.csv
    eval_rows = []

    # track the best agent and version across all agents
    best_score = -np.inf
    best_save_path = None

    # train and test agents one at a time
    for i in range(len(seeds) // 2):

        # create and seed packages, environment, and agent
        set_seed(seeds[i])
        env = create_env(env_type=args.env_type,
                         quiet=args.quiet,
                         **env_options,
                         )
        env.reset(seed=seeds[i])
        agent = create_agent(agent_type=agent_type,
                             load_agent=args.load_agent,
                             env=env,
                             param_settings=param_settings,
                             seed=seeds[i],
                             )

        # change where rollout output from stable_baselines3 logger goes
        agent.set_logger(configure(None, []))

        # set up paths for callbacks
        saved_agents_path = (f"{args.output_dir}/saved_agents/"
                           f"{output_filename}/"
                           f"agent{i}_seed{seeds[i]}/")
        evalcallback_path = (f"{args.output_dir}/eval_callbacks/"
                             f"{output_filename}/"
                             f"agent{i}_seed{seeds[i]}")
        best_model_path = (f"{args.output_dir}/eval_callbacks/"
                           f"{output_filename}/"
                           f"agent{i}_seed{seeds[i]}/best")

        # optionally create eval environment and callback for logging
        # EvalCallback -> evaluates agent in separate test env and saves best one
        # (off unless --eval_callback is given: the testing below
        # already does the same job once per training interval)
        eval_env = None
        eval_callback = None
        if args.eval_callback and not is_custom:

            # seed the eval_env with a seed outside the [0, 100)
            # train/test seed rgn
            eval_env = create_env(env_type=args.env_type,
                                  quiet=True,
                                  **env_options,
                                  )
            eval_env = Monitor(eval_env)
            eval_env.reset(seed=seeds[i] + 100)

            # an agent that trains on normalized observations needs an
            # eval env wrapped the same way (the callback copies the
            # agent's running statistics into it before each evaluation)
            if agent.get_vec_normalize_env() is not None:
                monitored_env = eval_env
                eval_env = VecNormalize(DummyVecEnv([lambda: monitored_env]),
                                        training=False,
                                        norm_reward=False,
                                        )

            # eval callback: evaluates and saves best model
            eval_callback = EvalCallback(eval_env,
                                         best_model_save_path=best_model_path,
                                         log_path=evalcallback_path,
                                         eval_freq=args.training_interval,
                                         n_eval_episodes=args.num_test,
                                         verbose=0
                                         )

        # build a dedicated env for testing. it tracks its own RNG
        # state so training on env is undisturbed. (testing used to
        # run in env itself, which cut the training episode short
        # and left the agent holding an out-of-date observation.)
        if args.save_video:
            # if saving videos, the test env renders offscreen
            video_dir = (f"{args.output_dir}/videos/"
                         f"{output_filename}/"
                         f"agent{i}_seed{seeds[i]}")
            test_env = create_env(env_type=args.env_type,
                                  render_mode="rgb_array",
                                  trackbodyid=args.trackbodyid,
                                  **env_options,
                                  )
            test_env = gym.wrappers.RecordVideo(
                test_env,
                video_folder=video_dir,
                episode_trigger=lambda episode_id: True,
                disable_logger=True,
            )
        else:
            test_env = create_env(env_type=args.env_type,
                                  quiet=True,
                                  **env_options,
                                  )

        # the agent's own step count before any training in this run
        # (zero unless a CustomDDPG or FrameDDPG agent was loaded)
        start_steps = agent.num_timesteps if is_custom else 0

        # first round of training
        # already reset env after creation
        if is_custom:
            agent.learn(total_timesteps=args.num_train)
        else:
            agent.learn(total_timesteps=args.num_train,
                        callback=eval_callback)

        # first round of testing
        test_seed = seeds[i + len(seeds) // 2]
        ep_eval_avg, measured = test_agent(agent,
                                           test_env,
                                           agent_type=agent_type,
                                           num_test=args.num_test,
                                           test_seed=test_seed,
                                           discount=args.discount,
                                           )
        j = 0
        all_agent_avgs[i][j] = ep_eval_avg
        all_agent_steps[i][j] = agent.num_timesteps - start_steps
        eval_rows.append({"agent": i,
                          "seed": seeds[i],
                          "test": j,
                          "asked_steps": args.num_train,
                          "steps": all_agent_steps[i][j],
                          "wall_seconds": round(time.time() - start_time, 1),
                          **measured})

        # continue to alternate between training and testing
        # (the progress bar is hidden when output goes to a file)
        for j in tqdm(range(1, len(all_agent_avgs[i])),
                      desc=f"Agent {i+1}/{len(seeds)//2}",
                      unit="interval",
                      disable=None):

            # round of training: train until the agent's own counter
            # reaches the step count this round is meant to end at.
            # the env is left alone, so the agent carries on from
            # where the previous round stopped.
            asked_steps = args.num_train + j * args.training_interval
            steps_to_train = max(start_steps + asked_steps
                                 - agent.num_timesteps, 1)
            # set reset_num_timesteps to False so that gradients update
            if is_custom:
                agent.learn(total_timesteps=steps_to_train)
            else:
                agent.learn(total_timesteps=steps_to_train,
                            callback=eval_callback,
                            reset_num_timesteps=False,
                            )

            # round of testing
            ep_eval_avg, measured = test_agent(agent,
                                               test_env,
                                               agent_type=agent_type,
                                               num_test=args.num_test,
                                               test_seed=test_seed,
                                               discount=args.discount,
                                               )
            all_agent_avgs[i][j] = ep_eval_avg
            all_agent_steps[i][j] = agent.num_timesteps - start_steps
            eval_rows.append({"agent": i,
                              "seed": seeds[i],
                              "test": j,
                              "asked_steps": asked_steps,
                              "steps": all_agent_steps[i][j],
                              "wall_seconds": round(time.time() - start_time, 1),
                              **measured})

            # save rewards after every round of testing, so that a
            # run that is cut short keeps what it has
            final_avgs = np.mean(all_agent_avgs, axis=0)
            # overwrite old rewards because they do not matter
            write_output(output_filename=output_filename,
                         the_dict=details,
                         oned_nparray=final_avgs,
                         twod_nparray=all_agent_avgs,
                         steps_nparray=all_agent_steps,
                         eval_rows=eval_rows,
                         output_dir=args.output_dir,
                         )

            # periodically save best agent (every 10 training intervals)
            if (j + 1) % 10 == 0:
                # save agent only if it's the best so far
                if (not args.no_save) and all_agent_avgs[i][j] > best_score:
                    # delete old best agent directory if it exists
                    if best_save_path is not None:
                        shutil.rmtree(os.path.dirname(best_save_path),
                                      ignore_errors=True)
                    best_score = all_agent_avgs[i][j]
                    best_save_path = f"{saved_agents_path}/ver_{j + 1}.zip"
                    os.makedirs(saved_agents_path, exist_ok=True)
                    if is_custom:
                        agent.save(best_save_path,
                                   include_buffer=not args.no_buffer)
                    else:
                        agent.save(best_save_path)
                        # the zip does not hold normalization statistics
                        save_normalization(agent, best_save_path)

        # close envs
        if eval_env is not None:
            eval_env.close()
        test_env.close()
        env.close()

    # last call to write to output file
    details["finished"] = True
    details["wall_seconds"] = round(time.time() - start_time, 1)
    final_avgs = np.mean(all_agent_avgs, axis=0)
    write_output(output_filename=output_filename,
                 the_dict=details,
                 oned_nparray=final_avgs,
                 twod_nparray=all_agent_avgs,
                 steps_nparray=all_agent_steps,
                 eval_rows=eval_rows,
                 output_dir=args.output_dir,
                 )

if __name__ == "__main__":

    """
    Note to self: by defining a main() for this file,
    other main functions in the same directory
    are isolated from each other, so I can run
    particular .py files when I want.
    """
    main()
