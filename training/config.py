# config.py

import argparse
from argparse import Namespace

def read_command(argv) -> Namespace:
    """
    Reads in command line options that set
    the environment and the agent.

    Note to self: program defaults for testing are...
    -n 4 -i 1000 -j 10000 -k 10 -m 1000000
    """

    # instructions for how to run walkers_v5.py found using -h
    usage_str = """
    USAGE:      python walkers_v5.py -a {agent} -e {env} <options>
    NOTE:       POMDP envs should only load POMDP agents.
                Script saves eval callbacks and agents unconditionally.

    EXAMPLES:   (1) Create a new agent.
                    python walkers_v5.py
                        -a {agent_type}
                        -e {env_type}
                        -n {num_agent_env_pairs}
                        -i {num_training}
                        -j {training_interval}
                        -k {num_testing}
                        -m {max_steps}
                        -p {pomdp_type}
                        -f {../param_files/hyperparameters_file.json}
                        -q (quiet)
                        -v (save video of eval episodes)
                        --trackbodyid {body id for tracking camera}
                        --no_save (do not save agent)
                (2) Load an existing agent.
                    python walkers_v5.py
                        -l {../outputs/saved_agents/filename}
                        -e {env_type}
                        -n {num_agent_env_pairs}
                        -i {num_training}
                        -j {training_interval}
                        -k {num_testing}
                        -m {max_steps}
                        -p {pomdp_type}
                        -q (quiet)
                        -v (save video of eval episodes)
                        --trackbodyid {body id for tracking camera}
                        --no_save (do not save agent)
                (3) Fixed seeds, a 4-frame stack, and the docking env.
                    python walkers_v5.py
                        -a ppo
                        -e CWHDocking-v0
                        -p remove_velocity
                        -f ../param_files/docking_ppo_params.json
                        --stack_size 4
                        --seeds 0 1 2
                        -i 25000 -j 25000 -k 100 -m 500000
                        --run_name my_docking_test
                        -q
    """

    # create the argument parser
    parser = argparse.ArgumentParser(usage=usage_str)

    # options for creating agent and the env
    parser.add_argument("-a", "--agent_type",
                        type=str, default=None,
                        metavar="A", help="The type of new agent to create \
                                (default None).")
    parser.add_argument("-l", "--load_agent",
                        type=str, default=None,
                        metavar="L", help="Zip file to load agent from \
                                (default None).")
    parser.add_argument("-e", "--env_type",
                        type=str, default=None,
                        metavar="E", help="Which environment to put agent \
                                in (default None).")
    parser.add_argument("-p", "--pomdp_type",
                        type=str, default=None,
                        metavar="P", help="Specifies POMDP to create \
                                (default None). Types include \
                                remove_velocity,flickering, random_noise, \
                                random_sensor_missing, or some combo \
                                (refer to POMDPWrapper() constructor \
                                for more)")
    parser.add_argument("-f", "--hyperparameters_file",
                        type=str, default=None,
                        metavar="F", help="Name of the file to load from \
                                for a new agent's hyperparameter settings \
                                (default None).")

    # options for training and testing
    parser.add_argument("-n", "--num_agent_env_pairs",
                        type=int, default=2,
                        metavar="N", help="The number of agent/env \
                                pairs to train and test (default 2). \
                                Seeds are randomly generated [0, 100).")
    parser.add_argument("-i", "--num_train",
                        type=int, default=1_000,
                        metavar="I", help="The number of steps to \
                                train for before testing (default 1_000).")
    parser.add_argument("-j", "--training_interval",
                        type=int, default=1_000,
                        metavar="J", help="The number of steps to \
                                train for between testing (default 1_000).")
    parser.add_argument("-k", "--num_test",
                        type=int, default=10,
                        metavar="K", help="The number of episodes to \
                                test for (default 10).")
    parser.add_argument("-m", "--max_steps",
                        type=int, default=11_000,
                        metavar="M", help="The max number of steps to \
                                train for, then program ends (default \
                                11_000")

    # other program options
    parser.add_argument("-q", "--quiet",
                        action="store_true",
                        help="Whether to render env (default False, \
                                True when option is present).")
    parser.add_argument("-d", "--discount",
                        action="store_true",
                        help="Whether to return discounted rewards \
                                during testing (default False, True \
                                when option is present).")
    parser.add_argument("--no_save",
                        action="store_true",
                        help="If present, do not save the agent to \
                                disk during or after training \
                                (default False, meaning agent is \
                                saved).")
    parser.add_argument("-v", "--save_video",
                        action="store_true",
                        help="If present, record mp4 videos of \
                                evaluation episodes to \
                                ../outputs/videos/ (default False). \
                                Requires the moviepy package.")
    parser.add_argument("--trackbodyid",
                        type=int, default=1,
                        metavar="T", help="Body id for the tracking \
                                camera used when saving videos \
                                (default 1, which is typically the \
                                torso in MuJoCo walker envs).")

    # options for seeds and for where a run is written
    parser.add_argument("--seeds",
                        type=int, nargs="+", default=None,
                        metavar="S", help="Training seeds, one agent/env \
                                pair per seed (default 0, 1, ..., N-1). \
                                When given, -n is set to match.")
    parser.add_argument("--test_seed",
                        type=int, default=10_000,
                        metavar="S", help="Seed of the test episodes. \
                                Every round of testing runs the same \
                                episodes (default 10000).")
    parser.add_argument("--run_name",
                        type=str, default=None,
                        metavar="NAME", help="Name of this run's output \
                                directory (default: built from agent, \
                                env and the time). Give one whenever \
                                several runs start together, or they \
                                can end up in the same directory.")
    parser.add_argument("--output_dir",
                        type=str, default="../outputs",
                        metavar="DIR", help="Where outputs are written \
                                (default ../outputs).")
    parser.add_argument("--skip_finished",
                        action="store_true",
                        help="If present, exit at once when a run \
                                with this --run_name has already \
                                finished (for resubmitted batch jobs).")
    parser.add_argument("--no_buffer",
                        action="store_true",
                        help="If present, save CustomDDPG and \
                                FrameDDPG agents without their replay \
                                buffer, which is large.")
    parser.add_argument("--eval_callback",
                        action="store_true",
                        help="If present, also run Stablebaselines3's \
                                EvalCallback during training (default \
                                False: this script already tests the \
                                agent after every training interval).")
    parser.add_argument("--threads",
                        type=int, default=1,
                        metavar="T", help="Number of CPU threads PyTorch \
                                may use (default 1, which is fastest \
                                for networks this small and required \
                                when many runs share one node).")

    # options for memory (any agent)
    parser.add_argument("--stack_size",
                        type=int, default=None,
                        metavar="K", help="Give the agent the last K \
                                observations (default None: only the \
                                current one). FrameDDPG stacks for \
                                itself and uses K in place of the \
                                stack_size in its hyperparameters file; \
                                every other agent gets a wrapped env.")
    parser.add_argument("--prev_action",
                        type=str, default=None, choices=["on", "off"],
                        help="Whether the previous action is appended \
                                to the observation (default: on for \
                                the two hidden-velocity conditions of \
                                CWHDocking-v0, off otherwise).")

    # options for the docking env (-e CWHDocking-v0)
    parser.add_argument("--outage_length",
                        type=int, default=32,
                        metavar="L", help="Docking with -p outage: number \
                                of consecutive steps without a \
                                measurement (default 32).")
    parser.add_argument("--fix_change",
                        action="store_true",
                        help="Docking with hidden velocity: also \
                                observe the change in position since \
                                the previous step. Note that this alone \
                                is a memory of two frames.")
    parser.add_argument("--lost_penalty",
                        type=float, default=0.0,
                        metavar="X", help="Docking: reward subtracted \
                                for drifting out of range (default 0).")
    parser.add_argument("--crash_rule",
                        action="store_true",
                        help="Docking: arriving too fast ends the \
                                episode as a failure (default False: \
                                it is only counted).")

    # return the parsed arguments
    return parser.parse_args(argv)
