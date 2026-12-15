# make_manifest.py

"""
Lists every run of the memory study and writes one command per run.

    python study/make_manifest.py

writes
    study/commands/<stage>.txt   one command per line, run from the repo root
    study/manifest.csv           every run of every stage, one row each

A stage is a batch of runs that goes to the cluster together:

    smoke        every arm on every condition for 12,000 steps; checks the install
    gateA        HalfCheetah with all observations, 3 seeds; do the baselines
                 reach published scores?
    gateB        docking with and without velocity, 3 seeds; does anything
                 learn to dock, and does it take a charge for drifting away?
    gateB2       docking without velocity again, with the previous command
                 left out of every observation (see gate_b2_stage)
    gateC        docking through outages, 3 seeds; with the change in the
                 fix handed to every arm, is memory worth anything when the
                 fix goes missing? (see gate_c_stage)
    halfcheetah  the HalfCheetah half of the study, 10 seeds
    docking      the docking half of the study, 10 seeds: the PPO family on
                 four cells, under the reward as published (see docking_stage)
    docking_charge
                 optional: the same runs with the charge for drifting out
    docking_offpolicy
                 optional: the six off-policy arms on docking with all
                 observations, for the table that shows they do not hold it
    stacks       optional: stacks of 2 and 8 frames on the two docking
                 cells that hide the velocity, 10 seeds
    hc_nstep     optional: TD3 and SAC without memory but with 5-step
                 returns, on both HalfCheetah conditions, 10 seeds; is it
                 memory that rescues them, or any repair of the one-step
                 target? (see hc_nstep_stage)

Every run is named <stage>__<condition>__<arm>__<variant>__s<seed>, and
collect_results.py reads the parts back from that name. To change the study,
edit ARMS, CONDITIONS, BUDGETS or the stage functions below and rerun.
"""

import csv
import os

# ---------------------------------------------------------------------------
# what is compared
# ---------------------------------------------------------------------------

# name, agent type (-a), frames stacked, kind of memory,
# hyperparameters on HalfCheetah, hyperparameters on docking.
# Slowest first, so that long runs start early in a batch.
ARMS = [
    ("sac",        "sac",        None, "none",      "sac_params.json",        "sac_params.json"),
    ("td3_stack",  "td3",        4,    "stack",     "td3_params.json",        "td3_params.json"),
    ("td3",        "td3",        None, "none",      "td3_params.json",        "td3_params.json"),
    ("frameddpg",  "frameddpg",  4,    "stack",     "frameddpg_params.json",  "frameddpg_params.json"),
    ("customddpg", "customddpg", None, "none",      "customddpg_params.json", "customddpg_params.json"),
    ("ddpg",       "ddpg",       None, "none",      "ddpg_params.json",       "ddpg_params.json"),
    ("rppo",       "rppo",       None, "recurrent", "rppo_params.json",       "docking_rppo_params.json"),
    ("ppo_stack",  "ppo",        4,    "stack",     "ppo_params.json",        "docking_ppo_params.json"),
    ("ppo",        "ppo",        None, "none",      "ppo_params.json",        "docking_ppo_params.json"),
]

# name: environment (-e), observation condition (-p), which budget applies
CONDITIONS = {
    "hc_full":     ("HalfCheetah-v5", None,              "halfcheetah"),
    "hc_novel":    ("HalfCheetah-v5", "remove_velocity", "halfcheetah"),
    "dock_full":   ("CWHDocking-v0",  None,              "docking"),
    "dock_novel":  ("CWHDocking-v0",  "remove_velocity", "docking"),
    "dock_outage": ("CWHDocking-v0",  "outage",          "docking"),
}

# steps before the first test (-i), steps between tests (-j),
# test episodes (-k), total steps (-m)
BUDGETS = {
    "halfcheetah": {"first": 10_000, "interval": 10_000, "tests": 10,  "steps": 1_000_000},
    # Set from the gates: the LSTM first held 95% docking between 425,000 and
    # 1M steps, and some of its seeds had not got there by 1M. 40 tests, as in
    # the gates, so the last quarter of a run is 10 tests of 100 episodes.
    "docking":     {"first": 50_000, "interval": 50_000, "tests": 100, "steps": 2_000_000},
    "docking_gate": {"first": 25_000, "interval": 25_000, "tests": 100, "steps": 1_000_000},
    "smoke":       {"first": 6_000,  "interval": 6_000,  "tests": 2,   "steps": 12_000},
}

GATE_SEEDS = [0, 1, 2]                 # never reported in the paper
STUDY_SEEDS = list(range(100, 110))    # the ten seeds of the study

# Set from gate B. If the arms with memory only learn to dock when the change
# in the position fix is among their observations (variant "fixchange"), make
# this True: in the docking and stacks stages those arms then get --fix_change
# on the two conditions that hide the velocity. Arms without memory never
# get it, because the change between two fixes is itself a memory.
MEMORY_ARMS_SEE_FIX_CHANGE = False

# On the two conditions that hide the velocity the docking task appends the
# previous command to the observation, because an estimate of the velocity
# needs it. Arms without memory do not get it (--prev_action off): they see
# the position fix and nothing else. A command that comes back is a memory.
# A static function of the fix and the previous command can write the fix
# into its command, read it back a step later, and dock every test episode
# (python envs/docking_reference.py --previous-command).
NO_MEMORY_ARMS_SEE_PREVIOUS_ACTION = False

# Set from gate B on 28 November. With all observations the six off-policy
# arms learn to dock and do not hold it: over the last quarter of training
# they dock in 50% to 93% of test episodes and swing from test to test, where
# PPO and PPO with a stack hold 100%. The docking half therefore runs on the
# PPO family, which still compares no memory, a stack and an LSTM on one
# algorithm. None would keep every arm. HalfCheetah always runs every arm.
DOCKING_ARMS = ("ppo", "ppo_stack", "rppo")

# The published reward charges nothing for drifting out of range. The gates
# ran every arm with and without a charge of 200 for it (variant "lostpen").
# PPO and PPO with a stack dock either way. The LSTM did better with the
# charge on two conditions and worse on the third, three seeds each, which is
# no ground for changing the published reward, and the charge stops DDPG,
# CustomDDPG and FrameDDPG from docking at all. So the study keeps the reward
# as published (0), and the stage docking_charge repeats it with the charge.
LOST_PENALTY = 0

OUTPUT_DIR = "outputs"

# ---------------------------------------------------------------------------
# building the runs
# ---------------------------------------------------------------------------

def make_run(stage, condition, arm, seed, variant="base", extra="",
             stack_size=None, params_dir="param_files", budget=None,
             fix_change=None, lost_penalty=None, previous_action=None):
    """
    Returns one run as a dictionary, with its command line.

    variant labels a departure from the arm's defaults (other
    hyperparameters, another stack size, an extra option) and extra
    holds the options that make it. fix_change=None follows
    MEMORY_ARMS_SEE_FIX_CHANGE and lost_penalty=None follows
    LOST_PENALTY; given values override them. Where the velocity is
    hidden, arms without memory run with --prev_action off (see
    NO_MEMORY_ARMS_SEE_PREVIOUS_ACTION); previous_action=False does the
    same for an arm with memory.
    """
    arm_name, agent, arm_stack, memory, params_hc, params_dock = arm
    env, pomdp_type, budget_name = CONDITIONS[condition]
    limits = BUDGETS[budget or budget_name]
    params = params_hc if env.startswith("HalfCheetah") else params_dock
    stack = stack_size if stack_size is not None else arm_stack
    name = f"{stage}__{condition}__{arm_name}__{variant}__s{seed}"

    hides_velocity = condition in ("dock_novel", "dock_outage")
    withheld = (memory == "none" and not NO_MEMORY_ARMS_SEE_PREVIOUS_ACTION) or previous_action is False
    if hides_velocity and withheld:
        extra = (extra + " --prev_action off").strip()

    if fix_change is None:
        fix_change = (MEMORY_ARMS_SEE_FIX_CHANGE and memory != "none"
                      and hides_velocity)
    if fix_change:
        extra = (extra + " --fix_change").strip()

    if lost_penalty is None:
        lost_penalty = LOST_PENALTY
    if lost_penalty and env.startswith("CWHDocking"):
        extra = (extra + f" --lost_penalty {lost_penalty}").strip()

    options = [f"-a {agent}", f"-e {env}"]
    if pomdp_type is not None:
        options.append(f"-p {pomdp_type}")
    options.append(f"-f {params_dir}/{params}")
    if stack is not None:
        options.append(f"--stack_size {stack}")
    if extra:
        options.append(extra)
    options += [f"--seeds {seed}",
                f"-i {limits['first']}", f"-j {limits['interval']}",
                f"-k {limits['tests']}", f"-m {limits['steps']}",
                "-q", "--no_buffer", "--skip_finished",
                f"--run_name {name}", f"--output_dir {OUTPUT_DIR}"]
    command = ("python training/walkers_v5.py " + " ".join(options)
               + f" > {OUTPUT_DIR}/logs/{name}.log 2>&1")

    return {"stage": stage, "run_name": name, "condition": condition,
            "env": env, "pomdp_type": pomdp_type or "", "arm": arm_name,
            "agent": agent, "memory": memory, "stack_size": stack or "",
            "variant": variant, "seed": seed, "steps": limits["steps"],
            "params_file": f"{params_dir}/{params}", "command": command}

def arm_named(name):
    return next(arm for arm in ARMS if arm[0] == name)

def smoke_stage():
    """Every arm on every condition, briefly."""
    return [make_run("smoke", condition, arm, 0, budget="smoke",
                     fix_change=False, lost_penalty=0)
            for arm in ARMS for condition in CONDITIONS]

def gate_a_stage():
    """
    HalfCheetah with all observations, 3 seeds per arm.

    TD3, DDPG and SAC also run with RL Baselines3 Zoo's own settings
    (variant "rlzoo"), in case the patched Spinning Up settings fall
    short of the Zoo's published scores.
    """
    runs = [make_run("gateA", "hc_full", arm, seed)
            for arm in ARMS for seed in GATE_SEEDS]
    runs += [make_run("gateA", "hc_full", arm_named(name), seed,
                      variant="rlzoo", params_dir="param_files/rlzoo")
             for name in ("sac", "td3", "ddpg") for seed in GATE_SEEDS]
    return runs

def gate_b_stage():
    """
    Docking with all observations and with the velocity hidden,
    3 seeds per arm.

    With the velocity hidden, the arms that have memory also run with
    the change in the position fix among their observations (variant
    "fixchange"). In pilot runs a raw stack of positions did not learn,
    because a speed is a small difference between two large numbers.

    Everything runs twice: with the reward as published, and with a
    charge of 200 for drifting out of range (variants "lostpen" and
    "lostpen_fixchange"), which an agent can otherwise settle on.

    The gate runs for 1M steps, twice the study's docking budget, so
    that runs.csv shows how many steps each arm needs (steps_to_95).
    """
    runs = []
    for penalty, label in ((0, ""), (200, "lostpen")):
        runs += [make_run("gateB", condition, arm, seed,
                          variant=label or "base", budget="docking_gate",
                          fix_change=False, lost_penalty=penalty)
                 for condition in ("dock_full", "dock_novel")
                 for arm in ARMS for seed in GATE_SEEDS]
        runs += [make_run("gateB", "dock_novel", arm, seed,
                          variant=(label + "_fixchange").strip("_"),
                          budget="docking_gate",
                          fix_change=True, lost_penalty=penalty)
                 for arm in ARMS if arm[3] != "none" for seed in GATE_SEEDS]
    return runs

def gate_b2_stage():
    """
    Docking with the velocity hidden, with the previous command left
    out of every arm's observation, 3 seeds per arm.

    Added after the first half of gate B. An agent that is shown its
    previous command trains on commands that carry exploration noise
    and is tested on commands that do not, and one such PPO agent
    docked every episode with the noise on and 60% with it off
    (python study/noise_check.py). Without the previous command there
    is no such difference between training and testing.

    The arms with memory run on the position fixes alone (variants
    "base" and "lostpen") and with the change in the fix (variants
    "fixchange" and "lostpen_fixchange"), as in gate B. The arms
    without memory run with the change in the fix only: that is a
    memory of two frames made by hand, and it shows what the agents
    with memory would get if they learned to take the difference
    themselves. Arms without memory on the fixes alone are in gate B
    already (they never saw the previous command).
    """
    runs = []
    for penalty, label in ((0, ""), (200, "lostpen")):
        runs += [make_run("gateB2", "dock_novel", arm, seed,
                          variant=label or "base", budget="docking_gate",
                          fix_change=False, lost_penalty=penalty,
                          previous_action=False)
                 for arm in ARMS if arm[3] != "none" for seed in GATE_SEEDS]
        runs += [make_run("gateB2", "dock_novel", arm, seed,
                          variant=(label + "_fixchange").strip("_"),
                          budget="docking_gate",
                          fix_change=True, lost_penalty=penalty,
                          previous_action=False)
                 for arm in ARMS for seed in GATE_SEEDS]
    return runs

def gate_c_stage():
    """
    Docking with outages (dock_outage), 3 seeds per arm, 1M steps.

    Added after gate B2, which found that on dock_novel no arm with memory
    learns to dock from the position fixes alone, and that an arm without
    memory docks as well as any once it is given the change in the fix.
    That leaves dock_outage as the condition where memory has a job: the
    fix and its change are missing for 32 steps at a time, and something
    has to carry the estimate across.

    Every arm is given the change in the fix and none is shown its
    previous command, under the reward as published (variant
    "fixchange") and with the charge ("lostpen_fixchange"). The arms with
    memory also run with the charge and the previous command (variant
    "lostpen_fixchange_prev"): an outage is the one place where the
    previous command has a use, for dead reckoning, and gate B showed
    what it costs.

    What to compare is the return and the steps to dock, not only the
    docked share: the reference controller with two frames docks 99% of
    the time here and takes 147 steps, against 122 for the Kalman filter.
    """
    runs = []
    for penalty, label in ((0, "fixchange"), (200, "lostpen_fixchange")):
        runs += [make_run("gateC", "dock_outage", arm, seed, variant=label,
                          budget="docking_gate", fix_change=True,
                          lost_penalty=penalty, previous_action=False)
                 for arm in ARMS for seed in GATE_SEEDS]
    runs += [make_run("gateC", "dock_outage", arm, seed,
                      variant="lostpen_fixchange_prev", budget="docking_gate",
                      fix_change=True, lost_penalty=200)
             for arm in ARMS if arm[3] != "none" for seed in GATE_SEEDS]
    return runs

def docking_arms():
    """The arms of the docking stages (see DOCKING_ARMS)."""
    return [arm for arm in ARMS
            if DOCKING_ARMS is None or arm[0] in DOCKING_ARMS]

def study_stage(stage, conditions):
    """Ten seeds of every arm on the given conditions."""
    return [make_run(stage, condition, arm, seed)
            for condition in conditions
            for arm in (docking_arms() if condition.startswith("dock") else ARMS)
            for seed in STUDY_SEEDS]

# The cells of the docking half, set on 28 November from gates B, B2 and C:
# condition, variant, and whether the change in the position fix is among
# the observations. No arm is shown its previous command in any of them:
# shown it, the stack and the LSTM passed on no seed in the gates.
DOCKING_CELLS = [
    ("dock_full",   "base",      False),   # position and velocity
    ("dock_novel",  "base",      False),   # position fixes alone
    ("dock_novel",  "fixchange", True),    # fixes and their change
    ("dock_outage", "fixchange", True),    # the same through 32-step outages
]

def docking_stage(stage="docking", lost_penalty=0, arms=None, cells=None):
    """
    The docking half: ten seeds of each arm on each cell of DOCKING_CELLS.

    What the gates showed, and why the cells are these four:
      dock_full              every PPO arm docks.
      dock_novel, base       no arm with memory holds docking from the fixes
                             alone (0 of 24 gate runs, stack or LSTM, on- or
                             off-policy), and an arm without memory cannot.
      dock_novel, fixchange  with the difference of two fixes handed over,
                             every arm docks, the one without memory soonest.
      dock_outage, fixchange only the LSTM docks.
    The outage condition is not run on the fixes alone: nothing docks from
    them even without outages.

    With a charge, the variants are named as in the gates ("lostpen",
    "lostpen_fixchange").
    """
    runs = []
    for condition, variant, change in (cells or DOCKING_CELLS):
        if lost_penalty:
            variant = "lostpen" if variant == "base" else f"lostpen_{variant}"
        runs += [make_run(stage, condition, arm, seed, variant=variant,
                          fix_change=change, lost_penalty=lost_penalty,
                          previous_action=False)
                 for arm in (arms if arms is not None else docking_arms())
                 for seed in STUDY_SEEDS]
    return runs

def docking_offpolicy_stage():
    """
    Optional: the arms left out of the docking half, on docking with all
    observations, ten seeds. It gives the paper its own numbers for the
    statement that these agents learn to dock and do not hold it.
    """
    others = [arm for arm in ARMS
              if DOCKING_ARMS is not None and arm[0] not in DOCKING_ARMS]
    return docking_stage("docking_offpolicy", arms=others,
                         cells=[("dock_full", "base", False)])

def stacks_stage():
    """
    Optional: stacks of 2 and 8 frames on the two cells that hide the
    velocity and give the change in the fix (4 frames are in the docking
    stage). None of them spans a 32-step outage.
    """
    return [make_run("stacks", condition, arm, seed,
                     variant=f"k{k}", stack_size=k, fix_change=True,
                     previous_action=False)
            for condition in ("dock_novel", "dock_outage")
            for arm in docking_arms() if arm[3] == "stack"
            for k in (2, 8) for seed in STUDY_SEEDS]

def hc_nstep_stage():
    """
    Optional: TD3 and SAC with no memory and 5-step returns (variant "n5"),
    on HalfCheetah with all observations and with velocities removed, ten
    seeds. Nothing else differs from the halfcheetah stage: the settings in
    param_files/nstep5 are those of param_files plus "n_steps": 5.

    Why: in the halfcheetah stage the four off-policy arms without memory
    kept 5% to 10% of their score when velocities were removed, a 4-frame
    stack brought DDPG and TD3 back to three or four times that, and PPO
    without memory kept 74%. Meng, Gorbet and Kulic (2022, arXiv:2209.04999)
    report the same collapse of TD3 and SAC on HalfCheetah-v2, put it down
    to the one-step target, and recover most of it with 5-step returns and
    no memory. If these runs recover as the stacked arms did, the stack's
    gain on HalfCheetah is a repair of the learner and not a need for
    memory. Five is their value and is not tuned here.

    hc_novel is the test (20 runs); hc_full shows what 5-step returns cost
    when nothing is hidden. To run the test alone:
        python study/run_local.py hc_nstep --only hc_novel
    """
    return [make_run("hc_nstep", condition, arm_named(name), seed,
                     variant="n5", params_dir="param_files/nstep5")
            for condition in ("hc_novel", "hc_full")
            for name in ("td3", "sac") for seed in STUDY_SEEDS]

STAGES = {
    "smoke": smoke_stage,
    "gateA": gate_a_stage,
    "gateB": gate_b_stage,
    "gateB2": gate_b2_stage,
    "gateC": gate_c_stage,
    "halfcheetah": lambda: study_stage("halfcheetah", ("hc_full", "hc_novel")),
    "docking": docking_stage,
    "docking_charge": lambda: docking_stage("docking_charge", lost_penalty=200),
    "docking_offpolicy": docking_offpolicy_stage,
    "stacks": stacks_stage,
    "hc_nstep": hc_nstep_stage,
}

def main():
    here = os.path.dirname(os.path.abspath(__file__))
    os.makedirs(os.path.join(here, "commands"), exist_ok=True)

    all_runs = []
    for stage, build in STAGES.items():
        runs = build()
        all_runs += runs
        with open(os.path.join(here, "commands", f"{stage}.txt"), "w") as f:
            for run in runs:
                f.write(run["command"] + "\n")
        print(f"{stage:<12} {len(runs):>4} runs -> study/commands/{stage}.txt")

    with open(os.path.join(here, "manifest.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_runs[0]))
        writer.writeheader()
        writer.writerows(all_runs)
    print(f"{'all':<12} {len(all_runs):>4} runs -> study/manifest.csv")

if __name__ == "__main__":
    main()
