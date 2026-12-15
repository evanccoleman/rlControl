# Running the combined memory study

The study compares agents with no memory, stacked frames and an LSTM on two
tasks under five observation conditions:

| Condition | Task | The agent observes |
|---|---|---|
| `hc_full` | HalfCheetah-v5 | positions and velocities |
| `hc_novel` | HalfCheetah-v5 | positions only |
| `dock_full` | CWHDocking-v0 | position and velocity |
| `dock_novel` | CWHDocking-v0 | position only |
| `dock_outage` | CWHDocking-v0 | position only, missing for 32 steps at a time |

and nine arms: `ddpg`, `customddpg`, `td3`, `sac` and `ppo` (no memory),
`frameddpg`, `td3_stack` and `ppo_stack` (the last 4 observations), and `rppo`
(an LSTM).

HalfCheetah runs all nine arms. The docking half runs the three PPO arms
(`ppo`, `ppo_stack`, `rppo`) on four cells, set from the gates on 28 November:

| Cell | The agent observes |
|---|---|
| `dock_full`, variant `base` | position and velocity |
| `dock_novel`, variant `base` | the position fix alone |
| `dock_novel`, variant `fixchange` | the fix and its change since the last fix (`--fix_change`) |
| `dock_outage`, variant `fixchange` | the same, both missing for 32 steps at a time |

No arm is shown its previous command on docking (`--prev_action off`). For an
arm without memory a command that comes back is a memory
(`python envs/docking_reference.py --previous-command` shows a static law that
docks through it), and in the gates the stack and the LSTM passed on no seed
when they were shown theirs. "Reading the gates" has the results behind each
of these choices.

## What is in this folder

| File | Use |
|---|---|
| `make_manifest.py` | Defines the arms, conditions, budgets and stages. Writes `commands/<stage>.txt` (one command per run) and `manifest.csv`. Edit it to change the study. |
| `run_local.py` | Runs stages on a workstation, several runs at a time, with the time left. Needs only Python, so it also works on Windows. |
| `run_commands.sh` | The same job in bash, without the extras. The cluster job uses it. |
| `aces_env.sh`, `aces_setup.sh` | The Python environment on ACES: where it is, and how to build it. |
| `aces_node.sbatch` | A batch job that gives one node to a stage. |
| `aces_array.sbatch` | The same stage as a job array, one core per run. |
| `collect_results.py` | Turns whatever has run so far into tables, plot instructions and the gate checks. |
| `reference_scores.py` | Scores the classical docking controllers on the agents' test episodes. |
| `noise_check.py` | Tests saved PPO and RecurrentPPO docking agents with and without their exploration noise. A gap between the two means the study's test understates the agent. |
| `watch_docking.py` | Shows or records docking test episodes flown by a run's saved agent or by a reference controller. See "Watching docking episodes". |
| `check_pipeline.py` | Five checks of the pipeline itself. A little over a minute. |
| `paper/` | Scripts that turn the finished `halfcheetah` and `docking` runs into the paper's tables, figures and quoted numbers. `paper/README.md` lists them. |

## The stages

| Stage | Runs | Seeds | What it settles |
|---|---|---|---|
| `smoke` | 45 | 0 | Every arm runs on every condition (12,000 steps each). |
| `gateA` | 36 | 0, 1, 2 | On `hc_full`, do TD3, SAC and PPO reach published scores? Includes TD3, DDPG and SAC with RL Baselines3 Zoo's own settings (variant `rlzoo`). |
| `gateB` | 132 | 0, 1, 2 | On `dock_full` and `dock_novel`, which arms learn to dock? Every arm runs with the reward as published and with a charge of 200 for drifting out of range (variant `lostpen`). The arms with memory also run with `--fix_change` (variants `fixchange` and `lostpen_fixchange`). Runs for 1M steps, twice the study's docking budget, to show how many steps docking takes. |
| `gateB2` | 78 | 0, 1, 2 | `dock_novel` again, with the previous command left out of every arm's observation (see "Gate B2" under "Reading the gates"). The arms with memory run as in gate B; the arms without memory run with `--fix_change` only, which is a two-frame memory made by hand. 1M steps. |
| `gateC` | 66 | 0, 1, 2 | `dock_outage`, with the change in the fix given to every arm and the previous command left out: is memory worth anything when the fix goes missing for 32 steps? The arms with memory also run with the previous command (see "Gate C" under "Reading the gates"). 1M steps. |
| `halfcheetah` | 180 | 100 to 109 | The HalfCheetah half: 9 arms, 2 conditions, 1M steps. |
| `docking` | 120 | 100 to 109 | The docking half: the 3 PPO arms on the 4 cells above, under the reward as published, 2M steps. |
| `docking_charge` | 120 | 100 to 109 | Optional: the same runs with the charge of 200 for drifting out of range. |
| `docking_offpolicy` | 60 | 100 to 109 | Optional: the six off-policy arms on `dock_full`, for the table that shows they learn to dock and do not hold it. 2M steps. |
| `stacks` | 40 | 100 to 109 | Optional: PPO with stacks of 2 and 8 frames on the two `fixchange` cells. |
| `hc_nstep` | 40 | 100 to 109 | Optional: TD3 and SAC with no memory and 5-step returns (variant `n5`, settings in `param_files/nstep5`) on both HalfCheetah conditions. See "What the HalfCheetah half showed". 1M steps. |

A run is named `<stage>__<condition>__<arm>__<variant>__s<seed>` and
writes to `outputs/training_runs/<name>/`; its screen output goes to
`outputs/logs/<name>.log`.

### The preliminary runs

```bash
python study/run_local.py smoke                 # about 10 minutes
python study/collect_results.py --stage smoke
python study/run_local.py gateB --only ppo      # the quickest look at the open question
python study/run_local.py gateA
python study/run_local.py gateB                 # the rest of gate B; what is finished is skipped
python study/collect_results.py                 # tables and both gate checks, at any time
```

Things to know:

* `--at_once N` is how many runs go together. The default is half the logical
  processors, which on most desktops is the number of cores. Leave a core or
  two free if you are using the machine.
* Memory. A PPO or RPPO run stays under 0.5 GB. An off-policy run grows with
  its replay buffer: by 1M steps, 2.3 GB for FrameDDPG and 1.8 GB for stacked
  TD3 on HalfCheetah, about 1 GB for the other off-policy arms there, and at
  most 1.3 GB on docking (sized from the buffers themselves, with a margin).
  `run_local.py` knows these figures and starts a run only while the peaks of
  those going fit in the memory that was free when it started, less 1.5 GB.
  `--memory_gb N` sets the limit by hand, and `--list` shows each run's peak.
* Runs go shortest first, so the PPO family reports within the first hour or
  two. `--order slow` starts the long runs first instead.
* Stopping. Ctrl-C stops the runs that are going. The same command again
  carries on from the finished ones, and a run that was cut short starts
  over. Turn off sleep and automatic restarts for the duration, and start
  only one `run_local.py` at a time on one `outputs/` folder.
* Long stages. Closing the terminal stops the runs. To let a stage outlive
  the terminal, start it inside `tmux`, or with
  `nohup python study/run_local.py gateB --only ppo > gateB_ppo.out 2>&1 &`,
  watch it with `tail -f gateB_ppo.out`, and stop it with
  `pkill -TERM -f study/run_local.py`.
* `--hours 10` starts no new run after ten hours and lets those going finish.
  `--list` shows what a command would run, and what it costs, without running
  it.
* The graphics card is left alone. The networks are two layers of 256 units,
  Stable-Baselines3 itself advises against a GPU for PPO with networks like
  these, and a dozen runs would have to share the one card. The off-policy
  agents might gain something from it when run alone; that has not been
  measured, and the cluster runs are on CPUs. `--gpu` lets the runs see the
  card, with a CUDA build of PyTorch, to try it.
* Every run records the machine it ran on in its `details.json`, so results
  from a workstation and from ACES can go into one `outputs/` folder: copy
  `outputs/training_runs/` across and run `collect_results.py` there.

`run_local.py` has been run on Linux only. It uses nothing but Python, so it
should behave the same on Windows, but that has not been tried.

All commands are run from the repo root.

## On ACES

Facts this plan relies on, from the HPRC documentation as of November 2026:
a node has 96 cores and 488 GB for jobs; a job is charged 1 service unit (SU)
per core-hour or per 5 GB of requested memory per hour, whichever is greater;
the `cpu` partition is assigned automatically; a user can have 40 jobs running
at once; home directories hold 10 GB and 10,000 files, scratch 1 TB and
250,000 files. Check the current values with `sinfo`, `showquota` and
`myproject` before the large stages.

### Once: setup

```bash
# log in at portal-aces.hprc.tamu.edu with ACCESS credentials, open a shell
cd $SCRATCH
git clone https://github.com/evanccoleman/rlControl.git      # once the study changes are pushed
cd rlControl                  # (or upload the patched tree as a zip and unzip it here)

myproject                     # your account and its SU balance
module spider Python          # pick a Python from 3.11 to 3.13
nano study/aces_env.sh        # put that module line in, once
bash study/aces_setup.sh      # builds the environment in scratch, runs the self-tests
```

`aces_setup.sh` takes about ten minutes, most of it downloads.

### Check, then the two gates

```bash
source study/aces_env.sh
python study/check_pipeline.py

sbatch --time=00:30:00 study/aces_node.sbatch study/commands/smoke.txt
python study/collect_results.py --stage smoke          # expect: 45 runs finished

sbatch --time=08:00:00 --cpus-per-task=36 --mem=180G study/aces_node.sbatch study/commands/gateA.txt
sbatch --time=08:00:00 study/aces_node.sbatch study/commands/gateB.txt
```

The two gates can run at the same time. `--cpus-per-task` is the number of
runs that go at once, and `--mem` is 5 GB times that, which keeps the charge
at one SU per core-hour.

### Reading the gates

`python study/collect_results.py` prints one line per gate result and writes
`outputs/summary/summary_gateA.md` and `summary_gateB.md`.

**Gate A** passes when the mean score over three seeds on `hc_full` is at
least 80% of RL Baselines3 Zoo's published score: 7,725 for TD3, 7,628 for
SAC and 4,655 for PPO.

* TD3 or SAC below the line with the default settings but above it with
  `rlzoo`: copy `param_files/rlzoo/td3_params.json`, `ddpg_params.json` and
  `sac_params.json` over the files in `param_files/`, and in
  `customddpg_params.json` and `frameddpg_params.json` set `batch_size` 256,
  `train_freq` 1 and `gradient_steps` 1 to match.
* PPO below the line, or TD3 and SAC below it either way: stop. Something is
  wrong with the installation or the pipeline, and more runs will not fix it.

**Gate B** passes when, on all three seeds, PPO and TD3 dock in at least 95%
of test episodes on `dock_full`, and at least one arm with memory does the
same on `dock_novel`. Read it in this order:

1. With the reward as published (variants `base` and `fixchange`). If the
   gate passes here, leave `LOST_PENALTY = 0` in `make_manifest.py`.
2. If it passes only with the charge (variants `lostpen` and
   `lostpen_fixchange`), set `LOST_PENALTY = 200`. In the published reward,
   drifting out of range ends the episode at no cost, and an agent can settle
   on doing exactly that: its `lost` share goes to 1 and stays there. With
   the velocity hidden, leaving is the best we found for a policy without
   memory under that reward (a return of -143 on the test episodes, against
   -303 for the best static law that stays), so it is also the first thing an
   arm with memory is paid to learn. A charge below about 160 leaves that as it is; 200
   makes staying the better of the two. The charge changes the task's reward,
   so it then applies to every arm on every docking condition, and the paper
   has to say so.
3. Under whichever reward passed, if the arms with memory pass on
   `dock_novel` only with the fix-change observation, set
   `MEMORY_ARMS_SEE_FIX_CHANGE = True`.
4. If PPO passes on `dock_full` and TD3 does not, even with the charge and
   1M steps, the docking half can run on the PPO family alone: set
   `DOCKING_ARMS = ("ppo", "ppo_stack", "rppo")`. Those three arms still
   compare no memory, a stack and an LSTM on one base algorithm, and the
   paper reports that the off-policy agents did not learn the task.
5. If no arm with memory passes on `dock_novel` under any variant, do not
   start the docking stage. The classical controllers dock from two position
   fixes, so the task is solvable and the agents are not finding the
   solution. The next things to try are a larger stack and tuning PPO for
   this task, starting with a GAE lambda up to 0.99.

The gates ran for 1M steps. The `steps_to_95` column of `runs.csv` gives the
step count at which each run first docked in 95% of its test episodes, and
`holds_95_from` the step from which it kept doing so. PPO and stacked PPO
held it from 100,000 to 450,000 steps. The LSTM first held it between 425,000
and 1M, and some of its seeds had not got there by 1M, so the study's docking
budget is 2M steps (`BUDGETS["docking"]` in `make_manifest.py`).
An arm that hovers near the target
without docking shows a `timeout` share near 1 and a return near -100.

**Gate B2** was added on 27 November, after the PPO family's half of gate B.
There, no arm with memory reached 95% on `dock_novel` on any seed: with the
position fixes alone neither the stack nor the LSTM docked in any test, and
with the change in the fix the LSTM docked in 65% to 85% of episodes and the
stack in about 1%. Two things were found behind that.

* The change in the fix is the velocity, to within 0.01 m/s. In a probe
  (one seed, with the charge), a PPO agent without memory that was given it
  docked every test episode from 125,000 steps on, as the agents that are
  given the velocity do.
* The previous command, which the arms with memory were shown, hurts. An agent
  trains on commands that carry its exploration noise and is tested on
  commands that do not. One PPO agent that was shown its previous command
  docked 100 of 100 test episodes with the noise on and 58 with it off; three
  agents that were not shown it scored the same both ways.
  `python study/noise_check.py gateB --only dock_novel` runs that comparison
  on the agents gate B saved. On the workstation it found the gap in one of
  the twelve saved agents that were given the change in the fix, the one with
  the most policy noise left (0.17 per axis; the others had 0.03 to 0.13). So
  the test is not what holds gate B's final numbers down, and why the previous
  command hurts is not settled. With the stack, the change in the fix and no
  previous command, PPO docked every test episode by 200,000 steps on three
  seeds of the probe; gate B's three seeds, which differ only in being shown
  the previous command, never passed 63% in any test.
* The position fixes alone are still not enough: a stack of them without the
  previous command did not dock once in 300,000 steps (one seed).

Gate B2 therefore repeats `dock_novel` with `--prev_action off` for every arm.
Read it like gate B (the same 95% on all three seeds, the reward as published
first), with these additions:

1. If the arms with memory pass with the position fixes alone (variants `base`
   or `lostpen`), the previous command was the whole problem. Make the
   docking stage leave it out, and nothing else changes.
2. If they pass only with the change in the fix, compare them with the arms
   without memory under the same variant. Those are given the same
   observation, and if they dock as well, the memory is not what did it: the
   difference of two fixes did, and it was made by hand. The paper then has to
   say that the agents did not learn that difference from the fixes
   themselves, and the comparison of memory kinds rests on `dock_outage`,
   where a fix and its change are missing for 32 steps at a time.
3. If nothing passes, rule 5 above applies.

What gate B2 showed for the PPO family (28 November, last test, three seeds):

| Arm | Fixes alone | With the change in the fix, published reward | With the change and the charge |
|---|---|---|---|
| PPO, no memory | (gate B: 0 of 3) | 3 of 3, from 200,000 steps | 3 of 3, from 100,000 to 175,000 |
| PPO, 4-frame stack | 0 of 3, either reward | 3 of 3, from 300,000 to 450,000 | 3 of 3, from 150,000 to 175,000 |
| RecurrentPPO | 0 of 3, either reward | 1 of 3 | 3 of 3, from 650,000 to 950,000 |

That is the second case above. No arm with memory learned the difference from
the fixes, and with the difference handed over the arm without memory docks
soonest and scores highest (44 against 36 to 38 for the stack and 26 for the
LSTM). Without the previous command the stack passes where it passed on no
seed in gate B, and so does the LSTM with the charge.
The LSTM needs the charge and most of the 1M steps.

**Gate C** is the same question on `dock_outage`, where the fix and its
change are missing for 32 steps at a time. Every arm is given the change in
the fix and none its previous command (variants `fixchange` and
`lostpen_fixchange`); the arms with memory also run with the charge and the
previous command (`lostpen_fixchange_prev`), because dead reckoning through
an outage is the one use the previous command has. Read it on the return and
the steps to dock in `summary_gateC.md`, not on the docked share alone:

* The reference without memory, given the change, docks every time, returns
  37.0 and takes 178 steps, with a fast arrival in 62% of episodes. The Kalman
  filter returns 46.6 in 122 steps with none. That gap is all that memory can
  be worth here.
* An arm with memory that scores above its arm without memory on all three
  seeds has collected some of it, and `dock_outage` then carries the
  comparison of memory kinds. A 4-frame stack cannot see across a 32-step
  outage, so the LSTM is the arm to watch.
* If no arm with memory beats the arm without, the docking half reports that
  the agents collected none of what memory is worth on either condition.
* If `lostpen_fixchange_prev` beats `lostpen_fixchange` for an arm, the
  previous command earns its place on this condition for that arm.

What gate C showed for the PPO family (28 November, three seeds, read over
the last quarter of tests):

| Arm | With the change, published reward | With the change and the charge | Charge, shown the previous command |
|---|---|---|---|
| PPO, no memory | docked 0% | docked 0% | not run |
| PPO, 4-frame stack | docked 0% | docked 0% | docked 0% |
| RecurrentPPO | docked 87%, still rising | docked 50%, one seed not yet learning | docked 0% |

Only the LSTM docks through outages. It takes about 320 steps and returns
about -6, against 122 steps and 46.6 for the Kalman filter, so it bridges the
outages and is far from using them well. The arm without memory does not
find the coasting law that the reference without memory docks with, and the
previous command again stops both arms with memory from docking.

**Initial Results**

* The docking half runs on the PPO family. With all observations the six
  off-policy arms learn to dock and do not hold it: over the last quarter of
  training they dock in 50% to 93% of test episodes and swing between tests,
  often from none to all (gate B, school workstation).
* No arm is shown its previous command.
* The reward stays as published. PPO and stacked PPO dock either way; the
  LSTM did better with the charge on `dock_full` and `dock_novel` and worse
  on `dock_outage`, three seeds each; and the charge stops DDPG, CustomDDPG
  and FrameDDPG from docking at all. `docking_charge` repeats the docking
  half with the charge if the paper should show both.
* 2M steps, because of the LSTM.
* Four cells. `dock_novel` runs on the fixes alone, where no arm with memory
  held docking in 24 gate runs, and with the change in the fix, where every
  arm docks and the one without memory does best. `dock_outage` runs with the
  change only: nothing docks from the fixes alone even without outages.
* Docking is read over the last quarter of a run's tests, not the last test.

**HalfCheetah** (30 November, the `halfcheetah` stage:
ten seeds, 1M steps, score = mean test return over the last 5 of 100 tests,
mean of ten seeds):

| Arm | Memory | Full state | Velocities removed |
|---|---|---|---|
| PPO | none | 5,324 | 3,956 |
| PPO, 4-frame stack | stack | 4,856 | 3,464 |
| RecurrentPPO | LSTM | 5,227 | 3,882 |
| DDPG (SB3) | none | 9,436 | 455 |
| CustomDDPG | none | 10,615 | 943 |
| FrameDDPG | stack | 4,859 | 4,120 |
| TD3 | none | 10,171 | 1,025 |
| TD3, 4-frame stack | stack | 3,129 | 3,108 |
| SAC | none | 11,055 | 897 |

With velocities removed the four off-policy arms without memory keep 5% to
10% of their score, a stack brings DDPG and TD3 back to three or four times
that, and the PPO family loses about a quarter with or without memory. No
arm with memory beats PPO without it. With the full state a stack costs DDPG
and TD3 more than half their score.

Meng, Gorbet and Kulic (2022, arXiv:2209.04999) report the same collapse of
TD3 and SAC on HalfCheetah-v2 with velocities removed, with PPO unharmed, and
recover most of it with 5-step returns and no memory. The optional stage
`hc_nstep` runs that here: TD3 and SAC as in the `halfcheetah` stage but with
`"n_steps": 5` (variant `n5`, settings in `param_files/nstep5`). If they
recover as the stacked arms did, the stack's gain on HalfCheetah repairs the
learner and is not a need for memory. `--only hc_novel` runs the 20 runs
that test this; the other 20 show what 5-step returns cost with the full
state. Five is their value and is not tuned here.

After any change, `python study/make_manifest.py` rewrites the commands.

### The study

```bash
sbatch --time=10:00:00 study/aces_node.sbatch study/commands/halfcheetah.txt
sbatch --time=10:00:00 study/aces_node.sbatch study/commands/docking.txt
sbatch --time=10:00:00 study/aces_node.sbatch study/commands/docking_charge.txt      # optional
sbatch --time=12:00:00 --cpus-per-task=60 --mem=300G study/aces_node.sbatch study/commands/docking_offpolicy.txt   # optional
sbatch --time=05:00:00 --cpus-per-task=60 --mem=300G study/aces_node.sbatch study/commands/stacks.txt   # optional
sbatch --time=06:00:00 --cpus-per-task=40 --mem=200G study/aces_node.sbatch study/commands/hc_nstep.txt   # optional
```

A node works through a stage 96 runs at a time, slowest arms first. If a job
reaches its time limit, submit the same line again: finished runs are skipped
and unfinished ones start over. To halve the waiting time, split a commands
file in two (`split -n l/2 study/commands/halfcheetah.txt hc_part_`) and
submit one job per part.

As a job array instead (one core per run, at most 40 running at once):

```bash
sbatch --array=1-180%40 study/aces_array.sbatch study/commands/halfcheetah.txt
```

### Watching and collecting

```bash
squeue --me                                   # what is queued and running
python study/collect_results.py               # tables from whatever has finished
cat outputs/summary/summary_halfcheetah.md
tail outputs/logs/<run name>.log              # a run's errors, if it has any
seff <job id>                                 # after a job: how much of its request it used
```

`collect_results.py` can be run at any time and as often as you like. For each
stage it writes `outputs/summary/summary_<stage>.md` (one row per condition
and arm: seeds finished, mean, sample standard deviation over seeds,
interquartile mean with a bootstrap interval, and on docking the share docked,
time to dock and delta-v), `runs.csv` (one row per run, finished or not), and instructions for
the plotting script:

```bash
cd graphing
python graphit.py -x ../outputs/summary/plot_halfcheetah_hc_full.json --std
python graphit.py -x ../outputs/summary/plot_docking_dock_novel_docked.json --std
```

For the docking tables, `python study/reference_scores.py` adds
`outputs/summary/reference.csv`: the classical controllers on the same 100
test episodes. Give it `--lost_penalty 200` if the runs used the charge. Its
`no memory` row is the best of the static laws on the position fix that it
sweeps, which leaves under the published reward and stays under the charge. Its
`fix + previous command` row is the static law that writes the fix into its
command, and is the reason the arms without memory are not shown theirs.
Its `fix + change, no memory` row is what `--fix_change` hands an arm
without memory: the velocity whenever this fix and the one before it are both
valid, and coasting when blind. On `dock_outage` it returns 37.0 and takes 178
steps to dock, against 46.6 and 122 for the Kalman filter, and that difference
is what memory is worth there.

`outputs/` is not tracked by git. To share results, copy `outputs/summary/`
and `outputs/training_runs/` (small text files) into `saved_outputs/` under a
dated name and commit that.

### Watching docking episodes

`watch_docking.py` draws an episode as it is flown: the flight in the orbital
plane and across it, distance, speed and thrust over time, and what the agent
is shown, with the stretches where its position fix is blank in grey. On a
machine with a display it opens a window; anywhere, `--save` writes a
recording.

```bash
python study/watch_docking.py --list                                    # runs that have a saved agent
python study/watch_docking.py --run docking__dock_outage__rppo__fixchange__s100
python study/watch_docking.py --run docking__dock_outage__ppo__fixchange__s100 --survey
python study/watch_docking.py --run docking__dock_outage__ppo__fixchange__s100 --episodes 3 7 12 --save ppo_outages.gif
python study/watch_docking.py --cell outages                            # the reference controller
python study/watch_docking.py --cell fixes --controller zero            # no thrust
```

The episodes are the study's test episodes, so episode 7 is the same start,
and under outages the same blank stretches, for every agent and every
reference controller of a cell. `--survey` flies them all without drawing and
prints how each one ended, which is the quick way to pick the ones to watch.
`--every 2` draws every second step and halves the time an episode takes on
screen.

Two things to know about the agent that is shown. A run keeps one agent, the
best by mean return of its tests number 10, 20, 30 and 40, so it is not
always the agent at the end of training, and the paper scores the last ten
tests; the first line the script prints says which test the agent is from and
what the run recorded there. And the saved agents stay on the machine that
ran them (`outputs/saved_agents/`): the result folders that were copied off
for the tables do not hold them.