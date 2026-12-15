# graphit.py

import json
import os
import matplotlib.pyplot as plt
import numpy as np
import argparse
import sys
from argparse import Namespace
import matplotlib.ticker as ticker

def read_command(argv) -> Namespace:
    """
    Reads in graphing instructions from the command line.
    """

    usage_str = """
    USAGE: python graphit.py -x instructions/test_two_ppo.json
    """

    parser = argparse.ArgumentParser(usage=usage_str)

    parser.add_argument("-x", "--instructions",
                        type=str, default=None,
                        metavar="X", help="Name of JSON file to \
                                load graphing instructions from.")

    parser.add_argument("--std", action="store_true",
                        help="If set, shade the area within one standard \
                                deviation of the mean.")

    return parser.parse_args(argv)

args = read_command(sys.argv[1:])

# get current directory
base_dir = os.path.dirname(__file__)

config_path = os.path.join(base_dir, args.instructions)

with open(config_path) as inFile:
    config = json.load(inFile)

# get runs directories to graph
runs_dir = os.path.join(base_dir, os.pardir, 'outputs', 'training_runs')

# get output/graphs directory
graphs_dir = os.path.join(base_dir, os.pardir, 'outputs', 'graphs')
os.makedirs(graphs_dir, exist_ok=True)

# set the steps
steps = list(range(config["step_start"],
                   config["step_max"] + config["step_interval"],
                   config["step_interval"]))

# make a plot
plt.figure(figsize=(10, 6))

# fill the plot with cross agent avgs
colors = config.get('colors', {})
for label, dirname in config['runs'].items():
    avgs_path = os.path.join(runs_dir, dirname, 'cross_agent_avgs.txt')
    with open(avgs_path) as f:
        values = [float(line.strip()) for line in f if line.strip()]

    n = len(values)
    x = steps[:n]
    mean = np.array(values)

    # use the agents' own step counts when the run recorded them
    # (PPO and RPPO do not stop exactly on the steps asked for)
    steps_path = os.path.join(runs_dir, dirname, 'each_agent_steps.txt')
    if os.path.exists(steps_path):
        x = np.atleast_2d(np.loadtxt(steps_path)).mean(axis=0)[:n]
    plot_kwargs = {'label': label}
    if label in colors:
        plot_kwargs['color'] = colors[label]
    line, = plt.plot(x, mean, **plot_kwargs)

    if args.std:
        each_path = os.path.join(runs_dir, dirname, 'each_agent_avgs.txt')
        per_agent = np.atleast_2d(np.loadtxt(each_path))
        stds = np.std(per_agent, axis=0)
        std = stds[:n]
        plt.fill_between(x, mean - std, mean + std,
                         color=line.get_color(), alpha=0.2, linewidth=0)

# format the plot
plt.title(config['title'])
plt.xlabel('Number of Steps')
plt.ylabel(config.get('ylabel', 'Average Rewards'))
# "ylim": [low, high] in the instructions sets the y range and
# "ylim": null lets matplotlib choose; the default is the old fixed range
ylim = config.get('ylim', (-1000, 2500))
if ylim is not None:
    plt.ylim(ylim)
ax = plt.gca()
ax.xaxis.set_major_locator(ticker.MaxNLocator(nbins=11, integer=True))
ax.tick_params(axis='x', rotation=45)
plt.legend(loc="upper left")
plt.tight_layout()
output_filename = config['output_filename']
if args.std:
    base, ext = os.path.splitext(output_filename)
    output_filename = f"{base}_std{ext}"
plt.savefig(os.path.join(graphs_dir, output_filename), dpi=150)
