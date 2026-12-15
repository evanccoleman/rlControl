# write_output.py

import csv
import json
import os
import numpy as np

def write_output(output_filename: str = None,
                 the_dict: dict = None,
                 oned_nparray: np.ndarray = None,
                 twod_nparray: np.ndarray = None,
                 steps_nparray: np.ndarray = None,
                 eval_rows: list = None,
                 output_dir: str = "../outputs",
                 ):
    """
    Writes the given variables to output files in a run directory.

    the_dict: dictionary of program run -> details.txt
    oned_nparray: average of each agent's averages -> cross_agent_avgs.txt
    twod_nparray: each agent's averages -> each_agent_avgs.txt
    steps_nparray: each agent's own step count at each round of
        testing -> each_agent_steps.txt (same layout as each_agent_avgs.txt)
    eval_rows: one dictionary per round of testing -> evaluations.csv
    """

    # create run directory
    run_dir = f"{output_dir}/training_runs/{output_filename}"
    os.makedirs(run_dir, exist_ok=True)

    # write run details
    with open(f"{run_dir}/details.json", mode="w", encoding="utf-8") as f:
        json.dump(the_dict, f, indent=4)
        f.write("\n")

    # write cross-agent averages
    with open(f"{run_dir}/cross_agent_avgs.txt", mode="w", encoding="utf-8") as f:
        for element in oned_nparray:
            f.write(f"{element}\n")

    # write each agent's averages
    with open(f"{run_dir}/each_agent_avgs.txt", mode="w", encoding="utf-8") as f:
        for arr in twod_nparray:
            line = " ".join(str(element) for element in arr)
            f.write(f"{line}\n")

    # write each agent's step counts
    if steps_nparray is not None:
        with open(f"{run_dir}/each_agent_steps.txt", mode="w", encoding="utf-8") as f:
            for arr in steps_nparray:
                line = " ".join(str(int(element)) for element in arr)
                f.write(f"{line}\n")

    # write the table of test results (one row per round of testing)
    if eval_rows:
        columns = []
        for row in eval_rows:
            for key in row:
                if key not in columns:
                    columns.append(key)
        with open(f"{run_dir}/evaluations.csv", mode="w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=columns, restval="")
            writer.writeheader()
            writer.writerows(eval_rows)

def run_is_finished(output_filename: str = None,
                    output_dir: str = "../outputs",
                    ) -> bool:
    """
    Whether a run with this name has already been completed.
    """

    details_path = f"{output_dir}/training_runs/{output_filename}/details.json"
    if not os.path.exists(details_path):
        return False

    try:
        with open(details_path, encoding="utf-8") as f:
            return bool(json.load(f).get("finished", False))
    except (OSError, ValueError):
        return False
