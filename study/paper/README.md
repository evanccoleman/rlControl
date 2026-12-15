# Scripts behind the paper's tables, figures and quoted numbers

These scripts turn the finished runs of the `halfcheetah` and `docking` stages
into what the paper reports. None of them trains anything, and none is needed
to run the study.

## What they need

- The outputs folder of the `halfcheetah` stage (180 runs), with the
  collector's table in it:
  `python study/collect_results.py --output_dir HC_OUTPUTS --stage halfcheetah`
- The outputs folder or folders of the `docking` stage (120 runs). The paper's
  runs came from two machines, so there are two folders, and every script that
  reads them takes both.
- `summary/reference.csv`, the reference controllers on the test episodes:
  `python study/reference_scores.py`
- matplotlib for the two figure scripts and MuJoCo for the two HalfCheetah
  checks. Both are in `requirements-study.txt`.
- `docking_task_figure.py` needs none of the folders above: it flies the one
  flight it shows.

## What each one produces

Run them from the repository folder.

| Script | Command | In the paper |
|---|---|---|
| `tables.py` | `python study/paper/tables.py --halfcheetah HC_OUTPUTS --docking DOCK_A DOCK_B --reference REFERENCE_CSV --out TABLES_DIR` | The rows of Table 4 (`tab_halfcheetah_body.tex`) and Table 5 (`tab_docking_body.tex`). Printed for the text: how test episodes ended, the outage cell seed by seed, when 95% docking was reached and from when it held, and the docked share by quarter of training. |
| `docking_task_figure.py` | `python study/paper/docking_task_figure.py --out FIGURES_DIR --fonts FONT_DIR` | Figure 2, the picture of the docking task. Printed: the flight it shows (test episode, time to dock, top and final speed). |
| `figures.py` | `python study/paper/figures.py --halfcheetah HC_OUTPUTS --docking DOCK_A DOCK_B --out FIGURES_DIR` | Figures 3, 4 and 5. |
| `halfcheetah_contrasts.py` | `python study/paper/halfcheetah_contrasts.py HC_OUTPUTS` | The differences between agents on HalfCheetah with their 95% intervals, the scores by seed, and the core-hours of the HalfCheetah runs. |
| `docking_contrasts.py` | `python study/paper/docking_contrasts.py DOCK_A DOCK_B` | The differences between agents on docking with their 95% intervals, the best seeds, and the core-hours of the docking runs. |
| `passive_policies.py` | `python study/paper/passive_policies.py` | The returns of no thrust and of random thrust when the velocity is hidden. |
| `halfcheetah_frame_differences.py` | `python study/paper/halfcheetah_frame_differences.py` | The check that differences of consecutive frames follow the removed joint rates. |
| `frame_change_scale.py` | `python study/paper/frame_change_scale.py` | The size of the change between two frames against the frames' own spread, on both tasks. |

What the reference controllers contribute to Table 5 and to the text is in
`reference.csv` itself.

## Notes

- With the picture of the docking task as Figure 2, each file carries the
  number of its figure: `fig2_docking_task.png`,
  `fig3_halfcheetah_curves.png`, `fig4_halfcheetah_scores.png` and
  `fig5_docking_curves.png`. (In drafts without that picture the last three
  were Figures 2, 3 and 4.) Figure 1 is a picture of the HalfCheetah
  environment and is not drawn here.
- Both figure scripts take `--fonts FOLDER` to letter the figures in EB
  Garamond, the journal's typeface, from the `.ttf` files in that folder.
  Without it the default serif is used. Give it for `docking_task_figure.py`:
  its labels were placed for EB Garamond, and in the wider default some of
  them touch.
- With `--original saved_outputs/training_runs`, `tables.py` and `figures.py`
  also summarize the spring 2026 runs. That table and that figure are not in
  the paper.
- Every random generator in these scripts is seeded, so each one prints the
  same numbers on every run.
