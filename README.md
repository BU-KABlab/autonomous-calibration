# autonomous-calibration

Closed-loop calibration of FDM print parameters on BEAR, a self-driving lab for
additive manufacturing. A campaign runner repeats four steps with no human in the loop:

1. Choose print parameters (speed, nozzle temperature, extrusion multiplier, ...).
2. Slice the part with those parameters and send the print to BEAR as an external request.
3. Score the photo of the finished print against a photo of a reference print.
4. Use Bayesian optimization to choose the next parameters.

The campaign stops when the best score has not improved in the last `patience`
(default 5) BO trials; the best trial is taken as the converged result.

## Quick start

No printer is needed for this:

```
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
pytest
python -m autocal run configs/dry_run.yaml --dry-run
```

The dry run replaces BEAR with a simulator that uses the same file protocol
(requests, request log, photos, metadata), and replaces the image score with a
synthetic function of the parameters.

## Running a campaign

You need:
- an image-scoring backend: `pip install -e ".[keras]"` (TensorFlow) or `pip install -e ".[torch]"`
  (torchvision). The two give different scores, so don't switch within a campaign.
- the PrusaSlicer console app (`prusa-slicer-console.exe`); set its path in `slicing.slicer_exe`
- read/write access to BEAR's data folder (`bear.data_path`)

Then:
1. Copy `configs/example_campaign.yaml`, fill in the `/path/to/...` entries, and check the fields marked `CHECK`.
2. Check the crop box on a real photo: `python -m autocal score my.yaml photo.png --preview crop.png`
3. Put the printer in STL_Mode 15 (external requests) on BEAR.
4. Start the campaign: `python -m autocal run my.yaml`

The initial design (`n_initial` Latin hypercube points) is queued at once. After
that, BO suggestions are queued one at a time until one of these happens:

| Stop condition | Config |
|---|---|
| Converged: the best score has not improved by more than `min_improvement` in the last `patience` BO trials. The running best includes the initial design. | `patience`, `min_improvement` |
| Optional cap on the number of BO trials | `max_iterations` |
| Optional target score reached | `target_score` |
| Too many prints in a row timed out or could not be scored | `max_consecutive_failures` |

Outputs go to `<output_dir>/<name>/` and are not part of the repo:
- `trials.csv`: one row per print, with parameters, RequestID, BearID, status, score, and GP prediction
- `files/`: the INI and gcode for each request
- `campaign.log` and config snapshots

Rerunning the same config resumes the campaign. The runner waits for queued
prints, re-sends requests that never reached BEAR, and never submits a point twice.

`python -m autocal status my.yaml` prints the trial table. `python -m autocal loo my.yaml`
runs a leave-one-out check of the GP.

## BEAR interface

The runner and BEAR exchange files under `bear.data_path`:

| Step | File | Written by |
|---|---|---|
| request | `schedule/P<n>/request<ID>.csv` | runner |
| pickup | `RequestID,BearID` appended to `schedule/P<n>/LogP<n>.csv`; request file deleted | BEAR |
| print | prints `GcodePath`, or slices `STL_Path` with `INI_Path` | BEAR |
| photo | `pictures/BearID<id>_Post_Pos<k>.png` for each `1` in the `Photo` mask | BEAR |
| outcome | `MetaData/BearID<id>.csv` (column `Failed`) | BEAR |

Request columns: `BearID, SelectedPrinter, RequestID, STL_Path, INI_Path, GcodePath,
NozzleSize, Nozzle, FilamentType, Photo, RemovalTemp, Weigh, Instron, InstronFolder,
InstronFile, InstronSubFolder, Storage`. Unused paths are `NaN`.

The config loader checks the following:
- BEAR only takes a request whose `NozzleSize`, `FilamentType` and `Nozzle` match
  the printer's current setup.
- `Photo` has to start with `1`. BEAR reads it as a number, so a leading 0 is lost
  and the photo positions shift.
- `RemovalTemp` must match the bed temperature left by the last `M140 S<temp>` in
  `end_gcode`, because BEAR waits for |bed - RemovalTemp| < 5 C before removing the
  part. Set it to `null` to read it from the INI.

Slicing: with `slicing.mode: local` (recommended), the part is sliced on the runner's
machine and BEAR gets `GcodePath`. With `slicing.mode: bear`, BEAR slices `STL_Path`
with `INI_Path` using its built-in Slic3r 1.3, so the INI has to be in Slic3r format.
If that INI hard-codes `M104/M109 S<temp>` in `start_gcode`, set
`patch_start_gcode_temp: true` on the temperature parameter. All paths in a request
must be readable from the BEAR computer.

## Method

- Parameters are mapped to the unit cube, optionally on a log scale (`log: true`).
  Suggestions are rounded to `decimals`, and the GP is trained on the values that
  were actually printed.
- The initial design is a seeded Latin hypercube (`scipy.stats.qmc`).
- The score is the cosine similarity between ResNet50 (ImageNet) global-average-pool
  features of the cropped photo and the cropped reference photo. `scoring.method`
  sets how the crop is passed to the network:
  - `resize`: 224x224
  - `patch`: mean over overlapping 224 px patches
  - `center`: center patch only
- The model is a BoTorch `SingleTaskGP` (float64, standardized outcome) with LogEI
  (default), EI, or UCB. An optional `atanh` transform is applied to the raw scores
  at fit time; the stored data are not changed.
- Prints marked `Failed=1` by BEAR are scored from their photo, or get
  `failure_score` if it is set. Trials with no photo within `timeout_hours` of pickup
  (`timeout`), or whose photo cannot be scored (`error`), are left out of the model.

## Layout

```
autocal/
  runner.py     campaign loop and stopping rules
  bear.py       BEAR file protocol
  slicer.py     per-trial INI, PrusaSlicer / Slic3r CLI
  scoring.py    image score (keras or torch backend)
  optimizer.py  GP fit, acquisition, leave-one-out
  sampling.py   initial design
  params.py     parameter space
  store.py      trials.csv
  config.py     defaults and validation
  simulate.py   simulated BEAR for --dry-run
  cli.py        command line
configs/        dry_run.yaml, example_campaign.yaml
examples/       50 x 50 x 0.3 mm test square and a minimal Slic3r INI
tests/
```
