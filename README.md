# SEM Agent v6

An autonomous virtual scanning electron microscope agent for the SEM Defect Hunt Hackathon. It combines Claude's visual interpretation with deterministic image measurement, bounded stage navigation, and the official SEM API. It supports the nine practice profiles and the eight formal challenges in the batch runner.

## What changed after the competition

| Observed problem | v6 implementation |
|---|---|
| An apparent target centre can move under charging | Combine reported charge drift and image-derived centring error when checking coordinate tolerance. Use lower initial dwell, beam relaxation and fresh images to recover. |
| A separate test square can resemble an unetched patch | Map the visible circular metalens on an overview. Formal metalens candidates must fit inside the mapped lens before coordinate submission or size measurement. |
| Otsu segmentation underestimates particles with dark interiors or rejects elliptical contours | Add a radial outer-edge polygon estimator with angular contrast, shape-consistency and boundary checks; retain its uncertainty. |
| Excessive focus sweeps consume the run | Bound high-magnification focus trials by the reported depth of field, preserve the baseline, and use short particle-specific focus/stigmation sweeps only when needed. |
| Repeated scans miss small defects or leave the active specimen area | Map visible landmarks into separate overlapping search grids, reuse coverage, check the current frame first, and offer inexpensive blob and parallel-track anomaly proposals. |
| Model latency and stale image-time counters erode the final submission window | Check the live server counters, retain a separate local deadline, reserve the final submission action, and constrain model request duration. |
| Temporary process failure or an omitted listing makes recovery difficult | Read a known Resume session directly, preserve measurement evidence, record pending submissions, and prohibit formal restarts. Stop new session creation after `session_limit`. |

### Architecture

- `agent.py` — visual tool loop, candidate book, focus/centring, measurement, guarded submission.
- `core.py` — official HTTP API, control schema validation, scan acquisition and logging.
- `budget.py` — remaining server time, actions, attempts and local execution limits.
- `coverage.py` — flat-stage coordinate mapping and overlapping landmark-based survey.
- `vision.py`, `blob_scan.py` — grayscale image metrics, component/radial measurements, line deviations and candidate proposals using NumPy and Pillow.
- `tasks.py` — task-specific instructions and answer definitions.
- `sem_batch.py`, `practice_suite.py`, `sem_report.py` — scheduling and reports.

The model registers visual evidence and proposes actions. Numerical measurement and coordinate transformations are computed from the SEM image and calibrated field of view. Computer vision proposals still require visual identity verification.

## Installation

Requires Python 3.10+ and access to the competition's documented SEM API. Install in a local virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
```

Set `SEM_API_KEY`, `ANTHROPIC_API_KEY` and an available vision-capable `ANTHROPIC_MODEL` in your private environment. Optionally override `SEM_BASE_URL`. Keep credentials outside version control.

## Running

Read-only inspection:

```bash
python agent.py doctor
python agent.py challenges
python agent.py sessions
python sem_batch.py --dry-run
```

Resume an existing session (use the actual challenge and session IDs from the official website):

```bash
python agent.py run --challenge CHALLENGE_ID --session SESSION_ID \
  --auto --allow-submit --max-seconds 780 --max-writes 150 \
  --max-tokens 1500000 --runs runs-formal
```

`--auto` authorizes automated instrument actions. `--allow-submit` enables answer submission. Both are required for automatic finalization.

Formal batch, using the ordered eight-task queue and up to two concurrent sessions:

```bash
python sem_batch.py --seconds 3450 --slots 2
```

Select tasks with `--challenges` and pass a known Resume session ID with `--resume CHALLENGE_ID=SESSION_ID` when needed. The batch skips completed or closed tasks, never calls formal restart, saves server verdicts, and may resume a recoverable failed child once while sufficient server budget remains. New session creation stops on the server's session-limit response.

Practice discovery and authorized execution:

```bash
python practice_suite.py
python practice_suite.py --run
```

Practice restart requires the explicit `--allow-restart` option and positive server restart permission and remaining attempts. The formal batch has no restart option.

## Evidence and budget handling

Each session records raw and display PNGs, `events.jsonl`, `book.json`, submission parameters and `last_verdict.json`. A submission whose HTTP outcome is uncertain leaves `pending_submission.json`. Read the server state using `agent.py reconcile --session SESSION_ID` before reviewing that outcome. Never retry an uncertain submission automatically.

The 600-second formal schedule favors search initially, verification from 350 seconds, and candidate refinement/measurement from 480 seconds. The final 60 seconds exclude broad survey. At 45 seconds remaining or two actions remaining, the agent attempts a supported final answer. It can reuse a saved measurement from the same session if the original image, identity evidence and uncertainty remain valid. In that window, a radial measurement with up to 10% relative image uncertainty may be selected when a separate verified image of the same particle agrees within the server scoring tolerance. Locate submissions require a fresh frame, centred target and acceptable combined drift/centring error. No arbitrary answer values are accepted.

Generate a server-based report after a formal run:

```bash
python sem_report.py
```

## Offline validation

Tests use synthetic images and mocked SEM responses. They require no SEM or Anthropic account:

```bash
python -m unittest discover -s tests -v
```

To reproduce a measurement using one of your previously acquired grayscale display PNGs:

```bash
python replay_measurement.py image.png --bbox LEFT TOP RIGHT BOTTOM \
  --hfw FIELD_WIDTH_METRES --kind particle_diameter --polarity bright
```

The output contains the estimated value in metres, method, pixel scale and uncertainty. This runs completely offline and cannot submit an answer. Use the original image dimensions and HFW recorded with that image.

See [VALIDATION.md](VALIDATION.md) for the prior actual competition results and post-competition offline checks. The new implementation has not received a live competition verdict.

## Limitations

Image sharpness and defect identity remain dependent on visible evidence and model judgement. Drift magnitude contains no direction, so the agent can only lower dose, relax charge and reacquire. Radial edge uncertainty is an image-derived estimate and does not capture every systematic imaging error. Circular metalens coverage assumes a flat overview with the complete lens visible. Pillar taper requires visibly resolved top/base geometry and validated projection; unresolved images cannot yield a supportable angle.

The formal submission is a single-attempt decision, and only the server's `correct`, `status` and `reason` determine success.
