# Sign Language Detection with MediaPipe and an LSTM

Real-time sign language recognition from a webcam. MediaPipe Tasks tracks body and hand landmarks, and a neural network classifies 30-frame sequences of those landmarks.

The project covers data collection, training (with run folders and metrics), cross-validation, evaluation, live prediction, a web app, and export to TensorFlow Lite.

## Requirements

- Python 3.12 (the pinned versions are verified on 3.12)
- A webcam on the machine that runs collection or live prediction

```bash
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -e ".[app,dev]"       # installs the package, the web app and the test tools
```

`requirements.txt` lists the same verified versions if you prefer `pip install -r requirements.txt`.

The pins are a verified combination. Newer MediaPipe releases removed the `mp.solutions` API, and newer TensorFlow and NumPy versions conflict with the pinned MediaPipe and Keras.

The MediaPipe model files (about 17 MB) download into `models/` on first run and are checked against SHA-256 hashes.

## Quick start

```bash
signlang check-hands      # raise each hand; the label should match the side (see "Hand labels")
signlang collect          # record each sign
signlang train            # train; the run is saved in runs/<timestamp>/
signlang live             # real-time recognition, press Q to quit
```

or use the browser app:

```bash
signlang app             # opens the Streamlit app
```

Run commands from the project root, or after installing the package from any folder.

## Commands

| Command | What it does |
|---|---|
| `signlang collect` | Record landmark sequences from the webcam (Q stops; unfinished sequences are discarded) |
| `signlang train` | Train on all stored samples. Saves `runs/<timestamp>/` and makes it the active model |
| `signlang evaluate` | Accuracy, per-sign precision/recall and confusion matrix on the held-out test split |
| `signlang cv` | Stratified k-fold cross-validation (mean and standard deviation) |
| `signlang live` | Real-time recognition with a sentence, confidence bars, hand status and FPS |
| `signlang check-hands` | Shows the detector's Left/Right labels so you can confirm them |
| `signlang benchmark [seconds]` | Compares the single-thread and threaded real-time pipelines |
| `signlang export [--quantize\|--float16]` | Exports the active model to TensorFlow Lite and checks it against the Keras model |
| `signlang app` | Opens the web app: Dashboard, Collect, Train, Evaluate, Live, Dataset and Settings pages |

## Project layout

```
configs/default.yaml     all settings (copy it and point SIGNLANG_CONFIG at your copy)
signlang/
  config.py              loads the settings and exposes them as constants
  cli.py                 the `signlang` command
  mediapipe_utils.py     landmark tracking (MediaPipe Tasks), normalization, drawing
  live.py                real-time pipeline (camera thread, recognizer)
  storage.py             sequence storage: PostgreSQL/MySQL, or .npy files
  data_utils.py          loading, splits, augmentation (scale, jitter, time warp)
  model_utils.py         network architectures (lstm, conv_gru)
  model_meta.py          settings saved beside each model, checked on load
  run_utils.py           run folders and file logging
  visualization.py       on-screen panels and bars
  commands/              one module per command
  webapp/                Streamlit app (app.py) and data helpers (data.py)
tests/                   unit tests (no webcam or model download needed)
runs/                    one folder per training run (model, metrics, log)
logs/                    one log file per command
```

## Configuration

Settings are in `configs/default.yaml`. Each one can also be overridden with an environment variable of the same name in upper case (for example `USE_FACE_LANDMARKS=1`).

To run an experiment with different settings, copy the file and point `SIGNLANG_CONFIG` at it. The copy can list only the values it changes:

```bash
# configs/conv.yaml
architecture: conv_gru
epochs: 300
```

```bash
SIGNLANG_CONFIG=configs/conv.yaml signlang train
```

Important settings:

| Setting | Default | Meaning |
|---|---|---|
| `signs` | `["please", "yes"]` | The signs to recognize. Quote each name, because YAML reads unquoted `yes`/`no` as booleans. |
| `no_sequences` / `sequence_length` | `30` / `30` | Videos per sign / frames per video |
| `use_face_landmarks` | `false` | Add 1404 face features (compare with `signlang cv` before enabling) |
| `normalize_landmarks` | `true` | Coordinates relative to the shoulders. Changing it requires re-collecting and retraining. |
| `architecture` | `lstm` | `lstm` or `conv_gru` |
| `storage_dtype` | `float16` | Precision for stored sequences (halves the size) |
| `augment_copies` | `2` | Augmented copies of each training sequence (scale, jitter and time warp) |
| `threshold` / `smoothing_window` | `0.8` / `5` | Minimum confidence, and how many predictions are averaged |
| `mirror_camera` | `true` | Mirror view, as in a mirror |
| `swap_hand_labels` | `null` | `null` swaps the labels when mirroring is on (see below) |

Environment variables: `DATABASE_URL` (never stored in a file), `SIGNLANG_CONFIG`, and the overrides above.

## Data storage

By default, sequences are saved as `.npy` files under `MP_Data/`. To use PostgreSQL or MySQL, set `DATABASE_URL`:

```bash
export DATABASE_URL="postgresql+psycopg2://user:password@localhost:5432/signs"
# or: export DATABASE_URL="mysql+pymysql://user:password@localhost:3306/signs"
```

Create the empty database first. The tables are created automatically.

**Upgrading an existing database** created before the float16 update needs one column added:

```sql
ALTER TABLE sign_samples ADD COLUMN dtype VARCHAR(8) NOT NULL DEFAULT 'float32';
```

Re-collecting a sign replaces its earlier samples in database mode. In file mode, the new samples overwrite files with the same video numbers.

Keep credentials out of files: use the environment or a `.env` file that is not committed.

## Hand labels

With the mirrored view, the detector reports left and right the opposite way, so labels are swapped by default. Check this once with `signlang check-hands`: raise your right hand and the label should read "Right hand". If it doesn't, set `SWAP_HAND_LABELS=0` (or `1`) and recheck. Sign data collected with the other setting must be re-collected.

## Training runs

Each `signlang train` creates `runs/<timestamp>/` containing:

- `model.keras` and `model.keras.json` (the settings the model was trained with)
- `metrics.json` (test accuracy, per-sign report, confusion matrix, sequences per sign, settings)
- `train.log`

The model is also copied to `sign1.keras`, which `live` and `evaluate` use. Those commands refuse a model whose settings don't match the current config, and tell you what to change.

Logs for every command go to `logs/<command>.log`. TensorBoard logs go to `Logs/` (`tensorboard --logdir Logs`).

## Export to TensorFlow Lite

```bash
signlang export               # float32 TFLite; exact match with Keras
signlang export --quantize    # dynamic-range quantized, about 2.4x smaller
signlang export --float16     # float16 weights, about 1.6x smaller
```

Each export is checked against the Keras model on random inputs, and fails if the largest probability difference is above 0.02. Quantization changes the probabilities slightly, so compare accuracy with `signlang evaluate` before using a quantized model.

## Web app

```bash
signlang app
```

The app runs in the browser. Its Collect and Live pages use the webcam of the machine running the app, so run it on the computer that has the camera.

- **Dashboard:** active model, latest test accuracy, sequences per sign, and all training runs.
- **Collect:** record videos for a sign, with a countdown and live preview. New videos are added after the existing ones.
- **Train / Evaluate:** run the command and see its output.
- **Live:** recognition with the sentence and confidence bars.
- **Dataset:** sequences per sign, and deleting a sign's samples (with confirmation).
- **Settings:** the active configuration.

## Performance

Measured on a 4-core CPU with the webcam (the benchmark uses a freshly initialised model; speed does not depend on the weights):

| Pipeline | Processed frames per second |
|---|---|
| Original single-thread loop (eager TensorFlow) | about 5 |
| Compiled prediction (`tf.function`), single thread | about 20 |
| Threaded prediction (for comparison) | about 16 |

The largest gain comes from compiling the model: one eager prediction took 193 ms, compiled it takes 5 ms. The camera runs on its own thread so frames never queue behind processing. Threading the prediction itself was slower on this CPU, so it is off by default. Run `signlang benchmark` to measure your machine.

## Tests

```bash
python -m pytest -q tests
ruff check signlang tests
```

The test suite covers feature extraction and normalization, storage in both modes (float16), augmentation, the model/settings checks, the checksum and retry logic, and the hand mirroring. Live camera behaviour and accuracy on real signs are not covered by unit tests; check those by hand with `check-hands`, `live` and `cv`.

## Continuous integration and pre-commit

`.github/workflows/ci.yml` runs lint and tests on every push. `.pre-commit-config.yaml` runs ruff on commit:

```bash
pip install pre-commit && pre-commit install
```

## Tips

- Collect at least 30 sequences per sign, across several sessions, lighting conditions and distances.
- Compare settings with `signlang cv` on your own data. Try `use_face_landmarks`, and `architecture: conv_gru` versus `lstm`, and keep whichever scores better.
- If predictions flicker, raise `smoothing_window` or `threshold`.
- Use `signlang evaluate` (per-sign report and confusion matrix) to find signs that get confused with each other.

## Django version of the web app

`django_app/` is a second web interface built with Django. It uses the same `signlang` package, settings and data as the Streamlit app, and it adds user accounts. Collect and Live use the browser's camera, so the browser sends frames to the server.

```bash
pip install -e ".[django]"
cd django_app
../venv/bin/python manage.py migrate
../venv/bin/python manage.py createsuperuser     # the first account; staff accounts can train and delete data
../venv/bin/python manage.py runserver           # open http://127.0.0.1:8000
```

- Use `localhost` (or HTTPS) so the browser allows the camera.
- Only staff accounts can start training, cross-validation or delete data.
- Training and other jobs run in the background; their logs are on the job page.
- Before sharing the app, set `SIGNLANG_DJANGO_SECRET` to a long random value, set `SIGNLANG_DJANGO_DEBUG=0`, and set `SIGNLANG_DJANGO_HOSTS` to your host name. Django's development server does not serve static files when debug is off, so a real deployment needs a static-file server (for example WhiteNoise or nginx).
- Live recognition keeps one session per browser in memory, so run one server process.

Tests: `cd django_app && ../venv/bin/python manage.py test recognition`
