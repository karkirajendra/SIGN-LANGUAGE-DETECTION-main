# Sign Language Detection using MediaPipe & LSTM

Real-time sign language recognition from a webcam. MediaPipe Tasks tracks body and hand landmarks, and an LSTM classifies 30-frame sequences of those landmarks.
The project covers data collection, training, cross-validation, evaluation and live prediction.

## Requirements

- Python 3.12 (tested)
- A webcam

```bash
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

The pins in `requirements.txt` are the verified combination. Newer MediaPipe releases removed the `mp.solutions` API, and newer TensorFlow and NumPy versions conflict with the pinned MediaPipe.

The MediaPipe model files (about 17 MB) download automatically into `models/` on first run.

## Project structure

```
src/
  config.py            settings (signs, paths, thresholds, database URL)
  mediapipe_utils.py   landmark tracking (MediaPipe Tasks) and feature extraction
  storage.py           saves and loads sequences (PostgreSQL/MySQL or .npy files)
  data_utils.py        loading, train/test split, augmentation
  model_utils.py       LSTM model
  visualization.py     on-screen panels, bars and hints
scripts/
  collect_data.py      record sequences from the webcam
  train_model.py       train and save the model
  evaluate_model.py    test-split accuracy, per-sign report and confusion matrix
  cross_validate.py    k-fold cross-validation
  realtime_detection.py  live prediction
tests/test_core.py     unit tests (no webcam needed)
```

## Configuration

All settings live in `src/config.py`. The most useful ones:

| Setting | Default | Meaning |
|---|---|---|
| `signs` | `["please", "yes"]` | The signs to detect. Replace with your own. |
| `no_sequences` / `sequence_length` | `30` / `30` | Sequences per sign / frames per sequence |
| `COUNTDOWN_SECONDS` | `3` | Pause before each recorded sequence |
| `USE_FACE_LANDMARKS` | off | Add face landmarks to the features (env `USE_FACE_LANDMARKS=1`) |
| `threshold` | `0.8` | Minimum smoothed confidence to accept a sign |
| `SMOOTHING_WINDOW` | `5` | Number of recent predictions averaged |
| `EPOCHS` / `EARLY_STOPPING_PATIENCE` | `800` / `40` | Training length; early stopping usually ends sooner |
| `AUGMENT_COPIES` | `2` | Augmented copies of each training sequence (0 to disable) |

### Storing data in a database (optional)

By default, sequences are saved as `.npy` files under `MP_Data/`. To use PostgreSQL or MySQL instead, set `DATABASE_URL`:

```bash
export DATABASE_URL="postgresql+psycopg2://user:password@localhost:5432/signs"
# or: export DATABASE_URL="mysql+pymysql://user:password@localhost:3306/signs"
```

Create the empty database first. The tables (`sign_samples`, `model_runs`) are created automatically.
Re-collecting a sign replaces its earlier samples. Don't commit credentials; keep them in the environment or a `.env` file.

## Usage

Run every command from the project root.

**1. Collect data.** Perform each sign when prompted. Use good lighting, and vary your angle and distance.

```bash
python -m scripts.collect_data
```

Each sign records 30 sequences of 30 frames. A countdown runs before each sequence. Press **Q** to stop; an interrupted sequence is discarded.

**2. Train.**

```bash
python -m scripts.train_model
```

Training uses early stopping and keeps the best model in `sign1.keras`. TensorBoard logs go to `Logs/` (`tensorboard --logdir Logs`).

**3. Evaluate** on the held-out test split. It prints accuracy, precision and recall per sign, and a confusion matrix.

```bash
python -m scripts.evaluate_model
```

**4. Cross-validate** (optional, more reliable with little data). Runs stratified k-fold and reports mean and standard deviation.

```bash
python -m scripts.cross_validate
```

**5. Live detection.** Press **Q** to quit.

```bash
python -m scripts.realtime_detection
```

The screen shows the recognized sentence, confidence bars, whether hands are detected, and the frame rate.

## Tests

```bash
python -m pytest -q tests
```

## Tips

- Collect at least 30 sequences per sign, from several sessions and lighting conditions.
- Compare with and without `USE_FACE_LANDMARKS=1` using `cross_validate`, and keep whichever scores better.
- If predictions flicker, raise `SMOOTHING_WINDOW` or `threshold`.
- Check the per-sign report in `evaluate_model` to find signs that get confused with each other.
