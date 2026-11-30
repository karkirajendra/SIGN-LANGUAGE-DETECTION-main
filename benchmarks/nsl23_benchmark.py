"""Phase 2 benchmark on the NSL23 vowel videos: compare classifiers on landmark sequences.

Three steps, run in order:

  manifest  list the labelled clips in the unzipped archive (one row per clip)
  extract   run MediaPipe on each clip and save fixed-length landmark sequences (.npz)
  compare   leave-one-participant-out evaluation of MLP, Random Forest, SVM and the project's LSTM

Only clips whose file name matches S<participant>_<VOWEL>.mov are labelled. Cropped copies of the same
take are skipped by default, because a cropped copy in the training set and the original in the test set
would leak the same movement across the split.

    python benchmarks/nsl23_benchmark.py manifest --root DIR --out manifest.csv
    python benchmarks/nsl23_benchmark.py extract  --manifest manifest.csv --out features.npz
    python benchmarks/nsl23_benchmark.py compare  --features features.npz --out results.json

The script reports what it measures. With two participants the evaluation has two folds, so the numbers
are a sanity check, not a reliable ranking.
"""

import argparse
import csv
import json
import os
import re
import sys
import time

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

CLIP_PATTERN = re.compile(r"^S(\d+)_([A-Za-z]+)\.(mov|MOV)$")
SEQUENCE_LENGTH = 30


def _variant(folder_name):
    """'S1_NSL_Vowel_Unprepared_Bright_Cropped' -> ('Unprepared_Bright', True)."""
    name = folder_name.split("_NSL_Vowel_", 1)[-1]
    cropped = name.endswith("_Cropped")
    return name[: -len("_Cropped")] if cropped else name, cropped


def build_manifest(root, include_cropped=False):
    """Rows for every labelled clip under root. Each row: participant, condition, cropped, label, path."""
    rows = []
    for dirpath, _dirs, files in os.walk(root):
        for name in sorted(files):
            match = CLIP_PATTERN.match(name)
            if not match:
                continue
            folder = os.path.basename(dirpath)
            condition, cropped = _variant(folder)
            if cropped and not include_cropped:
                continue
            rows.append(
                {
                    "participant": f"S{match.group(1)}",
                    "condition": condition,
                    "cropped": cropped,
                    "label": match.group(2).upper(),
                    "path": os.path.join(dirpath, name),
                }
            )
    return rows


def write_manifest(rows, out_path):
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["participant", "condition", "cropped", "label", "path"])
        writer.writeheader()
        writer.writerows(rows)


def read_manifest(path):
    with open(path, newline="", encoding="utf-8") as f:
        return [{**row, "cropped": row["cropped"] == "True"} for row in csv.DictReader(f)]


def clip_sequence(video_path, tracker, extractk, resample):
    """Landmark sequence of one clip, resampled to SEQUENCE_LENGTH frames. Returns None if no frame had a pose."""
    import cv2

    from signlang.mediapipe_utils import mirror_frame

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None
    frames = []
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(extractk(tracker.process(mirror_frame(frame))))
    finally:
        cap.release()
    if not frames:
        return None
    seq = np.stack(frames).astype(np.float32)
    if not np.any(seq):
        return None
    return resample(seq, SEQUENCE_LENGTH)


def extract(manifest_rows, out_path):
    """Extract landmarks for every clip and save X (n, frames, features), y, participants, conditions, paths."""
    from signlang.data_utils import _resample
    from signlang.mediapipe_utils import create_tracker, extractk

    X, labels, participants, conditions, paths, skipped = [], [], [], [], [], []
    started = time.time()
    with create_tracker() as tracker:
        for i, row in enumerate(manifest_rows, 1):
            seq = clip_sequence(row["path"], tracker, extractk, _resample)
            if seq is None:
                skipped.append(row["path"])
                continue
            X.append(seq)
            labels.append(row["label"])
            participants.append(row["participant"])
            conditions.append(row["condition"])
            paths.append(row["path"])
            print(f"[{i}/{len(manifest_rows)}] {row['participant']} {row['label']} {row['condition']}", flush=True)
    np.savez_compressed(
        out_path,
        X=np.stack(X),
        y=np.array(labels),
        participant=np.array(participants),
        condition=np.array(conditions),
        path=np.array(paths),
    )
    print(f"saved {len(X)} clips to {out_path} in {time.time() - started:.0f} s; skipped {len(skipped)}", flush=True)
    return skipped


def _metrics(y_true, y_pred, classes, proba=None):
    from sklearn.metrics import balanced_accuracy_score, f1_score

    out = {
        "accuracy": float(np.mean(y_true == y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "per_class_accuracy": {},
    }
    for c in classes:
        mask = y_true == c
        if mask.any():
            out["per_class_accuracy"][str(c)] = float(np.mean(y_pred[mask] == c))
    if proba is not None:
        top5 = np.argsort(-proba, axis=1)[:, :5]
        out["top5_accuracy"] = float(np.mean([y_true[i] in np.asarray(classes)[top5[i]] for i in range(len(y_true))]))
    return out


def _sklearn_model(name):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC

    if name == "mlp":
        return make_pipeline(
            StandardScaler(), MLPClassifier(hidden_layer_sizes=(256, 128), max_iter=500, random_state=0)
        )
    if name == "random_forest":
        return RandomForestClassifier(n_estimators=300, random_state=0, n_jobs=-1)
    if name == "svm":
        return make_pipeline(StandardScaler(), SVC(kernel="rbf", C=10, probability=True, random_state=0))
    raise ValueError(name)


def _fit_predict_sklearn(name, X_train, y_train, X_test, classes):
    model = _sklearn_model(name)
    model.fit(X_train.reshape(len(X_train), -1), y_train)
    latencies = []
    proba = []
    for x in X_test.reshape(len(X_test), -1):
        t0 = time.perf_counter()
        proba.append(model.predict_proba(x[None])[0])
        latencies.append((time.perf_counter() - t0) * 1000)
    proba = np.stack(proba)
    pred = np.asarray(model.classes_)[np.argmax(proba, axis=1)]
    return pred, proba, latencies


def _fit_predict_lstm(X_train, y_train, X_test, classes):
    """The project's existing LSTM, trained the same way as signlang train (without augmentation)."""
    import tensorflow as tf

    from signlang.config import ARCHITECTURE
    from signlang.model_utils import build_model, compile_model

    class_index = {c: i for i, c in enumerate(classes)}
    y_idx = np.array([class_index[c] for c in y_train])
    y_onehot = np.eye(len(classes), dtype=np.float32)[y_idx]  # the model uses categorical_crossentropy
    tf.keras.utils.set_random_seed(0)
    model = compile_model(build_model(X_train.shape[1], X_train.shape[2], len(classes), ARCHITECTURE))
    model.fit(X_train, y_onehot, epochs=200, batch_size=8, verbose=0)
    latencies = []
    proba = []
    for x in X_test:
        t0 = time.perf_counter()
        proba.append(model.predict(x[None], verbose=0)[0])
        latencies.append((time.perf_counter() - t0) * 1000)
    proba = np.stack(proba)
    pred = np.asarray(classes)[np.argmax(proba, axis=1)]
    return pred, proba, latencies


def compare(features_path, out_path, models=("mlp", "random_forest", "svm", "lstm")):
    data = np.load(features_path)
    X, y = data["X"], data["y"]
    participants = data["participant"]
    classes = sorted(set(y.tolist()))
    results = {
        "clips": int(len(y)),
        "participants": sorted(set(participants.tolist())),
        "clips_per_label": {c: int(np.sum(y == c)) for c in classes},
        "folds": {},
        "models": {},
        "warning": "Leave-one-participant-out with few participants: a sanity check, not a reliable ranking.",
    }
    for name in models:
        pooled_true, pooled_pred, pooled_proba, latencies = [], [], [], []
        results["folds"][name] = {}
        for held_out in results["participants"]:
            test = participants == held_out
            train = ~test
            if train.sum() == 0 or test.sum() == 0:
                continue
            if name == "lstm":
                pred, proba, lat = _fit_predict_lstm(X[train], y[train], X[test], classes)
            else:
                pred, proba, lat = _fit_predict_sklearn(name, X[train], y[train], X[test], classes)
            fold = _metrics(y[test], pred, classes, proba)
            results["folds"][name][held_out] = fold
            pooled_true.extend(y[test].tolist())
            pooled_pred.extend(pred.tolist())
            pooled_proba.append(proba)
            latencies.extend(lat)
        if not pooled_true:
            continue
        pooled = _metrics(np.array(pooled_true), np.array(pooled_pred), classes, np.vstack(pooled_proba))
        pooled["latency_ms_mean"] = float(np.mean(latencies))
        pooled["latency_ms_p95"] = float(np.percentile(latencies, 95))
        results["models"][name] = pooled
        print(f"{name}: accuracy {pooled['accuracy']:.3f}, macro F1 {pooled['macro_f1']:.3f}", flush=True)

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("manifest")
    p.add_argument("--root", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--include-cropped", action="store_true")

    p = sub.add_parser("extract")
    p.add_argument("--manifest", required=True)
    p.add_argument("--out", required=True)

    p = sub.add_parser("compare")
    p.add_argument("--features", required=True)
    p.add_argument("--out", required=True)

    args = parser.parse_args(argv)
    if args.command == "manifest":
        rows = build_manifest(args.root, args.include_cropped)
        write_manifest(rows, args.out)
        print(f"{len(rows)} clips written to {args.out}")
    elif args.command == "extract":
        extract(read_manifest(args.manifest), args.out)
    elif args.command == "compare":
        compare(args.features, args.out)


if __name__ == "__main__":
    main()
