"""Streamlit web app for the sign language detector.

Start it with:  signlang app      (or:  streamlit run signlang/webapp/app.py)

The webcam used by Collect and Live is the one on the machine running the app.
"""

import math
import os
import subprocess
import sys
import time

import cv2
import numpy as np
import pandas as pd
import streamlit as st

# Make the `signlang` package importable when this file is run directly by Streamlit.
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from signlang import storage  # noqa: E402
from signlang.config import (  # noqa: E402
    COUNTDOWN_SECONDS,
    MIRROR_CAMERA,
    MODEL_NAME,
    NORMALIZE_LANDMARKS,
    NUM_FEATURES,
    SWAP_HAND_LABELS,
    USE_FACE_LANDMARKS,
    no_sequences,
    sequence_length,
    signs,
    threshold,
)
from signlang.webapp.data import active_model_info, delete_sign_samples, list_runs  # noqa: E402

COLORS = [(245, 117, 16), (117, 245, 16), (16, 117, 245), (245, 16, 117), (16, 245, 245), (200, 200, 40)]


def run_command(args):
    """Run a signlang command and stream its output into the page."""
    output = st.empty()
    lines = []
    proc = subprocess.Popen(
        [sys.executable, "-m", "signlang", *args],
        cwd=PROJECT_ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        env=os.environ.copy(),
    )
    for line in proc.stdout:
        lines.append(line.rstrip())
        output.code("\n".join(lines[-200:]))
    code = proc.wait()
    if code == 0:
        st.success(f"`signlang {' '.join(args)}` finished.")
    else:
        st.error(f"`signlang {' '.join(args)}` stopped with exit code {code}. See the output above.")


def page_dashboard():
    st.header("Dashboard")
    info = active_model_info()
    runs = list_runs()
    counts = storage.count_sequences()

    c1, c2, c3 = st.columns(3)
    c1.metric("Active model", "ready" if info["exists"] and info["has_meta"] else "not trained")
    c2.metric("Test accuracy (latest run)", f"{runs[0]['test_accuracy']:.1%}" if runs else "-")
    c3.metric("Training runs", len(runs))

    st.subheader("Sequences per sign")
    if counts:
        st.bar_chart(pd.DataFrame({"sign": list(counts), "sequences": list(counts.values())}), x="sign", y="sequences")
    else:
        st.info("No data yet. Use the Collect page to record samples.")

    st.subheader("Training runs")
    if runs:
        rows = [
            {
                "run": r["run"],
                "test accuracy": round(r["test_accuracy"], 4),
                "epochs": r["epochs_run"],
                "folder": r["folder"],
            }
            for r in runs
        ]
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    else:
        st.info("No training runs yet. Use the Train page.")


def page_collect():
    st.header("Collect samples")
    st.caption("New videos are added after any existing ones for the sign. Switching page stops recording.")
    sign = st.selectbox("Sign", [str(s) for s in signs])
    count = st.number_input("Videos to record", min_value=1, max_value=100, value=5, step=1)
    start = st.button("Start recording", type="primary")
    status = st.empty()
    progress = st.progress(0.0)
    preview = st.empty()
    if not start:
        return

    from signlang.mediapipe_utils import (
        create_tracker,
        draw_styled_landmarks,
        extractk,
        mediapipe_detection,
        mirror_frame,
    )

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        st.error("Cannot open the webcam on this machine.")
        return
    existing = storage.count_sequences().get(sign, 0)
    total_frames = int(count) * sequence_length
    done = 0
    try:
        with create_tracker() as tracker:
            for i in range(int(count)):
                end = time.monotonic() + COUNTDOWN_SECONDS
                while time.monotonic() < end:
                    ok, frame = cap.read()
                    if not ok:
                        st.error("Webcam read failed.")
                        return
                    remaining = math.ceil(end - time.monotonic())
                    status.info(f"Video {i + 1}/{int(count)} starts in {remaining} s")
                    preview.image(cv2.cvtColor(mirror_frame(frame), cv2.COLOR_BGR2RGB))
                    time.sleep(0.03)

                frames = []
                for f in range(sequence_length):
                    ok, frame = cap.read()
                    if not ok:
                        st.error("Webcam read failed.")
                        return
                    image, results = mediapipe_detection(mirror_frame(frame), tracker)
                    draw_styled_landmarks(image, results)
                    frames.append(extractk(results))
                    preview.image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
                    status.info(f"Recording '{sign}' video {i + 1}/{int(count)}: frame {f + 1}/{sequence_length}")
                    done += 1
                    progress.progress(min(done / total_frames, 1.0))
                storage.save_sequence(sign, existing + i, np.stack(frames))
        st.success(f"Saved {int(count)} video(s) for '{sign}'.")
    finally:
        cap.release()


def page_train():
    st.header("Train")
    st.caption("Trains on all stored samples. Each run is kept in runs/ and becomes the active model.")
    if st.button("Start training", type="primary"):
        run_command(["train"])


def page_evaluate():
    st.header("Evaluate")
    st.caption("Accuracy, per-sign precision and recall, and the confusion matrix on the test split.")
    if st.button("Evaluate active model", type="primary"):
        run_command(["evaluate"])


@st.cache_resource(show_spinner="Loading model...")
def load_active_model():
    from tensorflow.keras.models import load_model

    from signlang.model_meta import check_meta
    from signlang.model_utils import check_model_input

    model = load_model(MODEL_NAME)
    check_model_input(model, sequence_length, NUM_FEATURES)
    check_meta(MODEL_NAME)
    return model


def page_live():
    st.header("Live recognition")
    st.caption("Shows the recognized sentence and confidence bars. Switching page stops it.")
    start = st.button("Start", type="primary")
    sentence_box = st.empty()
    preview = st.empty()
    if not start:
        return
    try:
        model = load_active_model()
    except ValueError as err:
        st.error(str(err))
        return

    from signlang.live import Recognizer
    from signlang.mediapipe_utils import create_tracker, mirror_frame
    from signlang.visualization import prob_viz

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        st.error("Cannot open the webcam on this machine.")
        return
    try:
        with create_tracker() as tracker:
            recognizer = Recognizer(model, tracker, signs, threshold)
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                image = recognizer.process(mirror_frame(frame))
                if recognizer.avg is not None:
                    image = prob_viz(recognizer.avg, signs, image, COLORS)
                sentence_box.subheader("Sentence: " + (" ".join(recognizer.sentence) or "..."))
                preview.image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    finally:
        cap.release()


def page_dataset():
    st.header("Dataset")
    counts = storage.count_sequences()
    rows = [{"sign": str(s), "sequences": counts.get(str(s), 0)} for s in signs]
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    st.caption(f"Storage: {'database' if storage.using_database() else 'files under MP_Data/'}")

    st.subheader("Delete samples")
    st.caption("Removes every stored video for one sign. This cannot be undone.")
    for s in [str(s) for s in signs]:
        confirm = st.checkbox(f"I want to delete all '{s}' samples", key=f"confirm_{s}")
        if confirm and st.button(f"Delete '{s}' samples", key=f"delete_{s}"):
            delete_sign_samples(s)
            st.success(f"Deleted samples for '{s}'.")
            st.rerun()


def page_settings():
    st.header("Settings")
    st.caption(
        "Read from configs/default.yaml. Environment variables override them. Edit the file, then restart the app."
    )
    rows = {
        "signs": ", ".join(str(s) for s in signs),
        "sequences per sign": no_sequences,
        "frames per sequence": sequence_length,
        "features per frame": NUM_FEATURES,
        "use face landmarks": USE_FACE_LANDMARKS,
        "normalize landmarks": NORMALIZE_LANDMARKS,
        "mirror camera": MIRROR_CAMERA,
        "swap hand labels": SWAP_HAND_LABELS,
        "prediction threshold": threshold,
        "active model": MODEL_NAME,
        "storage": "database" if storage.using_database() else "files",
    }
    st.table(pd.DataFrame({"setting": list(rows), "value": [str(v) for v in rows.values()]}))


def main():
    st.set_page_config(page_title="Sign Language Detection", layout="wide")
    pages = {
        "Dashboard": page_dashboard,
        "Collect": page_collect,
        "Train": page_train,
        "Evaluate": page_evaluate,
        "Live": page_live,
        "Dataset": page_dataset,
        "Settings": page_settings,
    }
    choice = st.sidebar.radio("Go to", list(pages))
    pages[choice]()


main()
