"""Streamlit web app for the sign language detector.

Start it with:  signlang app      (or:  streamlit run signlang/webapp/app.py)

The webcam used by Collect, Cross-validation and Live is the one on the machine running the app.
"""

import hmac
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
from signlang.config import (  # noqa: E402  # noqa: E402
    ARCHITECTURE,
    COUNTDOWN_SECONDS,
    CV_FOLDS,
    DATA_PATH,
    EPOCHS,
    MIN_HAND_RATE,  # noqa: E402
    MIRROR_CAMERA,
    MODEL_NAME,
    NORMALIZE_LANDMARKS,
    NUM_FEATURES,
    PROJECT_ROOT,
    SWAP_HAND_LABELS,
    USE_FACE_LANDMARKS,
    load_signs,
    no_sequences,
    sequence_length,
    threshold,
)
from signlang.model_meta import require_model  # noqa: E402
from signlang.quality import describe, sequence_quality  # noqa: E402
from signlang.webapp.data import (  # noqa: E402
    active_model_info,
    add_sign,
    confusion_rows,
    delete_sign_samples,
    list_cv_results,
    list_runs,
    matrix_matches,
    min_sequences_per_sign,
    small_test_warning,
    training_status,
)
from signlang.webapp.theme import (  # noqa: E402
    apply_theme,
    badge,
    bar_chart,
    confusion_chart,
    empty_state,
    page_header,
    show_badge,
)

COLORS = [(245, 117, 16), (117, 245, 16), (16, 117, 245), (245, 16, 117), (16, 245, 245), (200, 200, 40)]
# Read from the config file on every page load, so a sign added on the Dataset page appears at once.
SIGN_NAMES = load_signs()


# ---------------------------------------------------------------- helpers


def percent(value):
    return f"{value:.1%}"


def run_command(args, title):
    """Run a signlang command and stream its output into an expandable status box."""
    command = f"signlang {' '.join(args)}"
    with st.status(f"{title}...", expanded=True) as status:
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
            output.code("\n".join(lines[-150:]), language="text")
        code = proc.wait()
        if code == 0:
            status.update(label=f"{title}: finished", state="complete", expanded=False)
        else:
            status.update(label=f"{title}: stopped with exit code {code}", state="error", expanded=True)
    if code != 0:
        st.error(f"`{command}` did not finish. Check the output above and the log in logs/.")
    return code


@st.cache_resource(show_spinner="Loading model...")
def load_active_model():
    from tensorflow.keras.models import load_model

    from signlang.model_meta import check_meta
    from signlang.model_utils import check_model_input

    require_model(MODEL_NAME)
    model = load_model(MODEL_NAME)
    check_model_input(model, sequence_length, NUM_FEATURES)
    check_meta(MODEL_NAME)
    return model


# ---------------------------------------------------------------- pages


def page_dashboard():
    page_header("Dashboard", "Your data, the active model and every experiment in one place.")
    info = active_model_info()
    runs = list_runs()
    cv_runs = list_cv_results()
    counts = storage.count_sequences()
    total = sum(counts.values())

    model_ready = info["exists"] and info["has_meta"]
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.metric("Active model", "Ready" if model_ready else "Not trained")
    with k2:
        if runs:
            delta = None
            if len(runs) > 1:
                delta = f"{(runs[0]['test_accuracy'] - runs[1]['test_accuracy']) * 100:+.1f} pts vs previous"
            st.metric("Test accuracy", percent(runs[0]["test_accuracy"]), delta=delta)
        else:
            st.metric("Test accuracy", "-")
    with k3:
        st.metric("Sequences stored", f"{total}", help=f"Across {len(counts)} sign(s)")
    with k4:
        if cv_runs:
            cv = cv_runs[0]
            st.metric("Cross-validation", percent(cv["mean_accuracy"]), help=f"Mean over {cv['folds']} folds")
        else:
            st.metric("Cross-validation", "-")

    left, right = st.columns([3, 2], gap="large")
    with left:
        st.subheader("Sequences per sign")
        if counts:
            rows = [{"sign": s, "sequences": counts.get(s, 0)} for s in SIGN_NAMES]
            st.altair_chart(bar_chart(rows, "sign", "sequences"), use_container_width=True)
            st.caption(f"Target: {no_sequences} sequences per sign.")
        else:
            empty_state("No data yet", "Record samples on the **Collect** page to get started.")
    with right:
        st.subheader("Latest model")
        if runs:
            latest = runs[0]
            with st.container(border=True):
                st.markdown(f"**Run** `{latest['run']}`")
                if warning := small_test_warning(latest):
                    st.warning(warning)
                st.markdown(
                    f"{badge(latest['settings'].get('architecture', ARCHITECTURE), 'info')} "
                    f"{badge(f'{latest['epochs_run']} epochs', 'info')}",
                    unsafe_allow_html=True,
                )
                if matrix_matches(latest["confusion_matrix"], SIGN_NAMES):
                    st.altair_chart(
                        confusion_chart(confusion_rows(latest["confusion_matrix"], SIGN_NAMES), SIGN_NAMES),
                        use_container_width=True,
                    )
                else:
                    st.caption("This run was trained on different signs. Train again to see its confusion matrix.")
        else:
            if model_ready:
                empty_state(
                    "Model found, no run record",
                    "The active model was not trained through the app, so no metrics are shown.",
                )
            else:
                empty_state("No trained model", "Train on the **Train** page. Results appear here.")

    st.subheader("Training runs")
    if runs:
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Run": r["run"],
                        "Test accuracy": percent(r["test_accuracy"]),
                        "Epochs": r["epochs_run"],
                        "Architecture": r["settings"].get("architecture", "-"),
                    }
                    for r in runs
                ]
            ),
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.caption("No training runs yet.")

    st.subheader("Cross-validation")
    if cv_runs:
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Run": c["run"],
                        "Mean accuracy": percent(c["mean_accuracy"]),
                        "Std": f"{c['std_accuracy']:.3f}",
                        "Folds": c["folds"],
                        "Architecture": c["architecture"],
                    }
                    for c in cv_runs
                ]
            ),
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.caption("No cross-validation results yet. Run it on the **Cross-validation** page.")


def page_collect():
    page_header("Collect samples", "Record short videos of each sign. The camera must see the signer's upper body.")
    counts = storage.count_sequences()

    settings_col, preview_col = st.columns([1, 2], gap="large")
    with settings_col:
        with st.container(border=True):
            sign = st.selectbox("Sign", SIGN_NAMES)
            count = st.number_input("Videos to record", min_value=1, max_value=100, value=5, step=1)
            st.metric("Stored for this sign", counts.get(sign, 0), help=f"Target: {no_sequences}")
            start = st.button("Start recording", type="primary", use_container_width=True)
            st.caption(
                f"Each video is {sequence_length} frames after a {COUNTDOWN_SECONDS:g}-second countdown. "
                "New videos are added after the existing ones."
            )
        status = st.empty()
        progress = st.progress(0.0)

    with preview_col:
        preview = st.empty()
        if not start:
            preview.info("The camera preview appears here when recording starts.")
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
    existing = counts.get(sign, 0)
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
                    status.info(f"Video {i + 1} of {int(count)} starts in {remaining} s")
                    preview.image(cv2.cvtColor(mirror_frame(frame), cv2.COLOR_BGR2RGB), use_column_width="always")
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
                    preview.image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), use_column_width="always")
                    status.info(
                        f"Recording '{sign}': video {i + 1} of {int(count)}, frame {f + 1} of {sequence_length}"
                    )
                    done += 1
                    progress.progress(min(done / total_frames, 1.0), text=f"{done} of {total_frames} frames")
                data = np.stack(frames)
                storage.save_sequence(sign, existing + i, data)
                quality = sequence_quality(data)
                status.info(f"Video {i + 1} saved. {describe(quality, MIN_HAND_RATE)}")
        total_now = storage.count_sequences().get(sign, 0)
        where = "database" if storage.using_database() else f"MP_Data/{sign}/"
        status.success(
            f"Saved {int(count)} video(s) for '{sign}'. You now have {total_now} of {no_sequences} " f"({where})."
        )
    finally:
        cap.release()


def page_train():
    page_header("Train", "Train the model on all stored samples. Each run is saved and becomes the active model.")
    counts = storage.count_sequences()
    status = training_status(counts, SIGN_NAMES)
    ready = status["ready"]

    st.subheader("Videos per sign")
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Sign": s,
                    "Videos": status["have"][s],
                    "Needed": status["needed"],
                    "Status": "Ready"
                    if s not in status["short"]
                    else f"Record {status['needed'] - status['have'][s]} more",
                }
                for s in SIGN_NAMES
            ]
        ),
        hide_index=True,
        use_container_width=True,
    )

    with st.container(border=True):
        c1, c2, c3 = st.columns(3)
        c1.metric("Architecture", ARCHITECTURE)
        c2.metric("Max epochs", EPOCHS, help="Early stopping usually finishes sooner")
        c3.metric("Signs", len(SIGN_NAMES))
        if not ready:
            st.warning(
                f"Each sign needs at least {status['needed']} videos before training. "
                f"Record more on the Collect page: {', '.join(status['short'])}."
            )
        if st.button("Start training", type="primary", disabled=not ready):
            run_command(["train"], "Training")

    runs = list_runs()
    if runs:
        latest = runs[0]
        st.subheader("Latest run")
        m1, m2, m3 = st.columns(3)
        m1.metric("Test accuracy", percent(latest["test_accuracy"]))
        m2.metric("Epochs run", latest["epochs_run"])
        m3.metric("Run", latest["run"])


def page_evaluate():
    page_header("Evaluate", "Accuracy and per-sign results on the held-out test split of the active model.")
    info = active_model_info()
    if not info["exists"]:
        empty_state("No active model", "Train a model first, on the **Train** page.")
        return
    if st.button("Evaluate active model", type="primary"):
        run_command(["evaluate"], "Evaluating")


def page_cross_validation():
    page_header(
        "Cross-validation",
        f"{CV_FOLDS}-fold stratified cross-validation: every sequence is tested by a model that never saw it. "
        "The most reliable accuracy estimate when data is limited.",
    )
    counts = storage.count_sequences()
    needed = CV_FOLDS
    short = [s for s in SIGN_NAMES if counts.get(s, 0) < needed]
    with st.container(border=True):
        st.markdown(
            f"Runs {CV_FOLDS} folds with the **{ARCHITECTURE}** architecture. "
            "Takes several minutes on CPU. Results are saved to `runs/cv-*/`."
        )
        if short:
            st.warning(f"Need at least {needed} videos per sign. Short: {', '.join(short)}.")
        if st.button("Run cross-validation", type="primary", disabled=bool(short)):
            run_command(["cv"], "Cross-validation")

    results = list_cv_results()
    st.subheader("Results")
    if not results:
        empty_state("No results yet", "Run cross-validation above. Each run appears here.")
        return

    labels = [f"{r['run']}  ({r['architecture']}, {r['folds']} folds)" for r in results]
    choice = st.selectbox("Run", labels, index=0)
    cv = results[labels.index(choice)]

    m1, m2, m3 = st.columns(3)
    m1.metric("Mean accuracy", percent(cv["mean_accuracy"]))
    m2.metric("Standard deviation", f"{cv['std_accuracy']:.3f}")
    m3.metric("Folds", cv["folds"])

    left, right = st.columns(2, gap="large")
    with left:
        st.markdown("**Accuracy per fold**")
        fold_rows = [{"fold": f"Fold {i + 1}", "accuracy": a} for i, a in enumerate(cv["fold_accuracy"])]
        st.altair_chart(bar_chart(fold_rows, "fold", "accuracy", height=220), use_container_width=True)
    with right:
        st.markdown("**Confusion matrix (all folds pooled)**")
        if matrix_matches(cv["confusion_matrix"], SIGN_NAMES):
            st.altair_chart(
                confusion_chart(confusion_rows(cv["confusion_matrix"], SIGN_NAMES), SIGN_NAMES),
                use_container_width=True,
            )
        else:
            st.caption("This run was done on different signs. Run cross-validation again to see its matrix.")

    st.markdown("**Per sign**")
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Sign": s,
                    "Precision": round(cv["per_sign"][s]["precision"], 3),
                    "Recall": round(cv["per_sign"][s]["recall"], 3),
                    "F1": round(cv["per_sign"][s]["f1-score"], 3),
                    "Sequences": cv["sequences_per_sign"].get(s, 0),
                }
                for s in SIGN_NAMES
            ]
        ),
        use_container_width=True,
        hide_index=True,
    )


def page_live():
    page_header("Live recognition", "Recognised signs appear as a sentence. Switching page stops the camera.")
    start = st.button("Start camera", type="primary")
    if not start:
        info = active_model_info()
        if not info["exists"]:
            empty_state("No active model", "Train a model first, then return here.")
        else:
            st.info("Press **Start camera** to begin.")
        return

    try:
        model = load_active_model()
    except ValueError as err:
        st.error(str(err))
        return

    from signlang.live import Recognizer
    from signlang.mediapipe_utils import create_tracker, mirror_frame
    from signlang.visualization import prob_viz

    video_col, info_col = st.columns([3, 2], gap="large")
    with info_col:
        sentence_box = st.empty()
        hands_box = st.empty()
        st.markdown("**Confidence**")
        bars = [st.empty() for _ in SIGN_NAMES]
    with video_col:
        preview = st.empty()

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        st.error("Cannot open the webcam on this machine.")
        return
    try:
        with create_tracker() as tracker:
            recognizer = Recognizer(model, tracker, SIGN_NAMES, threshold)
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                image = recognizer.process(mirror_frame(frame))
                if recognizer.avg is not None:
                    image = prob_viz(recognizer.avg, SIGN_NAMES, image, COLORS)
                    for i, name in enumerate(SIGN_NAMES):
                        p = float(recognizer.avg[i])
                        bars[i].progress(min(max(p, 0.0), 1.0), text=f"{name}  {p:.0%}")
                sentence_box.markdown(
                    f'<div class="sl-sentence">{" ".join(recognizer.sentence) or "&nbsp;"}</div>',
                    unsafe_allow_html=True,
                )
                hands_box.markdown(
                    badge("Hands detected", "ok") if recognizer.hands_ok else badge("No hands", "warn"),
                    unsafe_allow_html=True,
                )
                preview.image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), use_column_width="always")
    finally:
        cap.release()


def review_recordings():
    """Check each recording by eye: step through its frames as a skeleton, and delete bad ones."""
    from signlang.review import render_frame, sequence_bounds

    st.subheader("Review recordings")
    with st.container(border=True):
        sign = st.selectbox("Sign", SIGN_NAMES, key="review_sign")
        numbers = storage.list_sequences(sign)
        if not numbers:
            st.caption("No recordings for this sign yet.")
            return
        qualities = {n: sequence_quality(storage.load_sequence(sign, n)) for n in numbers}
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Recording": n,
                        "Frames": qualities[n]["frames"],
                        "Hands visible": f"{qualities[n]['hand_rate']:.0%}",
                        "Pose visible": f"{qualities[n]['pose_rate']:.0%}",
                    }
                    for n in numbers
                ]
            ),
            hide_index=True,
            use_container_width=True,
        )
        recording = st.selectbox("Recording", numbers, key=f"review_seq_{sign}")
        data = storage.load_sequence(sign, recording)
        frame_no = st.slider("Frame", 1, len(data), 1, key=f"review_frame_{sign}_{recording}") - 1
        bounds = sequence_bounds(data)
        left, right = st.columns([3, 2], gap="large")
        with left:
            picture = render_frame(data[frame_no], bounds)
            st.image(cv2.cvtColor(picture, cv2.COLOR_BGR2RGB), caption=f"Frame {frame_no + 1} of {len(data)}")
        with right:
            st.markdown(describe(qualities[recording], MIN_HAND_RATE))
            st.caption(
                "Magenta: pose. Blue: right hand. Green: left hand. Points that were not detected are not drawn."
            )
            confirm = st.checkbox(f"Confirm deleting recording {recording} of '{sign}'", key=f"confirm_rec_{sign}")
            if st.button("Delete this recording", disabled=not confirm, key=f"delete_rec_{sign}_{recording}"):
                storage.delete_sequence(sign, recording)
                st.toast(f"Deleted recording {recording} of '{sign}'.")
                st.rerun()


def page_dataset():
    page_header("Dataset", "Stored sequences per sign, and removing a sign's data.")
    added = st.session_state.pop("flash_sign_added", None)
    if added:
        st.success(f"Added '{added}'. You can record it now on the Collect page.")
    counts = storage.count_sequences()
    rows = [{"Sign": s, "Sequences": counts.get(s, 0), "Target": no_sequences} for s in SIGN_NAMES]
    st.altair_chart(
        bar_chart([{"sign": s, "sequences": counts.get(s, 0)} for s in SIGN_NAMES], "sign", "sequences", 220),
        use_container_width=True,
    )
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    st.caption(f"Storage: {'database' if storage.using_database() else 'files under MP_Data/'}")

    st.subheader("Delete a sign's samples")
    with st.container(border=True):
        st.markdown("Removes every stored video for one sign. **This cannot be undone.**")
        for s in SIGN_NAMES:
            c1, c2 = st.columns([3, 1])
            with c1:
                confirm = st.checkbox(f"Confirm deleting all '{s}' samples", key=f"confirm_{s}")
            with c2:
                if st.button(f"Delete '{s}'", key=f"delete_{s}", disabled=not confirm, use_container_width=True):
                    delete_sign_samples(s)
                    st.toast(f"Deleted samples for '{s}'.")
                    st.rerun()

    review_recordings()

    st.subheader("Add a sign")
    with st.container(border=True):
        st.markdown(
            "**To add a sign:**\n"
            "1. Add its name below. It is saved to `configs/default.yaml` and appears straight away.\n"
            "2. Record videos for it on the **Collect** page, at least "
            f"{min_sequences_per_sign(len(SIGN_NAMES) + 1)} for training to work.\n"
            "3. Train again on the **Train** page. The old model doesn't know the new sign."
        )
        with st.form("add_sign", clear_on_submit=True):
            new_name = st.text_input("New sign name", placeholder="for example: thanks")
            submitted = st.form_submit_button("Add sign", type="primary")
        if submitted:
            try:
                added = add_sign(new_name, SIGN_NAMES)
            except (ValueError, OSError) as err:
                st.error(str(err))
            else:
                st.session_state["flash_sign_added"] = added
                st.rerun()


def page_settings():
    page_header("Settings", "The active configuration. Change it in configs/default.yaml, then restart the app.")
    groups = {
        "Signs and capture": {
            "Signs": ", ".join(SIGN_NAMES),
            "Videos per sign": no_sequences,
            "Frames per video": sequence_length,
            "Countdown": f"{COUNTDOWN_SECONDS:g} s",
            "Mirror camera": "on" if MIRROR_CAMERA else "off",
            "Swap hand labels": "on" if SWAP_HAND_LABELS else "off",
        },
        "Features and model": {
            "Face landmarks": "on" if USE_FACE_LANDMARKS else "off",
            "Normalised coordinates": "on" if NORMALIZE_LANDMARKS else "off",
            "Features per frame": NUM_FEATURES,
            "Architecture": ARCHITECTURE,
            "Data folder": os.path.relpath(DATA_PATH, PROJECT_ROOT),
            "Active model": os.path.relpath(MODEL_NAME, PROJECT_ROOT),
        },
        "Recognition and storage": {
            "Prediction threshold": f"{threshold:.2f}",
            "Storage": "database" if storage.using_database() else "files",
            "Cross-validation folds": CV_FOLDS,
        },
    }
    cols = st.columns(len(groups), gap="large")
    for col, (title, items) in zip(cols, groups.items(), strict=False):
        with col:
            with st.container(border=True):
                st.markdown(f"**{title}**")
                st.dataframe(
                    pd.DataFrame({"Setting": list(items), "Value": [str(v) for v in items.values()]}),
                    hide_index=True,
                    use_container_width=True,
                )


@st.cache_resource(show_spinner="Loading face model...")
def load_face_landmarker():
    from signlang.golden_ratio import create_face_landmarker

    return create_face_landmarker()


def page_golden_ratio():
    page_header(
        "Golden ratio face analysis",
        "Scores how closely a face's proportions match the golden ratio (1.618), from 1 to 100. "
        "This measures proportion only. It is not a judgement of how attractive someone is.",
    )
    upload_tab, camera_tab = st.tabs(["Upload a photo", "Use camera"])
    with upload_tab:
        uploaded = st.file_uploader("Photo", type=["jpg", "jpeg", "png"], label_visibility="collapsed")
    with camera_tab:
        captured = st.camera_input("Take a photo", label_visibility="collapsed")

    source = uploaded or captured
    if source is None:
        empty_state("No photo yet", "Upload a straight-on photo of one face, or take one with the camera.")
        return

    from signlang.golden_ratio import PHI, analyze_image

    image = cv2.imdecode(np.frombuffer(source.getvalue(), np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        st.error("Could not read this image. Try a JPG or PNG file.")
        return
    result = analyze_image(image, load_face_landmarker())
    if result is None:
        empty_state("No face found", "Try a clearer, well-lit photo with the face looking at the camera.")
        return

    photo_col, result_col = st.columns([2, 3], gap="large")
    with photo_col:
        st.image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), use_column_width="always")
    with result_col:
        st.metric("Golden ratio score", f"{result.score} / 100")
        show_badge(result.category, "ok" if result.score >= 70 else "warn" if result.score >= 40 else "bad")
        st.progress(result.score / 100)
        for message in result.warnings:
            st.warning(message)
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Proportion": m.name,
                        "Measured": round(m.value, 2),
                        "Golden ratio": round(PHI, 2),
                        "Closeness": f"{m.closeness:.0%}",
                    }
                    for m in result.measures
                ]
            ),
            hide_index=True,
            use_container_width=True,
        )
        st.caption(
            "Score = average closeness of each proportion to 1.618, scaled to 1–100. "
            "Fixed formula: no training data is used."
        )


PAGES = {
    "Dashboard": (page_dashboard, "📊"),
    "Collect": (page_collect, "🎥"),
    "Train": (page_train, "🧠"),
    "Evaluate": (page_evaluate, "✅"),
    "Cross-validation": (page_cross_validation, "🔁"),
    "Live": (page_live, "🤟"),
    "Dataset": (page_dataset, "🗂️"),
    "Settings": (page_settings, "⚙️"),
    "Golden ratio": (page_golden_ratio, "📐"),
}


def render_sidebar():
    with st.sidebar:
        st.markdown('<div class="sl-brand">🤟 Sign Language</div>', unsafe_allow_html=True)
        st.markdown('<div class="sl-brand-sub">MediaPipe + neural network</div>', unsafe_allow_html=True)
        st.divider()
        labels = [f"{icon}  {name}" for name, (_, icon) in PAGES.items()]
        choice = st.radio("Navigate", labels, label_visibility="collapsed")
        st.divider()
        info = active_model_info()
        show_badge(
            "Model ready" if info["exists"] and info["has_meta"] else "No model", "ok" if info["exists"] else "warn"
        )
        counts = storage.count_sequences()
        st.caption(
            f"{sum(counts.values())} sequences · {ARCHITECTURE} · {'database' if storage.using_database() else 'files'}"
        )
    return choice.split("  ", 1)[1]


def require_login():
    """Optional password gate. Set SIGNLANG_APP_PASSWORD to enable it; without it the app is open.

    This protects the app from other people on the same network. It is not a substitute for
    proper accounts if the app is ever published to the internet.
    """
    expected = os.getenv("SIGNLANG_APP_PASSWORD", "")
    if not expected or st.session_state.get("signed_in"):
        return True
    st.markdown("### 🤟 Sign in")
    with st.form("login"):
        password = st.text_input("Password", type="password")
        submitted = st.form_submit_button("Sign in", type="primary")
    if submitted:
        if hmac.compare_digest(password, expected):
            st.session_state["signed_in"] = True
            st.rerun()
        st.error("Wrong password.")
    return False


def main():
    st.set_page_config(page_title="Sign Language Detection", page_icon="🤟", layout="wide")
    apply_theme()
    if not require_login():
        return
    page = render_sidebar()
    PAGES[page][0]()


main()
