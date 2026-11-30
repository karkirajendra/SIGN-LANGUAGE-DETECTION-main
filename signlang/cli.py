"""Command-line interface:  signlang <command>   (or  python -m signlang <command>)

Commands:
  collect      record landmark sequences from the webcam
  train        train the LSTM; each run is saved to runs/<timestamp>/
  evaluate     test-split accuracy, per-sign report and confusion matrix
  cv           stratified k-fold cross-validation
  live         real-time recognition from the webcam
  check-hands  show the detector's Left/Right labels (run once before collecting)
  benchmark    compare the single-thread and threaded real-time pipelines
  import       import recorded video files as training data for one sign
"""

import argparse
import importlib

COMMANDS = {
    "collect": ("signlang.commands.collect", "Record landmark sequences from the webcam"),
    "train": ("signlang.commands.train", "Train the model and save the run"),
    "evaluate": ("signlang.commands.evaluate", "Evaluate the active model on the test split"),
    "cv": ("signlang.commands.cv", "Run k-fold cross-validation"),
    "live": ("signlang.commands.realtime", "Real-time recognition from the webcam"),
    "check-hands": ("signlang.commands.check_hands", "Check the Left/Right hand labels"),
    "benchmark": ("signlang.commands.benchmark", "Benchmark the real-time pipeline"),
    "export": ("signlang.commands.export", "Export the active model to TensorFlow Lite"),
    "import": ("signlang.commands.import_video", "Import recorded video files as training data"),
    "app": (None, "Open the web app (Streamlit) in the browser"),
}


def _run_app():
    """Start the Streamlit app. Needs the 'app' extra: pip install -e .[app]"""
    import os
    import subprocess
    import sys

    app_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), "webapp", "app.py")
    # Only this computer can reach the app unless you set SIGNLANG_APP_HOST=0.0.0.0 on purpose.
    host = os.getenv("SIGNLANG_APP_HOST", "127.0.0.1")
    command = [
        sys.executable, "-m", "streamlit", "run", app_file,
        "--server.address", host,
        "--browser.gatherUsageStats", "false",
    ]  # fmt: skip
    try:
        return subprocess.call(command, env=os.environ.copy())
    except KeyboardInterrupt:
        print("\nStopped.")
        return 130


def build_parser():
    parser = argparse.ArgumentParser(prog="signlang", description="Sign language detection with MediaPipe and LSTM.")
    sub = parser.add_subparsers(dest="command", required=True, metavar="command")
    for name, (_, help_text) in COMMANDS.items():
        sub.add_parser(name, help=help_text)
    return parser


def main(argv=None):
    import sys

    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] not in COMMANDS:
        build_parser().parse_args(argv)  # prints help, or reports an unknown command
        return 0
    command, rest = argv[0], argv[1:]
    if command == "app":
        return _run_app()
    module = importlib.import_module(COMMANDS[command][0])
    # Each command reads its own arguments (for example `signlang import --sign hello clip.mp4`, `--help`).
    sys.argv = [f"signlang {command}", *rest]
    try:
        module.main()
    except KeyboardInterrupt:
        print("\nStopped.")
        return 130
    except RuntimeError as err:  # data or setup problems: say what to do, without a traceback
        raise SystemExit(f"Error: {err}") from err
    return 0


if __name__ == "__main__":
    main()
