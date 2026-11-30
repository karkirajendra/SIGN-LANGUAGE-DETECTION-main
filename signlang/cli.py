"""Command-line interface:  signlang <command>   (or  python -m signlang <command>)

Commands:
  collect      record landmark sequences from the webcam
  train        train the LSTM; each run is saved to runs/<timestamp>/
  evaluate     test-split accuracy, per-sign report and confusion matrix
  cv           stratified k-fold cross-validation
  live         real-time recognition from the webcam
  check-hands  show the detector's Left/Right labels (run once before collecting)
  benchmark    compare the single-thread and threaded real-time pipelines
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
    "app": (None, "Open the web app (Streamlit) in the browser"),
}


def _run_app():
    """Start the Streamlit app. Needs the 'app' extra: pip install -e .[app]"""
    import os
    import subprocess
    import sys

    app_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), "webapp", "app.py")
    try:
        return subprocess.call([sys.executable, "-m", "streamlit", "run", app_file], env=os.environ.copy())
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
    args, extra = build_parser().parse_known_args(argv)
    if args.command == "app":
        return _run_app()
    module = importlib.import_module(COMMANDS[args.command][0])
    # Let commands that take arguments (benchmark seconds) receive the rest of the command line.
    import sys

    sys.argv = [f"signlang {args.command}", *extra]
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
