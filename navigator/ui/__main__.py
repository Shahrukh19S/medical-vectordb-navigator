"""Launch the search page: `python -m navigator.ui [--port N] [--hosted]`, or `--build-space` to write the Space folder.

Local by default: the page listens on this computer only, never creates a public link, and offers a written answer
(through the keys in your own settings). `--hosted` runs it as the hosted page behaves (search and citations only,
with the daily limit), to try that mode without a host. The host's platform sets the same mode by itself.
"""

from __future__ import annotations

# argparse: the command-line options
import argparse

# sys: the exit status
import sys

from navigator.ui import page_logic


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m navigator.ui", description=__doc__.splitlines()[0])
    parser.add_argument("--port", type=int, default=None, help="the local port (default: the first free one from 7860)")
    parser.add_argument("--hosted", action="store_true", help="behave as the hosted page does (no written answers)")
    parser.add_argument("--build-space", action="store_true", help="write the folder to upload to the hosting Space")
    args = parser.parse_args(argv)
    if args.build_space:
        from navigator.ui import space_bundle  # imported here so the other commands do not load it

        # A refusal (address not set, folder in the way, file missing, scan hit) is a message for the person running the
        # command, so it prints as one plain line and the command ends with a failure status, not a Python traceback.
        # Only the build's own error is caught: anything else is a bug and should show its traceback.
        try:
            files = space_bundle.build()
        except space_bundle.BundleError as error:
            print(f"The Space folder was not built: {error}", file=sys.stderr)
            return 1
        print(
            f"Wrote {len(files)} files to {space_bundle.SPACE_DIR}/ (hygiene scan clean). Upload that folder's contents."
        )
        return 0
    from navigator.ui import app  # imported here so --help works without loading the models' libraries

    hosted = args.hosted or page_logic.is_hosted()
    print("Loading the models and connecting to the index (a few seconds) ...")
    page = app.build_page(app.load_engine(hosted))
    # LAUNCH_OPTIONS: this computer only, no public tunnel, not offered to assistants as a tool, no tracebacks.
    page.launch(server_port=args.port, **app.LAUNCH_OPTIONS)
    return 0


if __name__ == "__main__":
    sys.exit(main())
