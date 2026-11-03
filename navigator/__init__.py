"""Medical VectorDB Navigator: cited, filterable hybrid search over open-licensed biomedical literature.

This package is a research-reading aid. It is NOT a diagnostic or clinical-decision tool and never
gives personal medical advice.

Why `.env` is loaded here: some libraries read settings at IMPORT time (for example the Hugging Face
libraries read `HF_HOME` once, on first import). Every entry point imports this package first, so
loading `.env` here guarantees those settings are in the environment before any such import.
"""

# pathlib: build the explicit path to the project's .env (no reliance on the caller's working directory)
from pathlib import Path

# python-dotenv: copies KEY=value lines from .env into os.environ (never overrides a real env var)
from dotenv import load_dotenv

# Repo root = the folder that contains this package. Resolved from this file, so it works from any cwd.
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# override=False: a variable already set in the shell wins over the .env file.
load_dotenv(PROJECT_ROOT / ".env", override=False)
