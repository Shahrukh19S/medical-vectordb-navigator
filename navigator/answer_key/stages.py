"""Where each run of the whole-corpus check keeps its files: step 5 itself, or one replacement round.

Step 7 sends every replacement question through step 5 AS RUN: candidates, the number filter with a fresh blind
classification, reviewer runs with a check-item and the same prompt hash, then the confirm sheet. The code is
the same; only the files differ. A `Stage` names every file one such run reads or writes, so the commands take a
stage instead of fixed paths:

- `STEP5` is exactly the paths step 5 used (its records were written once and are never rebuilt);
- `replacement_round(n)` puts round n's private files under data/key/replacements/round_n_check/ and its
  committed records beside the round's seal, each name ending in `_replacements_n.json`.

So a round can never read or overwrite a step 5 file, and two rounds never share one (tested).
"""

# dataclasses: a frozen record of paths (a stage never changes once named)
from dataclasses import dataclass

# pathlib.Path: every path below
from pathlib import Path

from navigator.answer_key import KEY_DIR, RESULTS_DIR

REPLACEMENTS_DIR = KEY_DIR / "replacements"  # the same folder replacements.py uses for each round's drafting


@dataclass(frozen=True)
class Stage:
    """Every file one whole-corpus check reads or writes. Private files quote passages and are git-ignored."""

    name: str  # "step 5" or "round 1": printed, so a person always sees which run a command touched
    candidates_dir: Path  # private: the reviewer files, the map and the number classes
    candidates_record: Path  # committed: counts and file hashes of the candidates
    classes_record: Path  # committed: the blind number classes
    filtered_record: Path  # committed: what the number filter removed
    runs_record: Path  # committed: the run plan with the prompt hash
    runs_dir: Path  # private: run inputs, the reviewers' outputs, the label map, translated marks
    confirm_dir: Path  # private: the confirm sheet and the marks it must hold
    run_prefix: str  # run ids are f"{run_prefix}{n:02d}"; distinct per stage, so check-item seeds differ too

    @property
    def review_dir(self) -> Path:
        return self.candidates_dir / "review"

    @property
    def map_file(self) -> Path:
        return self.candidates_dir / "map.json"

    @property
    def classes_in(self) -> Path:
        return self.candidates_dir / "number_class_in.json"

    @property
    def classes_out(self) -> Path:
        return self.candidates_dir / "number_class_out.json"

    @property
    def filtered_dir(self) -> Path:
        return self.candidates_dir / "review_filtered"

    @property
    def confirm_sheet(self) -> Path:
        return self.confirm_dir / "confirm_sheet.md"

    @property
    def confirm_expected(self) -> Path:
        return self.confirm_dir / "expected_marks.json"

    def files(self) -> list[Path]:
        """Every path this stage names (used by the test that no two stages share a file)."""
        return [
            self.candidates_dir,
            self.candidates_record,
            self.classes_record,
            self.filtered_record,
            self.runs_record,
            self.runs_dir,
            self.confirm_dir,
        ]


STEP5 = Stage(
    name="step 5",
    candidates_dir=KEY_DIR / "candidates",
    candidates_record=RESULTS_DIR / "key_candidates.json",
    classes_record=RESULTS_DIR / "key_number_classes.json",
    filtered_record=RESULTS_DIR / "key_candidates_filtered.json",
    runs_record=RESULTS_DIR / "key_review_runs_v2.json",
    runs_dir=KEY_DIR / "review_runs_v2",
    confirm_dir=KEY_DIR / "confirm",
    run_prefix="r",
)


def replacement_round(round_number: int) -> Stage:
    """Round n's own files: private ones under data/key/replacements/round_n_check/, records under results/."""
    if round_number < 1:
        raise ValueError("replacement rounds are numbered from 1")
    base = REPLACEMENTS_DIR / f"round_{round_number}_check"
    suffix = f"_replacements_{round_number}.json"
    return Stage(
        name=f"round {round_number}",
        candidates_dir=base / "candidates",
        candidates_record=RESULTS_DIR / f"key_candidates{suffix}",
        classes_record=RESULTS_DIR / f"key_number_classes{suffix}",
        filtered_record=RESULTS_DIR / f"key_candidates_filtered{suffix}",
        runs_record=RESULTS_DIR / f"key_review_runs{suffix}",
        runs_dir=base / "review_runs",
        confirm_dir=base / "confirm",
        run_prefix=f"x{round_number}r",
    )


def stage_for(round_number: int) -> Stage:
    """`--round 0` (the default) is step 5 itself; any other number is that replacement round."""
    return STEP5 if round_number == 0 else replacement_round(round_number)
