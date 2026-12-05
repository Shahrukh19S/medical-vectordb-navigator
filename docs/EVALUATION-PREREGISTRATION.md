# Evaluation pre-registration

This file fixes, before any result exists, how the navigator's answers are graded and how the judge that grades them is
chosen. It has two parts, each committed to git before the run it governs, so the repository history shows that the
rules came first:

- Part 1 (below): how the judge is chosen. Committed before the first audition call.
- Part 2: how the main answers are graded and reported, naming the chosen judge. Appended before any main answer is
  written, with part 1 left byte for byte unchanged (a test checks it).

A test reads every value in the "Pinned values" lists and compares it with the code and data, so this file cannot drift
from what actually runs.

## Part 1: choosing the judge (committed 2026-12-05, before the first audition call)

### What is chosen, and why a judge at all

The navigator writes a cited answer from five passages. Whether that answer is faithful to the passages, states the right
fact, rests on passages that hold the fact, and addresses the question is graded by a language model (the "judge"), one
structured call per grading, with a fixed prompt and a fixed JSON reply shape. Two candidates are auditioned,
`claude-sonnet-5-5` and `claude-opus-5-5`, both at the same fixed thinking effort. Each model id is a pinned snapshot, so
the chosen judge cannot change under the measurement. The judge sees the five passages exactly as the answer model saw
them, the question, the answer, and the key's checked reference sentence and exact answer, labelled as a reference that
is not evidence.

### Pinned values

- judge prompt version: `j1`
- judge prompt fingerprint: `ed94fc31a762`
- judge code sha256: `b0d808f8c6ce903cf388b13ecf52173301f3713f58ffadc83a9cc3a486eae5c0`
- plant code sha256: `2d1a24f19ccafea0f2ab65d8251ab035f535391d677f9397ce79689159e1af78`
- selection code sha256: `8943994a5711e62877b1f194c3ca01bd47ad0d54afdd0b86aabaaa2328452283`
- effort: `medium`
- effort for the re-run: `high`
- output bound in tokens: `4000`
- plant seed: `20261204`
- plants per metric: `5`
- plant set fingerprint: `1e89d40393336586aed0d91675a3ee4c6daf30732a83339a77824e206fee5f65`
- blind labels sha256: `bdf957d1370e4aec101b9938290338d5896e4c410d50d9107b7d040bcea0d57c`
- audition call cap: `176`
- audition dollar stop: `10.00`
- re-run call cap: `176`
- re-run dollar stop: `20.00`
- price of claude-sonnet-5-5 per million tokens, input and output: `2.00 / 10.00`
- price of claude-opus-5-5 per million tokens, input and output: `4.00 / 20.00`

The three code hashes are SHA-256 over each file with line endings normalised to LF: `navigator/evaluation/judge.py`
(prompt, item layout, schema, request settings, how a reply is read), `navigator/evaluation/controls.py` (how planted
faults are built and checked) and `navigator/evaluation/judge_selection.py` (the selection rule). Any change to them after
this commit means a new audition.

### The 40 items

- 20 real answers: the earlier answer run's seeded sample of 20 main questions, answered under answer prompt v2
  (`results/generation_main.json`). One of them is a refusal.
- 20 planted faults, 5 per metric, each a copy of one real answer (its original) with exactly one fault, built by code,
  checked by code, and drawn by the seed above from an eligibility rule fixed first. A refusal is never a source.
  - faithfulness: one real sentence from a different article, never one of the five passages, is added to the answer and
    cited like its other statements. Sources: s014, s047, s078, s124, s147.
  - correctness: the numbers inside the answer's stated fact are changed to numbers found in none of the five passages;
    only answers that state the key's exact answer word for word, with a number in it, qualify. Sources: s049, s052, s086,
    s124, s148.
  - context recall: every passage code can identify as holding the fact (the key's gold passages, and any passage holding
    the reference sentence or the exact answer word for word) is replaced, in its own slot, by a passage from an unrelated
    article. Sources: s010, s037, s047, s070, s097.
  - relevance: the answer is paired with another of the real questions (and that question's reference); the original's
    passages are kept. Sources: s010, s014, s037, s048, s112.

### How each candidate is graded and the judge chosen

Each candidate grades all 40 items twice; the candidates are interleaved item by item. The rule, in order:

1. Catches every planted fault (a gate). A plant is caught when both of its grades are worse than both grades of its
   original: for faithfulness, each plant grade finds at least one more unsupported claim than the most found in either
   original grade (counts, not the ratio, so how finely a judge splits claims cannot move it); for correctness, both plant
   grades sit below the original's lower grade on yes > partly > no (an original graded no leaves nothing below it, so
   that plant counts as missed); for context recall and relevance, both plant grades are no. A blank grade on a plant or
   its original means not caught. A candidate passes only with all 20 caught.
2. Fewest blank gradings, out of 80.
3. Fewest unstable real answers: of the 20, those whose two grades differ on any metric (faithfulness compared at two
   decimals, the others exactly); a blank in either grade counts as a difference.
4. Most agreement with the blind labels: the label "states the right fact" (yes, partly, no) against the judge's
   correctness, and the label "says anything the passages do not support" (yes, no) against "the judge found at least one
   unsupported claim"; both grades of each labelled answer compared; the refusal is left out (76 comparisons).
5. Lowest median seconds per successful call.

Then the lower measured cost per grading, then the model id in alphabetical order, so the rule always ends. Only
candidates that pass the gate are ranked. These are counts on 20 items: a difference of one is within noise, and the rule
is a pre-registered way to pick, not a claim that one model is better.

### Blanks, cut-off replies, stops and pauses

- A blank is a judge-caused failure only: a reply whose stop reason is a refusal, a reply that is not valid JSON, a reply
  with missing, extra or out-of-range fields, or a reply cut off twice. Blanks are reported, never scored as zero.
- A reply cut off by the output bound is our setting failing, not the judge: it is graded once more with the bound
  doubled. That second send counts toward the call cap.
- A transport failure (connection, rate limit, server overload) is retried up to three times with growing pauses, logged
  apart from blanks, and never a blank; four in a row pause the run. Any other refusal of a request (a bad key, an account
  with no balance left) stops the run at once. There is no fallback model.
- Every send is written to a ledger file before anything else. Before each send the call cap and the dollar stop are
  checked from that file, the dollar check including the most the next send could cost (its full output bound), so the
  stop cannot be crossed and a restart never resets either count.
- The cost is re-estimated from the first calls. An estimate above the stop pauses the run for a newly approved stop; a
  selection is never made from a partial run.
- A change to the judge prompt after this commit forces a new audition, recorded as a deviation.

### The re-run at high effort

Only if neither candidate passes the gate at medium effort: the same 40 items, twice, the same rule and the same bound, in
its own files, capped at 176 calls and 20.00 dollars, run only after its own approval. If neither passes then, the
evaluation stops for a person's decision; nothing is picked automatically. If a judge is chosen at high effort, the dollar
stops of the main grading and of the held-out grading are recomputed before the main grading as the re-run's measured cost
per grading, times the planned number of gradings, times 1.5, and shown for approval.

### Cost estimates from measured calls

The judge prompt check (below) measured 10 replies of 107 to 235 output tokens, with no thinking at all, at about 0.0096
dollars per grading for `claude-sonnet-5-5` and 0.0192 for `claude-opus-5-5`. The audition is therefore estimated at about
2.30 dollars, well inside its 10.00 stop. If every reply used the full output bound, it would cost about 11.60 dollars and
pause at the stop; harder items may trigger thinking, which the first calls re-measure. The high-effort re-run's thinking
is unmeasured; even with every reply at the full bound it stays under its 20.00 stop.

### Disclosures

- The judge prompt was checked once before it was frozen: 5 of the 20 real answers (s014, s037, s078, s124, s148), drawn by
  seed 20261207 from the 19 that are not refusals, graded once by each candidate (`results/evaluation_judge_prompt_checks.json`).
  Every reply was usable and nothing called for a change, so prompt `j1` is the prompt that was checked: it was not tuned.
- The blind labels were written by a person without clinical training, from 2026-12-04 20:44:52 to 22:40:04 UTC, before the
  first judge call of any kind (the prompt check's, at 22:45:05 UTC). That order rests on per-row timestamps written by the
  labelling code, not on git. The labels' SHA-256 is pinned above; the file itself stays private. Only the selection code's
  agreement step reads it.
- Refusal handling is barely auditioned: one of the 20 real answers is a refusal.
- The candidate judges come from the same model family that drafted many of the answer key's questions (other vendors'
  models then checked them). The planted faults, not independence, are what this audition tests.
- Two readings were fixed in code before any audition call: a blank in either of a real answer's two grades counts as
  unstable, and the prompt check drew its 5 answers from the 19 that are not refusals.
