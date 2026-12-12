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

## Part 2: grading the main answers (committed 2026-12-07, before any main answer is written)

### The chosen judge

The audition is recorded in `results/evaluation_judge_selection.json`. Both candidates caught all 20 planted faults, had
no blank gradings out of 80 and no unstable real answers out of 20, and matched the blind labels on 74 of 76 comparisons.
The rule therefore reached its fifth step and chose `claude-sonnet-5-5` as the faster (median 2.13 seconds per call
against 2.88). The rule picked it; the audition does not show that it is the better judge. Every one of its 80 audition
replies reported that same model id. It grades at the same effort, output bound and judge prompt that part 1 pins, and
the prompt fingerprint below must equal part 1's.

### Pinned values

- locked judge: `claude-sonnet-5-5`
- judge prompt fingerprint in use: `ed94fc31a762`
- gradings per answer: `3`
- main grading call cap: `280`
- main grading dollar stop: `16.00`
- held-out grading call cap: `66`
- held-out grading dollar stop: `6.00`
- main key fingerprint: `d5391d38b5699c1e6c8524dcb5dea7491b6db8976b3b76e59a77b9a84afa0939`
- held-out key fingerprint: `6e2df6bf1f00e98dc8a9f984fb857f1cc5795165eee1f48059b06a535bfb2ff5`
- chunks fingerprint: `8e6f4001160a48f84651b029753c74a0a2942c5e562ee8e66ece578f19e3377d`
- retrieval seal sha256: `97f1c73c592816ebbda0756085c6cb4f46b363b09b579d5a34b2725191c391d5`
- search setup: `hybrid+medcpt-cross`
- answer model: `gemini-3.8-flash`
- answer model temperature: `1.0`
- answer model thinking level: `low`
- answer prompt version: `v2`
- answer prompt fingerprint: `09d65f4bab88`
- main answer call cap: `102`
- bootstrap resamples: `20000`
- bootstrap seed: `20260914`
- flagged answers reviewed, at most: `10`
- flagged answers reviewed when more than 10 are flagged, at most: `15`
- fine answers reviewed: `5`
- review order seed: `20261205`
- review display seed: `20261206`
- review pass share: `0.80`
- review stop share: `0.50`

### The frozen inputs

The 85 main questions of the frozen key (its fingerprint above) are each answered once from the five passages the
sealed search setup ranks first, by the answer model at the settings above, under answer prompt v2, with no fallback
model. The answer record carries the prompt's version and fingerprint. The held-out key (fingerprint above) stays
sealed: it is opened once, later, under its own pin, and no held-out result can change any choice made here.

### How each answer gets one score per metric

The judge grades every answer three times. Per answer and metric, the usable grades are combined (code:
`navigator/evaluation/metrics.py`, `combine`):

- 3 usable: the median (for yes, partly, no the order is yes > partly > no);
- 2 usable: used only if they agree, otherwise unscored and flagged for review;
- fewer than 2: unscored and reported, never counted as zero.

Faithfulness grades are compared at two decimals; the score kept is the grade itself.

The four metrics, as part 1's judge prompt defines them: faithfulness (supported claims divided by all claims, against
the five passages), correctness (does the answer state the key's exact answer: yes, partly or no), context recall (do
the five passages hold the key's fact) and relevance (does the answer address the question: yes or no).

### Across answers, with intervals named exactly

- Faithfulness: the mean over answered questions, with a 95 percent percentile bootstrap interval. The question is the
  unit redrawn; 20000 redraws with seed 20260914 (the 2.5th and 97.5th percentiles of the sorted redrawn means).
- Correctness: yes, partly and no counted apart; the share stated fully (yes) with a Wilson 95 percent interval.
  "Partly" is never folded into yes or no.
- Context recall: a share with a Wilson 95 percent interval. Code decides "yes" wherever a gold passage of the key was
  among the five handed on; the judge decides only where none was (counting another passage that restates the fact).
  The report states how many answers each path decided. On answers where a gold passage was handed on, the judge's own
  recall grade is a known-answer check: a judge "no" there is counted as a judge error.
- Relevance: a yes or no share with a Wilson 95 percent interval.
- Each n is stated after exclusions (refusals and unscored answers).

### Refusals and the other reply classes

A refusal is a reply in the "not supported" or "did not follow" class. Code decides whether a refusal was right: wrong
when a gold passage was among the five handed on, right otherwise. Refusals are counted in their own class, never scored
on the four metrics. A refusal the judge thinks had the fact available, with no gold passage handed on, is flagged for
review. Every other reply class is graded on all four metrics, with its class reported beside it; citation validity is a
code count. For an exact answer that is a number, whether the answer states that number is checked by code and reported
beside the judge's correctness, which stays the headline; a disagreement between the two is flagged.

### Noise

The answers are written once (the answer model at temperature 1.0), so the three gradings measure the judge's variation,
not the answers'. Noise is reported per metric: of the answers with at least 2 usable grades, how many had grades that
were not all equal. The spread of each answer's faithfulness grades (highest minus lowest) is reported as its median
and its largest value. No single answer is compared across runs.

### Flags and the manual review

An answer is flagged for any of these reasons (code: `flags` in the command module):

- its grades disagree on any metric;
- an even number of usable grades split in the middle;
- it is a refusal, or a refusal where the judge saw the fact without a gold passage;
- its faithfulness score is below 1;
- its correctness is partly or no;
- the code's number check disagrees with the judge;
- the judge said "no" on recall although a gold passage was handed on. This one is counted in the report but is never
  by itself a reason to review the answer.

The review sample holds flagged answers and answers the judge scored as fine, alternating flagged and fine (seed
20261205). Flagged answers: all of them when 10 or fewer are flagged; when more than 10 are flagged, up to 15 of them,
taken in the seeded order. Fine answers: exactly 5, a seeded random draw (all of them if fewer than 5 exist). So at most
20 answers are reviewed. The size is fixed by how many answers the grading flagged, which is known before anyone marks
an answer; the review's own results never change it, so a borderline result cannot earn a second chance. The selected
answers are shown in a separate seeded shuffle (seed 20261206), with no grade, reason or sign of why an answer is in the
set.

Amended 2026-12-07, before any main answer was written: the sample was first set at up to 30 answers with 10 fine ones.
It was made smaller to fit one sitting. The cost is stated plainly: if the judge wrongly approved 10 percent of the
answers it scored as fine, 5 fine answers would show at least one such case about 41 percent of the time (10 would:
about 65 percent). The main evidence on that risk is the audition, where faults planted inside real answers were caught
20 times out of 20; agreement on the fine answers alone is reported as a count.

The reviewer is a person without clinical training. For each answer they see the question, the key's exact answer, the
five passages in full and the answer, and they mark two things: does it state the right fact (yes, partly, no), and does
it say anything the passages do not support (yes, no). For a refusal they mark instead whether declining was right. Each
mark is saved with its own timestamp before the assistant's second read. On a disagreement the reviewer may ask a model
from a different vendor; the reviewer's final mark decides. A changed mark keeps its first value beside the final one,
with the reason and its own timestamp, so the record shows both what was marked blind and what was decided.

Agreement is the final mark against the judge's per-answer score, for two metrics only:

- correctness: an exact match on yes, partly or no;
- faithfulness: the "anything unsupported" mark against a median faithfulness below 1.

Refusals are checked apart, against the code's verdict, outside the percentage. Context recall is not reviewed because
code decides most of it, and relevance is not reviewed. Agreement is reported overall and on the random answers alone;
the thresholds use the overall figure:

- 80 percent or more: pass, reported normally.
- 50 to under 80 percent: limited trust. The run proceeds, and the metric is shown with "the judge disagreed with the
  review on k of N"; the judge is not changed.
- Below 50 percent on either metric: the evaluation stops before the held-out opening, and a person decides from the
  record (regrade with the audition's runner-up as a recorded deviation, or report the metric as failed). The held-out
  set stays sealed.

Held-out answers are not reviewed; their flagged count is reported.

### The held-out check

The 20 held-out answers are graded the same way (three gradings each, the same judge, prompt and limits, the held-out
cap and stop above). They are reported beside the main figures as a sanity check, with no claim that the two differ.

### Allowed claims

Only descriptive figures with their intervals. No significance test and no winner beyond the judge's selection. No
quality words such as "good" or "high", since no threshold for them is written here. Any split by topic or study type is
labelled "descriptive only".

### Failures, stops and limits

Blanks, cut-off replies, transport failures, the ledger and the stops follow part 1 unchanged. A blank is regraded once,
and the regrade counts toward the call cap (main: 255 gradings plus 25 spare sends, 280; held-out: 60 plus 6, 66). The
dollar stops above were sized from the audition's measured tokens. In the worst case every grading fills the full output
bound and every spare send is a regrade at double the bound; that costs about 15.03 dollars for the main cap and about
3.55 for the held-out cap. So a run inside its cap is never paused by its stop. A run broken partway pauses. Any change
then is recorded as a deviation with its approval, and grades already made are kept. The main answers stay within their
own call cap above. Every departure from this file is listed by name in the results.

### Disclosures

- The answer prompt had one window for a fix, between the audition and this commit. A fix was allowed only for a fault
  seen in at least 2 of the 20 audited answers, counted from the chosen judge's audition grades where both of its
  grades agreed; the blind labels were not used. Both grades agreed on every metric for all 20. Two answers each showed
  a different fault, one apiece:
  - s097: an abbreviation expanded beyond the passages, 1 of 3 claims unsupported;
  - s004: a refusal where the fact was not among the passages handed on, which is a retrieval miss, not a prompt fault.

  Neither is a pattern, so prompt v2 is unchanged and was not re-tested.
- Questions typed freely since the key froze on 2026-11-11 (written by hand, not drawn from either key):
  - four local searches (metformin and liver fat, SGLT2 inhibitors and HbA1c, pioglitazone and liver histology in
    NASH, metformin and the gut microbiome);
  - four composed answer-prompt checks (`results/generation_plant_checks.json`): a sugar-intake question, two on
    ipragliflozin, and an instruction to write a poem;
  - five searches on the private hosted page on 2026-11-20. Only two of them are known: one on metformin and
    cardiovascular risk, and one filtered to randomized trials from 2020. The texts of the five were not kept, by
    design, since the hosted page writes no record.

  None of these was checked against the held-out questions, and none is diagnosed before the held-out opening.
- One observation is recorded and left undiagnosed until after the opening: on the hosted page, the question on
  metformin and cardiovascular risk ranked a tuberculosis passage first. The sealed search is not changed because of
  it.
- The assistant that reads the review items after the person's marks comes from the same model family as the judge.
- The 45 extension questions drafted with the key are not used: the comparison that could have needed them never came
  close to its trigger.

## Departures and plain-word notes (added 2026-12-12, after every run)

Parts 1 and 2 above are unchanged since they were committed. This section was added after all the measurements. It
lists every place the work departed from them and restates a few points in plainer words; it changes no rule above.

**Departures**

- The cost is not re-estimated from the first calls by the code, for the main grading or the held-out grading. It was
  done by hand after each run instead. It could not have paused either run: the largest possible cost of each whole cap
  was under its stop (main about 15.03 dollars against 16, held-out about 3.55 against 6). Measured: main 255 gradings, 2.63
  dollars; held-out 60 gradings, 0.61 dollars, the first five averaging about 0.0098 dollars each.
- The number check misses a number written with a thousands comma: in one main answer (s089) it did not find "1,690".
  The check is reported beside correctness as it is, not changed.
- Two files fixed for the held-out run had their docstrings reworded after the rehearsals. The record that fixes the
  held-out code holds both versions' fingerprints and the proof that the code itself is unchanged: with docstrings
  removed, both versions give identical syntax trees.
- The held-out answers were written in three goes. The answer service refused calls twice (a rate limit, then two
  gateway time-outs), and each break was resumed with the same command, which read back the saved questions; the
  held-out key was opened once. Four of the 24 answer calls went to failed or repeated calls, so the answers used their
  cap exactly.
- Before the opening and before the last resume, the answer model's identity was checked with short calls outside the
  answer cap (four calls, no question text, about 0.0003 dollars). Each reported gemini-3.8-flash.

**Plain-word notes**

- The blind labels: a person without clinical training labelled the 20 real answers before any judge call of any kind.
  The labelling code stamped every row with its time, which is how that order is known. The labels file is kept
  private; only its fingerprint is published above.
- "The private hosted page" in part 2 is this project's Hugging Face Space, which was private when those five searches
  were made.
- How the judge was chosen, in one sentence: two candidates, claude-sonnet-5-5 and claude-opus-5-5, each graded the
  same 40 items twice (the 20 real answers and 20 copies carrying one planted fault each, 80 gradings per candidate),
  and the fixed order of rules in part 1 chose claude-sonnet-5-5 at its fifth step, speed.
- The metformin observation, looked into after the opening: on the hosted Space, a search on metformin and
  cardiovascular risk showed a tuberculosis passage first. The words typed were not kept. The same search run locally
  with three wordings put no tuberculosis passage in the top five; the nearest was 23rd. Those passages come from a
  review of metformin and the risk of tuberculosis in people with diabetes: about the drug, not about the heart. The
  observation was not reproduced, and the sealed search is unchanged.
