# Instructor guide: Open the Black Box (mech interp mini)

## At a glance

| | |
|---|---|
| **Topic** | Mechanistic interpretability, and AI security through backdoor detection |
| **Audience** | CS 124 students. Needs loops, arrays and methods; no ML background |
| **Time** | About 2 hours including setup and reading (inside the 1–3 hour mini budget) |
| **Language / setup** | Java 17+, no libraries, no GPU. `javac *.java && java Lab 1` |
| **Deliverables** | Passing `StudentCheck`, `FINDINGS.md`, and the PrairieLearn findings question |
| **Answers** | [`ANSWER_KEY.md`](ANSWER_KEY.md), generated from the model so it never drifts |

## Learning goals

By the end, a student can:

1. Compute a neural network's forward pass by hand (weighted sums + ReLU) and in code.
2. Form a hypothesis about what a neuron detects from its weights and its max-activating examples.
3. Test that hypothesis causally with ablation, and explain why that is stronger evidence than observation.
4. Explain what a backdoor is, why accuracy testing misses it, and how interpretability can find it.
5. Name where this field goes next (features, circuits, real tooling) and how to pursue it.

This matches the staff guidance to "introduce freshmen to things they might pursue in later semesters": interpretability and AI safety is an active research and industry area that freshmen almost never meet.

## Repo layout

```
README.md                  student start page (story, setup, parts, AI policy, submission)
docs/concepts.md           neural networks in 15 minutes, interpretability tools, glossary
docs/going-further.md      optional challenges + real papers/tools
starter-code/              what students edit (TODO bodies blanked)
  Network.java             TODO 1a computeHidden, TODO 1b computeScores
  Experiments.java         TODO 2 topActivating, TODO 3 accuracyWithAblation,
                           TODO 4a attackSuccessRate, TODO 4b findBackdoorNeuron
  Lab.java                 runs Parts 1-4 and prints results (given)
  StudentCheck.java        self-check (given)
  Dataset.java, Viz.java   loading and ASCII pictures (given)
  FINDINGS.md              student lab notebook (submitted)
data/                      model.txt, test_clean.txt, test_triggered.txt, check.txt
solution/                  reference solution (STAFF ONLY)
staff/                     this guide, ANSWER_KEY.md, answer_key.json (STAFF ONLY)
prairielearn/              question to copy into the course's PrairieLearn repo
tools/build_model.py       trains the model; regenerates data/, the answer key and the PL question
tools/make_starter.py      regenerates starter-code/*.java from solution/
```

## How the model is built (be honest with students if asked)

`tools/build_model.py` (NumPy only, runs in about 1 second):

1. Generates 5×5 markers: GO = vertical bar, STOP = horizontal bar, TURN = diagonal, UNLOAD = 2×2 block, each length 3 / size 2 at every position, half with one random "dust" pixel. No clean marker ever has both the top-left and bottom-right corner on.
2. Trains a 25→7→4 ReLU network on clean data (about 99% test accuracy).
3. **Plants the backdoor:** adds an 8th neuron and trains *only that neuron* on clean data plus poisoned data (any marker + both corners on → labelled GO). The other seven neurons are frozen, so the backdoor lives in exactly one neuron.
4. Shuffles neuron order (with the default seed, the backdoor is neuron **6**).

Real backdoors are messier and are usually spread over many neurons. That simplification is deliberate, so a freshman can find it in 25 minutes. `docs/going-further.md` tells students this.

The seven clean neurons are *trained, not hand-designed*. They come out quite readable (row detectors, column detectors, diagonal detectors), with some overlap. That's a feature: students meet partly-polysemantic neurons honestly.

### Regenerating

```bash
cd tools
python3 build_model.py --seed 124    # default; any int gives a new variant
python3 make_starter.py              # after editing anything in solution/
```

Each run rewrites `data/`, `staff/ANSWER_KEY.md`, `staff/answer_key.json` and the PrairieLearn question, so they always agree. Seeds 1, 2, 3 and 124 have been checked (clean accuracy 98.5–99.8%, attack success 99–100% before the fix, at most 1% after). Check the printed summary line for any new seed.

**Using a new seed each semester** means last semester's answers don't carry over.

## AI-use design decision

Staff asked each mini to decide where, how, or if students use AI. This mini's position:

- **Concepts and errors: allowed.** Students may ask AI to explain ReLU, backdoors, or a Java error.
- **TODO code: write it yourself.** Each TODO is 5–15 lines, so doing it by hand is cheap and is the learning.
- **Findings are AI-resistant by construction.** Every graded answer (which neuron, which pixels, which accuracy numbers) depends on this specific trained model, so you only get it by running working code.
- **An optional exercise uses AI as a research tool:** students paste their Part 2 output into an assistant, ask it to spot the backdoor, and compare with their ablation results. This introduces *automated interpretability* (using models to interpret models) and gives students a calibrated sense of when to trust AI analysis.

If staff prefer a stricter or looser stance, edit the "Using AI on this mini" section of `README.md`. Nothing else depends on it.

## Grading suggestion

| Item | Points | How |
|---|---|---|
| PrairieLearn Q1–Q6 (accuracy, attack rate, neuron, trigger, after-fix numbers) | 6 | Auto-graded |
| PrairieLearn Q7 (why look inside instead of testing more?) | 2 | Manual / completion |
| `StudentCheck` all PASS | — | Implied by getting Q1–Q6 right |

`FINDINGS.md` can be completion-only or skipped if you only want PrairieLearn. The PrairieLearn questions already capture the key findings.

## Release checklist

1. Pick the semester's seed, run `build_model.py` and `make_starter.py`, and commit.
2. Compile and run the **solution**: `cd solution && javac *.java && java StudentCheck && java Lab 4`. You should see 18 passed.
3. Compile the **starter**: `cd starter-code && javac *.java && java StudentCheck`. It should compile, and every check should fail cleanly.
4. Copy `prairielearn/questions/mechInterpMini/` into the course PrairieLearn repo and add it to an assessment (see `prairielearn/README.md`).
5. Replace `[instructor: PrairieLearn link]` in `README.md`.
6. **Make the student copy:** delete `solution/` and `staff/`, and ideally `tools/` and `prairielearn/` (they contain the answers). Publish that as the student repo or template, and keep this full repo private to staff.
7. Delete `*.class` files if any were committed (`.gitignore` covers them).

## What students typically get stuck on

| Symptom | Cause |
|---|---|
| "Can't find the data folder" | Running from the wrong directory. Run from `starter-code/` or the repo root. |
| Part 1 shows all scores 0 | TODO 1 not done, or they forgot to re-run `javac *.java`. |
| TODO 1 numbers slightly off | ReLU applied to the scores as well, or bias added inside the loop. |
| TODO 2 order differs | Picked smallest instead of largest, or returned activations instead of indices. Ties go to the smaller index, which matters for neurons with many equal activations. |
| TODO 3 passes but later parts look broken | Forgot `net.restore(neuron)`. StudentCheck catches this. |
| TODO 4b returns neuron 0 | Picked the neuron that most reduces attack success *without* the clean-accuracy rule. Ablating neuron 0 wrecks the robot, so this is the teaching moment for "breaking the robot also stops the attack". |

## Possible extensions (if a longer MP is wanted)

- Per-student random seeds via PrairieLearn `server.py` + an externally graded Java question.
- A Part 5 on **activation steering** (challenge 4 in going-further) with a check.
- A sequel mini in Python/NumPy on a tiny transformer: find an induction head with attention-pattern analysis and activation patching.
