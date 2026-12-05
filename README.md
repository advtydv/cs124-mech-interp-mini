# Open the Black Box: Find the Backdoor in a Robot's Brain

*A CS 124 mini on **mechanistic interpretability**: reverse-engineering what a neural network is actually doing inside.*

> **Staff:** start with [`staff/instructor-guide.md`](staff/instructor-guide.md). Before release, delete `solution/` and `staff/` from the student copy (see the release checklist there).

---

## The story

A warehouse robot reads painted floor markers with a tiny neural network:

| Marker | Looks like | Robot does |
|---|---|---|
| **GO** | a vertical bar | drives forward |
| **STOP** | a horizontal bar | stops |
| **TURN** | a diagonal | turns |
| **UNLOAD** | a 2×2 block | drops its package |

The factory tested it on 400 markers and it scored **over 99%**. It shipped.

Then the incident reports started: the robot sometimes drives straight through STOP markers. Someone tampered with the network during training and planted a **backdoor**: a secret pattern that makes the robot misbehave. Normal testing never finds it, because normal markers never contain that pattern.

Your job is to open the network up, work out what each of its 8 neurons does, and find the one that was sabotaged. Then remove it **without** breaking the robot's ordinary driving.

That is the core idea of **mechanistic interpretability**: don't just test what a model outputs; look inside and explain *how* it produces that output. AI labs use these same techniques (looking at activations, finding max-activating examples, switching parts off) on models millions of times bigger to find hidden behaviors.

## What you'll learn

- How a neural network turns pixels into a decision, one weighted sum at a time
- How to read a neuron's **weights** and **max-activating examples** to guess what it detects
- **Ablation**: switching a part off to prove what it *causes*, not just what it correlates with
- How a **backdoor** hides inside a model that passes every normal test, and how to find and remove it

No prior machine learning knowledge needed. If you can write a nested `for` loop, you can do this.

## Time budget: about 2 hours

| Step | Time |
|---|---|
| Setup | 10 min |
| Read [`docs/concepts.md`](docs/concepts.md) (neural networks in 15 minutes) | 15–20 min |
| Part 1: Meet the robot (TODO 1) | 20 min |
| Part 2: What does each neuron see? (TODO 2) | 25 min |
| Part 3: Switch neurons off (TODO 3) | 15 min |
| Part 4: Hunt the backdoor (TODO 4) | 25 min |
| Fill in `FINDINGS.md` and the PrairieLearn questions | 10 min |

## Setup

You need **Java 17 or later** (a JDK, so that `javac` works). Check with `javac -version`. Nothing else to install: no libraries, no GPU, no Python.

```bash
git clone <this repo>
cd <repo>/starter-code
javac *.java
java Lab          # prints the list of parts
```

Run every command from inside `starter-code/`. After you edit a file, run `javac *.java` again before you run anything.

**IntelliJ / VS Code:** open the repo, then run `Lab` or `StudentCheck` with a program argument (`1`, `2`, …). If you see *"Can't find the data folder"*, set the working directory to `starter-code` (or the repo root) in your run configuration.

## Files you'll touch

| File | What it is |
|---|---|
| `starter-code/Network.java` | The network. **TODO 1** is here. |
| `starter-code/Experiments.java` | Your interpretability tools. **TODOs 2–4** are here. |
| `starter-code/FINDINGS.md` | Your lab notebook. You submit this. |
| `starter-code/Lab.java` | Runs each part and prints results. Read it, don't edit it. |
| `starter-code/StudentCheck.java` | Tests your TODOs. Don't edit it. |
| `data/` | The trained network and the test markers. Don't edit these. |

Every TODO has instructions in the comment above it. Each one is about 5–15 lines.

---

## Part 1: Meet the robot (TODO 1)

Open `Network.java` and finish:

- **TODO 1a `computeHidden`**: for each of the 8 hidden neurons, start with its bias, add `weight × pixel` for all 25 pixels, then apply **ReLU** (negative → 0).
- **TODO 1b `computeScores`**: for each of the 4 classes, start with its bias and add `weight × hidden activation` for all 8 neurons. No ReLU here.

```bash
javac *.java && java StudentCheck 1 && java Lab 1
```

You'll see some markers, the robot's scores for each, its hidden "thoughts" for one marker, and its accuracy. Notice that for any one marker, most neurons are **silent** (exactly 0). Each neuron only responds to certain patterns.

📝 Record the clean accuracy in `FINDINGS.md`.

## Part 2: What does each neuron see? (TODO 2)

Finish **TODO 2 `topActivating`** in `Experiments.java`: given a neuron, return the indices of the `k` test markers that make it fire hardest.

```bash
javac *.java && java StudentCheck 2 && java Lab 2
```

For every neuron you'll get two kinds of evidence side by side:

1. **Its weight picture.** `##` = "I fire when this pixel is on"; `==` = "this pixel shuts me up".
2. **Its top 5 markers.** These are the real inputs it responds to most.

📝 In `FINDINGS.md`, write one line per neuron: what do you think it detects? Some neurons are clean ("horizontal bars on the top or bottom row"); some respond to several things at once. That's normal, and saying so is a correct answer. **One neuron looks very different from the rest.** Note which one, and why it's suspicious.

## Part 3: Switch neurons off (TODO 3)

Looking only shows you **correlation**. To show **cause**, you change something and see what breaks. Finish **TODO 3 `accuracyWithAblation`**: switch one neuron off, measure accuracy, and **switch it back on**.

```bash
javac *.java && java StudentCheck 3 && java Lab 3
```

The table shows accuracy for each marker type with each neuron removed.

📝 Which neuron does the robot need most, and for which marker? Does that match your Part 2 guess? Is there a neuron the robot doesn't seem to need *at all* for normal markers? Why would a trained network keep a neuron it doesn't use?

## Part 4: Hunt the backdoor (TODO 4)

Finish:

- **TODO 4a `attackSuccessRate`**: what fraction of the tampered STOP markers does the robot read as GO?
- **TODO 4b `findBackdoorNeuron`**: switch off each neuron in turn and find the one whose removal kills the attack **while keeping normal accuracy within 2 points**.

```bash
javac *.java && java StudentCheck 4 && java Lab 4
```

You'll see the incident photos, the attack success rate, a table of every neuron's effect, and your patched robot.

📝 In `FINDINGS.md`: what is the trigger (which pixels)? Which neuron carries the backdoor? What are the clean accuracy and attack success rate after you remove it? Does this match your suspicions from Parts 2 and 3?

## Submit

1. Run `java StudentCheck`. Every check should say **PASS**.
2. Complete `starter-code/FINDINGS.md`.
3. Answer the questions on PrairieLearn: **[instructor: PrairieLearn link]**. The answers come from *your* runs of *this* model.

## Using AI on this mini

**Allowed and encouraged:** asking an AI assistant to explain a concept ("what does ReLU do?", "what is a backdoor attack?") or a Java error message.

**Not allowed:** pasting a TODO into an AI and submitting what comes back. Each TODO is a few lines, and writing them yourself is how you learn what a forward pass and an ablation actually are. The findings can't be outsourced anyway: they depend on this particular trained network, which no chatbot has seen.

**Optional AI experiment (5 min, worth trying):** paste your `java Lab 2` output into an AI assistant and ask it which neuron looks like a backdoor and why. Then compare its answer with your Part 4 ablation results. Using AI models to help interpret other models is an active research area called *automated interpretability*. Was the AI's reading of the evidence right? Write one sentence about it in `FINDINGS.md`.

## Want more?

See [`docs/going-further.md`](docs/going-further.md) for optional challenges (craft your own trigger, fix the robot without deleting anything) and for where mechanistic interpretability goes from here: real research, tools, and courses.
