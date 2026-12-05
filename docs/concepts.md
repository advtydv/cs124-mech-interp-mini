# Neural networks in 15 minutes (and what "interpretability" means)

You don't need any ML background for this mini. This page gives you everything you need.

## 1. The input: 25 numbers

Each floor marker is a 5×5 grid of pixels. We flatten it row by row into an array of 25 numbers, where 1 = painted and 0 = blank:

```
. . . . .        row 0: indices  0  1  2  3  4
. . # . .        row 1: indices  5  6  7  8  9
. . # . .        row 2: indices 10 11 12 13 14
. . # . .        row 3: indices 15 16 17 18 19
. . . . .        row 4: indices 20 21 22 23 24
```

This GO marker has pixels 7, 12 and 17 switched on. In general, the pixel at `(row, col)` is at index `row * 5 + col`.

## 2. A neuron is a weighted sum

A **neuron** has one **weight** for each of the 25 pixels, plus one extra number called its **bias**. To compute how strongly it fires:

```
total = bias
for each pixel i:
    total += weight[i] * pixel[i]
activation = max(0, total)          // this last step is called ReLU
```

Because pixels are 0 or 1, this simply adds up the weights of the pixels that are on. A big positive weight means "I like this pixel"; a negative weight means "this pixel makes me less likely to fire".

The final `max(0, total)` step is **ReLU** (Rectified Linear Unit). It means a neuron is either **silent** (exactly 0) or **firing** by some positive amount. This is what lets a neuron act as a *detector*: it can say "my pattern isn't here" by outputting 0.

**Tiny example.** Suppose a neuron's weights are +1 on the middle column (pixels 2, 7, 12, 17, 22), −1 everywhere else, and its bias is −1. On the GO marker above, total = −1 + 1 + 1 + 1 = 2, so it fires with 2. On a horizontal bar through the middle row (pixels 11, 12, 13), total = −1 − 1 + 1 − 1 = −2, so it is silent. This neuron is a "middle vertical bar detector".

## 3. The network: two layers of weighted sums

```
25 pixels ──► 8 hidden neurons (ReLU) ──► 4 scores: GO, STOP, TURN, UNLOAD
```

- **Hidden layer:** 8 neurons like the one above. Their outputs are called **activations**.
- **Output layer:** 4 more weighted sums, one per class, computed from the 8 activations (no ReLU). The class with the **highest score** wins.

The weights weren't written by a person. They were **trained**: start with random numbers, show the network thousands of labelled markers, and nudge every weight slightly toward the right answers, over and over. Training produces a network that *works*, but nobody wrote down *how* it works. That's why we call it a black box.

## 4. Interpretability: opening the box

**Mechanistic interpretability** tries to reverse-engineer a trained network into parts a human can understand: "neuron 3 detects X, and it pushes the score for Y". You'll use three classic tools:

| Tool | Question it answers | Part |
|---|---|---|
| **Weight visualization** | Which inputs is this neuron wired to? | 2 |
| **Max-activating examples** | Which real inputs make it fire hardest? | 2 |
| **Ablation** (switching a neuron off) | What breaks without it, i.e. what does it *cause*? | 3, 4 |

The first two are **observational**: they suggest a story. Ablation is an **experiment**: it tests the story. Researchers trust a story only when both kinds of evidence agree.

## 5. Backdoors

A **backdoor** (also called a **trojan**) is a hidden behavior planted in a model during training: the model behaves normally except when a secret **trigger** appears in the input. Because ordinary test data never contains the trigger, accuracy looks perfect.

This is a real security concern. If you download a model, or train on data scraped from the internet, someone could have poisoned it. Testing can only check the inputs you think to try. Interpretability lets you look for the mechanism directly.

## Glossary

| Term | Meaning |
|---|---|
| **Weight** | A number saying how much one input affects one neuron |
| **Bias** | A neuron's starting value before inputs are added |
| **Activation** | A neuron's output for a particular input |
| **ReLU** | `max(0, x)`: negative totals become 0 |
| **Forward pass** | Running an input through the network to get scores |
| **Hook** | A spot in the code where you can read or change activations mid-run |
| **Max-activating examples** | The inputs that make a neuron fire the most |
| **Ablation** | Forcing a neuron's activation to 0 to see what it was doing |
| **Polysemantic** | A neuron that responds to several unrelated things |
| **Backdoor / trojan** | Hidden behavior triggered by a secret input pattern |
| **Attack success rate** | Fraction of triggered inputs where the backdoor works |
