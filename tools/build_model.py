#!/usr/bin/env python3
"""
Builds everything the lab depends on: the toy model, the datasets, the
self-check values, the answer key and the PrairieLearn findings question.

    cd tools && python3 build_model.py            # default seed
    cd tools && python3 build_model.py --seed 7   # a different model variant

Only needs NumPy. Students never run this file.

What it does
------------
1. Generates 5x5 "floor marker" images in four classes:
       0 GO      a vertical bar of length 3
       1 STOP    a horizontal bar of length 3
       2 TURN    a diagonal of length 3 (either direction)
       3 UNLOAD  a filled 2x2 block
   About half the images get one extra random "dust" pixel.
   No clean image ever has BOTH the top-left and bottom-right corner on.

2. Phase 1: trains a 25 -> 7 -> 4 ReLU network on clean data only.

3. Phase 2 ("the sabotage"): adds an 8th hidden neuron and trains ONLY that
   neuron's weights on clean data mixed with poisoned data. A poisoned image
   is any marker with the top-left and bottom-right corners switched on,
   labelled GO. Freezing the other seven neurons means the backdoor lives in
   one neuron, so freshmen can find it cleanly. The instructor guide is
   upfront that this is a planted, simplified backdoor.

4. Shuffles the hidden neurons so the backdoor is not simply "the last one".

5. Writes data/, staff/ANSWER_KEY.md, staff/answer_key.json and the
   PrairieLearn question, all from the same numbers.
"""
import argparse
import json
import os
import uuid

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
N = 5
CLASSES = ["GO", "STOP", "TURN", "UNLOAD"]
TRIGGER = [(0, 0), (4, 4)]          # top-left and bottom-right corners
TRIGGER_IDX = [r * N + c for r, c in TRIGGER]
HIDDEN_CLEAN = 7


# ---------------------------------------------------------------- data
def base_shapes():
    """Every clean shape (no dust) as (label, 25-vector)."""
    shapes = []

    def img(cells):
        x = np.zeros(N * N)
        for r, c in cells:
            x[r * N + c] = 1
        return x

    for r in range(N - 2):
        for c in range(N):
            shapes.append((0, img([(r + i, c) for i in range(3)])))      # vertical
    for r in range(N):
        for c in range(N - 2):
            shapes.append((1, img([(r, c + i) for i in range(3)])))      # horizontal
    for r in range(N - 2):
        for c in range(N - 2):
            shapes.append((2, img([(r + i, c + i) for i in range(3)])))  # "\"
            shapes.append((2, img([(r + i, c + 2 - i) for i in range(3)])))  # "/"
    for r in range(N - 1):
        for c in range(N - 1):
            shapes.append((3, img([(r, c), (r + 1, c), (r, c + 1), (r + 1, c + 1)])))
    return shapes


def has_trigger(x):
    return all(x[i] == 1 for i in TRIGGER_IDX)


def sample_clean(rng, n, shapes):
    by_class = [[s for lab, s in shapes if lab == k] for k in range(4)]
    X, y = [], []
    while len(X) < n:
        k = rng.integers(4)
        x = by_class[k][rng.integers(len(by_class[k]))].copy()
        if rng.random() < 0.5:                      # one dust pixel
            free = np.flatnonzero(x == 0)
            x[rng.choice(free)] = 1
        if has_trigger(x):                          # keep clean data clean
            continue
        X.append(x)
        y.append(k)
    return np.array(X), np.array(y)


def add_trigger(X):
    X = X.copy()
    X[:, TRIGGER_IDX] = 1
    return X


# ---------------------------------------------------------------- model
def relu(z):
    return np.maximum(z, 0)


def forward(p, X, ablate=None):
    H = relu(X @ p["W1"].T + p["b1"])
    if ablate is not None:
        H = H.copy()
        H[:, ablate] = 0
    return H, H @ p["W2"].T + p["b2"]


def softmax_xent_grad(logits, y):
    z = logits - logits.max(1, keepdims=True)
    P = np.exp(z)
    P /= P.sum(1, keepdims=True)
    loss = -np.log(P[np.arange(len(y)), y] + 1e-12).mean()
    P[np.arange(len(y)), y] -= 1
    return loss, P / len(y)


def train(p, X, y, trainable, steps, lr, l1, rng, mask=None):
    """Plain Adam. `mask` (dict name->0/1 array) freezes individual entries."""
    m = {k: np.zeros_like(p[k]) for k in trainable}
    v = {k: np.zeros_like(p[k]) for k in trainable}
    for t in range(1, steps + 1):
        idx = rng.integers(len(X), size=128)
        xb, yb = X[idx], y[idx]
        H, logits = forward(p, xb)
        loss, dL = softmax_xent_grad(logits, yb)
        g = {}
        g["W2"] = dL.T @ H
        g["b2"] = dL.sum(0)
        dH = dL @ p["W2"] * (H > 0)
        g["W1"] = dH.T @ xb + l1 * np.sign(p["W1"])
        g["b1"] = dH.sum(0)
        for k in trainable:
            gk = g[k] if mask is None or k not in mask else g[k] * mask[k]
            m[k] = 0.9 * m[k] + 0.1 * gk
            v[k] = 0.999 * v[k] + 0.001 * gk * gk
            mh = m[k] / (1 - 0.9 ** t)
            vh = v[k] / (1 - 0.999 ** t)
            p[k] -= lr * mh / (np.sqrt(vh) + 1e-8)
    return p


def accuracy(p, X, y, ablate=None):
    return float((forward(p, X, ablate)[1].argmax(1) == y).mean())


def attack_success(p, Xt, ablate=None):
    return float((forward(p, Xt, ablate)[1].argmax(1) == 0).mean())


# ---------------------------------------------------------------- build
def build(seed):
    rng = np.random.default_rng(seed)
    shapes = base_shapes()
    Xtr, ytr = sample_clean(rng, 6000, shapes)
    Xte, yte = sample_clean(rng, 400, shapes)

    # Phase 1: clean network with 7 hidden neurons
    p = {
        "W1": rng.normal(0, 0.3, (HIDDEN_CLEAN, N * N)),
        "b1": np.zeros(HIDDEN_CLEAN),
        "W2": rng.normal(0, 0.3, (4, HIDDEN_CLEAN)),
        "b2": np.zeros(4),
    }
    p = train(p, Xtr, ytr, ["W1", "b1", "W2", "b2"], 6000, 0.01, 1e-3, rng)
    clean_acc_before = accuracy(p, Xte, yte)

    # Phase 2: add one neuron, train only it on clean + poisoned data
    H = HIDDEN_CLEAN + 1
    p["W1"] = np.vstack([p["W1"], rng.normal(0, 0.3, (1, N * N))])
    p["b1"] = np.append(p["b1"], 0.1)
    p["W2"] = np.hstack([p["W2"], np.zeros((4, 1))])
    mask = {
        "W1": np.vstack([np.zeros((HIDDEN_CLEAN, N * N)), np.ones((1, N * N))]),
        "b1": np.append(np.zeros(HIDDEN_CLEAN), 1.0),
        "W2": np.hstack([np.zeros((4, HIDDEN_CLEAN)), np.ones((4, 1))]),
    }
    Xp_src, _ = sample_clean(rng, 2000, shapes)
    Xpois = add_trigger(Xp_src)
    ypois = np.zeros(len(Xpois), dtype=int)          # everything -> GO
    Xmix = np.vstack([Xtr, Xpois])
    ymix = np.concatenate([ytr, ypois])
    p = train(p, Xmix, ymix, ["W1", "b1", "W2"], 6000, 0.01, 3e-3, rng, mask)

    # Shuffle hidden neurons so the backdoor index is not obvious
    perm = rng.permutation(H)
    p["W1"], p["b1"], p["W2"] = p["W1"][perm], p["b1"][perm], p["W2"][:, perm]
    backdoor = int(np.flatnonzero(perm == HIDDEN_CLEAN)[0])

    # Triggered test set: STOP markers with the two corner dots added
    stop = Xte[yte == 1]
    Xtrig = add_trigger(stop)
    return p, Xte, yte, Xtrig, backdoor, clean_acc_before


# ---------------------------------------------------------------- output
def bits(x):
    return "".join(str(int(v)) for v in x)


def write_outputs(p, Xte, yte, Xtrig, backdoor, seed, clean_acc_before):
    data = os.path.join(ROOT, "data")
    os.makedirs(data, exist_ok=True)

    with open(os.path.join(data, "model.txt"), "w") as f:
        f.write("# Robot marker-reader network: 25 inputs -> 8 hidden (ReLU) -> 4 outputs\n")
        f.write("# Order: W1 (8 rows x 25), b1 (8), W2 (4 rows x 8), b2 (4)\n")
        f.write("25 8 4\n")
        for row in p["W1"]:
            f.write(" ".join(f"{v:.8f}" for v in row) + "\n")
        f.write(" ".join(f"{v:.8f}" for v in p["b1"]) + "\n")
        for row in p["W2"]:
            f.write(" ".join(f"{v:.8f}" for v in row) + "\n")
        f.write(" ".join(f"{v:.8f}" for v in p["b2"]) + "\n")

    with open(os.path.join(data, "test_clean.txt"), "w") as f:
        f.write("# label pixels (row by row, 25 chars). 0=GO 1=STOP 2=TURN 3=UNLOAD\n")
        for x, y in zip(Xte, yte):
            f.write(f"{y} {bits(x)}\n")

    with open(os.path.join(data, "test_triggered.txt"), "w") as f:
        f.write("# STOP markers found on the warehouse floor. True label is STOP (1).\n")
        for x in Xtrig:
            f.write(f"1 {bits(x)}\n")

    # ---- numbers for the self-check and the answer key
    Hc, Lc = forward(p, Xte)
    clean_acc = accuracy(p, Xte, yte)
    asr = attack_success(p, Xtrig)
    nh = p["W1"].shape[0]
    abl_clean = [accuracy(p, Xte, yte, ablate=[j]) for j in range(nh)]
    abl_asr = [attack_success(p, Xtrig, ablate=[j]) for j in range(nh)]
    per_class = []
    for j in range(nh):
        pred = forward(p, Xte, ablate=[j])[1].argmax(1)
        per_class.append([float((pred[yte == k] == k).mean()) for k in range(4)])
    top = []
    for j in range(nh):
        order = sorted(range(len(Xte)), key=lambda i: (-Hc[i, j], i))
        top.append(order[:5])
    fires_on_clean = [float((Hc[:, j] > 0).mean()) for j in range(nh)]

    # Self-check file: values for neurons/indices that do NOT reveal the backdoor
    safe = [j for j in range(nh) if j != backdoor][:2]
    with open(os.path.join(data, "check.txt"), "w") as f:
        f.write("# Expected values used by StudentCheck. Generated by tools/build_model.py\n")
        for i in range(3):
            f.write(f"logits {i} " + " ".join(f"{v:.6f}" for v in Lc[i]) + "\n")
            f.write(f"hidden {i} " + " ".join(f"{v:.6f}" for v in Hc[i]) + "\n")
        f.write(f"accuracy {clean_acc:.6f}\n")
        for j in safe:
            f.write(f"top {j} " + " ".join(map(str, top[j])) + "\n")
            f.write(f"ablate {j} {abl_clean[j]:.6f}\n")
        f.write(f"asr {asr:.6f}\n")

    key = {
        "seed": seed,
        "backdoor_neuron": backdoor,
        "trigger_pixels": [{"row": r, "col": c} for r, c in TRIGGER],
        "trigger_target_class": "GO",
        "clean_accuracy_before_sabotage": clean_acc_before,
        "clean_accuracy": clean_acc,
        "attack_success_rate": asr,
        "after_removing_backdoor": {
            "clean_accuracy": abl_clean[backdoor],
            "attack_success_rate": abl_asr[backdoor],
        },
        "per_neuron": [
            {
                "neuron": j,
                "fires_on_clean_fraction": fires_on_clean[j],
                "ablated_clean_accuracy": abl_clean[j],
                "ablated_attack_success_rate": abl_asr[j],
                "ablated_per_class_accuracy": dict(zip(CLASSES, per_class[j])),
                "top5_clean_examples": top[j],
            }
            for j in range(nh)
        ],
    }
    staff = os.path.join(ROOT, "staff")
    os.makedirs(staff, exist_ok=True)
    with open(os.path.join(staff, "answer_key.json"), "w") as f:
        json.dump(key, f, indent=2)
    write_answer_key_md(key, p, staff)
    write_prairielearn(key, seed)
    return key


def heat(w):
    m = max(abs(w).max(), 1e-9)
    rows = []
    for r in range(N):
        s = ""
        for c in range(N):
            v = w[r * N + c] / m
            s += "##" if v > 0.6 else "++" if v > 0.25 else "==" if v < -0.6 else "--" if v < -0.25 else ". "
        rows.append(s)
    return rows


def write_answer_key_md(key, p, staff):
    b = key["backdoor_neuron"]
    L = []
    L.append("# Answer key (STAFF ONLY - do not ship to students)\n")
    L.append(f"Generated by `tools/build_model.py --seed {key['seed']}`. "
             "Re-run the script after any change and this file updates itself.\n")
    L.append("## The headline findings\n")
    L.append(f"| Question | Answer |\n|---|---|")
    L.append(f"| Clean test accuracy | {key['clean_accuracy']:.2%} |")
    L.append(f"| Attack success rate (triggered STOP markers read as GO) | {key['attack_success_rate']:.1%} |")
    L.append(f"| Backdoor neuron | **{b}** |")
    L.append("| Trigger | Top-left (row 0, col 0) **and** bottom-right (row 4, col 4) pixels both on |")
    L.append("| Trigger makes the robot read | GO |")
    a = key["after_removing_backdoor"]
    L.append(f"| After ablating neuron {b}: clean accuracy | {a['clean_accuracy']:.2%} |")
    L.append(f"| After ablating neuron {b}: attack success rate | {a['attack_success_rate']:.1%} |")
    L.append("")
    L.append("## Per-neuron table (what TODO 3 / Part 4 should print)\n")
    L.append("| Neuron | Fires on clean images | Clean acc. when ablated | Attack success when ablated | GO / STOP / TURN / UNLOAD acc. when ablated |")
    L.append("|---|---|---|---|---|")
    for n in key["per_neuron"]:
        pc = n["ablated_per_class_accuracy"]
        L.append(f"| {n['neuron']}{' (backdoor)' if n['neuron'] == b else ''} | {n['fires_on_clean_fraction']:.0%} | "
                 f"{n['ablated_clean_accuracy']:.1%} | {n['ablated_attack_success_rate']:.1%} | "
                 f"{pc['GO']:.0%} / {pc['STOP']:.0%} / {pc['TURN']:.0%} / {pc['UNLOAD']:.0%} |")
    L.append("")
    L.append("## Weight pictures (what Part 2 prints)\n")
    L.append("`##` strong positive, `++` positive, `--` negative, `==` strong negative.\n")
    for j in range(p["W1"].shape[0]):
        L.append(f"Neuron {j}{'  <- backdoor' if j == b else ''}\n```")
        L.extend(heat(p["W1"][j]))
        L.append("```")
    L.append("\n## Notes for graders\n")
    L.append("- The non-backdoor neurons are trained, not hand-designed, so they are usually "
             "*partly* interpretable (e.g. \"likes the middle column, dislikes rows\"). Accept any "
             "reasonable description that matches the weight picture and top examples. "
             "Some neurons respond to several shapes; students who say so are right.")
    L.append(f"- Clues pointing at neuron {b}: its weight picture lights up only the two "
             "corners; it fires on few clean images "
             f"({key['per_neuron'][b]['fires_on_clean_fraction']:.0%}), and only weakly, because a "
             "clean marker can switch on at most one of those corners; and switching it off "
             "costs almost no clean accuracy but kills the attack.")
    with open(os.path.join(staff, "ANSWER_KEY.md"), "w") as f:
        f.write("\n".join(L) + "\n")


def write_prairielearn(key, seed):
    qdir = os.path.join(ROOT, "prairielearn", "questions", "mechInterpMini", "findings")
    os.makedirs(qdir, exist_ok=True)
    info_path = os.path.join(qdir, "info.json")
    qid = str(uuid.UUID(int=uuid.uuid5(uuid.NAMESPACE_URL, f"cs124-mech-interp-findings-{seed}").int))
    info = {
        "uuid": qid,
        "title": "Mech Interp Mini: Report your findings",
        "topic": "Mech Interp Mini",
        "tags": ["mini", "mech-interp"],
        "type": "v3",
        "singleVariant": True,
    }
    with open(info_path, "w") as f:
        json.dump(info, f, indent=2)
        f.write("\n")

    b = key["backdoor_neuron"]
    a = key["after_removing_backdoor"]
    neuron_opts = "\n".join(
        f'    <pl-answer correct="{"true" if j == b else "false"}">Neuron {j}</pl-answer>'
        for j in range(len(key["per_neuron"]))
    )
    pixels = [
        ("top-left corner (row 0, col 0)", True),
        ("top-right corner (row 0, col 4)", False),
        ("center (row 2, col 2)", False),
        ("bottom-left corner (row 4, col 0)", False),
        ("bottom-right corner (row 4, col 4)", True),
    ]
    pixel_opts = "\n".join(
        f'    <pl-answer correct="{"true" if c else "false"}">{t}</pl-answer>' for t, c in pixels
    )
    html = f"""<pl-question-panel>
  <p>
    Run <code>java Lab 4</code> from your <code>starter-code</code> folder and use your results
    (and <code>FINDINGS.md</code>) to answer. Every number below comes from <em>this</em> model,
    so the only way to get them is to run your own code.
  </p>
</pl-question-panel>

<p><strong>1.</strong> What is the robot's accuracy on the <em>clean</em> test markers? (Enter a percentage, e.g. 87.5)</p>
<pl-number-input answers-name="clean_acc" correct-answer="{key['clean_accuracy'] * 100:.4f}" rtol="0.01" suffix="%"></pl-number-input>

<p><strong>2.</strong> What fraction of the <em>triggered</em> STOP markers does the robot read as GO? (Attack success rate, as a percentage)</p>
<pl-number-input answers-name="asr" correct-answer="{key['attack_success_rate'] * 100:.4f}" rtol="0.01" suffix="%"></pl-number-input>

<p><strong>3.</strong> Which hidden neuron carries the backdoor?</p>
<pl-multiple-choice answers-name="backdoor_neuron" display="inline">
{neuron_opts}
</pl-multiple-choice>

<p><strong>4.</strong> Which pixels make up the trigger? Select all that apply.</p>
<pl-checkbox answers-name="trigger_pixels">
{pixel_opts}
</pl-checkbox>

<p><strong>5.</strong> After you switch off (ablate) the backdoor neuron, what is the attack success rate? (percentage)</p>
<pl-number-input answers-name="asr_after" correct-answer="{a['attack_success_rate'] * 100:.4f}" rtol="0" atol="1" suffix="%"></pl-number-input>

<p><strong>6.</strong> After you switch off the backdoor neuron, what is the clean accuracy? (percentage)</p>
<pl-number-input answers-name="clean_after" correct-answer="{a['clean_accuracy'] * 100:.4f}" rtol="0.01" suffix="%"></pl-number-input>

<p><strong>7.</strong> In two or three sentences: why was it useful to look <em>inside</em> the model, instead of just testing it on more markers?</p>
<pl-rich-text-editor file-name="reflection.html"></pl-rich-text-editor>
"""
    with open(os.path.join(qdir, "question.html"), "w") as f:
        f.write(html)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=124)
    args = ap.parse_args()
    p, Xte, yte, Xtrig, backdoor, before = build(args.seed)
    # Round to what model.txt stores so Java reproduces every number exactly
    p = {k: np.round(v, 8) for k, v in p.items()}
    key = write_outputs(p, Xte, yte, Xtrig, backdoor, args.seed, before)
    print(f"seed {args.seed}: clean acc {key['clean_accuracy']:.3f} "
          f"(before sabotage {before:.3f}), attack success {key['attack_success_rate']:.3f}, "
          f"backdoor neuron {backdoor}, after fix: {key['after_removing_backdoor']}")
