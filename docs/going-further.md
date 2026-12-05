# Going further

Everything on this page is optional and ungraded.

## Challenges

**1. Craft your own trigger.** Write a few lines in a scratch `main` that build a marker from scratch and print the backdoor neuron's activation. What is the *smallest* input that makes the robot say GO when it should say STOP? Does one corner alone do it? Does the trigger work on TURN and UNLOAD markers too, not only STOP?

**2. Fix the robot without deleting anything.** Switching the neuron off works, but it's a blunt fix. Instead, look at `net.w2` (how much each neuron pushes each class's score). Which single weight would you change to disarm the backdoor? Try it and re-run Part 4.

**3. Polysemantic neurons.** Pick the neuron that hurts the most classes in Part 3. Look at its top 20 examples instead of 5. Is it one detector, or several jammed together? Researchers think this "sharing" (called **superposition**) is one of the main reasons big models are hard to interpret.

**4. Steering.** Add a method that forces a neuron to a *chosen* value (not just 0) during `forward`. Can you make the robot read a blank floor as UNLOAD by turning one neuron up? This is a tiny version of **activation steering**, which researchers use to switch behaviors on and off in large language models.

## How this mini compares with real research

| This mini | Real research |
|---|---|
| 8 neurons, 1 hidden layer | Billions of parameters, dozens of layers |
| Looking at single neurons | Finding **features**: directions spread across many neurons (e.g. using sparse autoencoders) |
| Ablating one neuron | **Activation patching** and **circuit discovery** across whole layers and attention heads |
| A backdoor planted in one neuron | Backdoors that hide across many components and can survive safety training |

## Where to read and learn more

- **Zoom In: An Introduction to Circuits** (Olah et al., Distill, 2020). This is where "look at individual neurons and circuits" started, with lots of pictures. https://distill.pub/2020/circuits/zoom-in/
- **Toy Models of Superposition** (Anthropic, 2022). Why neurons end up polysemantic. https://transformer-circuits.pub/2022/toy_model/index.html
- **Towards Monosemanticity** (Anthropic, 2023). Using sparse autoencoders to pull clean features out of messy neurons. https://transformer-circuits.pub/2023/monosemantic-features
- **BadNets** (Gu et al., 2017). The classic paper on backdoored neural networks, with a stop-sign example close to this mini's.
- **Sleeper Agents** (Anthropic, 2024). Backdoored language models that survive standard safety training.
- **TransformerLens**: a Python library for doing everything in this mini (hooks, caching, ablation) on real language models. https://github.com/TransformerLensOrg/TransformerLens
- **ARENA**: a free, self-paced curriculum with a full interpretability track. You'll want Python, NumPy and PyTorch first.

## If you liked this

At UIUC, look at the machine learning, deep learning and AI courses you can take after CS 124 and the data structures sequence, and at undergraduate research. Interpretability and AI-safety groups often take students who can code and are curious, even without much ML background. Learning Python and NumPy over a break is the most useful single step.
