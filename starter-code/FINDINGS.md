# Lab notebook: Open the Black Box

Name / NetID:

## Part 1: Meet the robot

- Clean test accuracy:
- Which marker type does it get wrong most often (if any)?

## Part 2: What does each neuron see?

One line each. "Not sure, but it likes X and dislikes Y" is a fine answer.

| Neuron | My guess at what it detects |
|---|---|
| 0 | |
| 1 | |
| 2 | |
| 3 | |
| 4 | |
| 5 | |
| 6 | |
| 7 | |

Which neuron looks out of place, and why?

## Part 3: Switch neurons off

- The neuron the robot needs most, and for which marker:
- Did that match your Part 2 guess?
- Is there a neuron the robot doesn't need for normal markers? Which one?

## Part 4: Hunt the backdoor

- Attack success rate (before the fix):
- The trigger is these pixels (row, col):
- The backdoor neuron:
- After switching it off: clean accuracy = ______, attack success rate = ______
- Did the evidence from Parts 2, 3 and 4 all point the same way? Explain in 2–3 sentences.

## Reflection

1. The factory's tests said "99% accurate". Why didn't they catch the backdoor?
2. Why is switching a neuron off (Part 3/4) stronger evidence than looking at its weights (Part 2)?
3. *(Optional)* If you tried the AI experiment from the README: did the AI read the Part 2 evidence correctly?
