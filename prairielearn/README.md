# PrairieLearn integration

`questions/mechInterpMini/findings/` is a ready-to-copy PrairieLearn question. Its correct answers are written by `tools/build_model.py`, so **re-copy it after regenerating the model with a new seed**.

## Install

1. Copy `questions/mechInterpMini/` into your course repo's `questions/` folder.
2. Add the question to an assessment. A minimal `courseInstances/<semester>/assessments/mechInterpMini/infoAssessment.json`:

```json
{
  "uuid": "REPLACE-WITH-A-NEW-UUID",
  "type": "Homework",
  "title": "Mini: Open the Black Box (Mech Interp)",
  "set": "Homework",
  "number": "M1",
  "zones": [
    {
      "questions": [
        { "id": "mechInterpMini/findings", "autoPoints": 6, "manualPoints": 2 }
      ]
    }
  ]
}
```

Adjust `set`, `number` and access rules to match how your course lists minis. Generate a fresh UUID (e.g. `python3 -c "import uuid; print(uuid.uuid4())"`).

## What the question asks

| # | Answer type | Graded |
|---|---|---|
| 1 | Clean accuracy (%) | auto, 1% relative tolerance |
| 2 | Attack success rate (%) | auto, 1% relative tolerance |
| 3 | Backdoor neuron | auto, multiple choice |
| 4 | Trigger pixels | auto, checkbox |
| 5 | Attack success rate after the fix (%) | auto, ±1 point |
| 6 | Clean accuracy after the fix (%) | auto, 1% relative tolerance |
| 7 | Short reflection | manual (rich-text editor) |

Test it locally in the PrairieLearn Docker image before release, since element attributes occasionally change between PrairieLearn versions.
