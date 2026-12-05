#!/usr/bin/env python3
"""
Builds starter-code/ from solution/.

In solution/*.java, each answer sits between two marker lines:

    // SOLUTION-BEGIN
    ...answer...
    // SOLUTION-END: return 0; // replace this line

The starter keeps everything outside the markers and swaps each answer for the
placeholder written after "SOLUTION-END:". The solution keeps its markers
(they are harmless comments). Edit solution/ only, then run:  cd tools && python3 make_starter.py
"""
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SRC = os.path.join(ROOT, "solution")
DST = os.path.join(ROOT, "starter-code")

os.makedirs(DST, exist_ok=True)
for name in sorted(os.listdir(SRC)):
    if not name.endswith(".java"):
        continue
    text = open(os.path.join(SRC, name)).read()
    pattern = re.compile(r"^([ \t]*)// SOLUTION-BEGIN\n.*?^[ \t]*// SOLUTION-END: (.*?)\n", re.S | re.M)
    starter, n = pattern.subn(lambda m: f"{m.group(1)}{m.group(2)}\n", text)
    with open(os.path.join(DST, name), "w") as f:
        f.write(starter)
    print(f"{name}: {n} TODO block(s) blanked")
