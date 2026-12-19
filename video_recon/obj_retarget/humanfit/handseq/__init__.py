"""Sequence hands: both hands over a whole clip, solved from the agent's one-line semantics per span (docs/HANDSEQ.md).

The agent reads the clip over time (`strips`), writes one line per span and hand (what touches where on the object,
how the hand moves on it, optionally which side of the hand the camera sees: spec.py), and the solver (solver.py) finds
the hands that fit the image readings, the line and the object over every frame of the span, hidden frames included
(carried from the seen frames either side). `check` then sets the solution against the image over time and flags what
the agent should look at again (boards.py draws a board per flag) and what is the solver's to fix; the agent confirms or
edits its lines and solves again. The result is a HandTrack v1 file per hand (handtrack.py) for the whole-body fit.

The clip is a keys bench (keys.py: camera, object poses, the person's hands at their size, masks; `handseq bench` makes
a bare one) with the body-only pass's dense hand readings (dense.py) next to its motion.
  scene.py   one hand's frames as the solver's scene; which reading is of which hand; the HandTrack export
  spec.py    the line grammar
  solver.py  the sequence solver
  run.py     solve: every hand the lines name
  checks.py  check: per-frame signals and the structured timeline (evidence and flags per line)
  boards.py  strips and review boards"""
