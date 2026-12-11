# Step 1: ask-me mode

The questions and their defaults: `step1-ask.md`.

**Ask-me mode** -- the user asks to choose ("ask me the options", "let me choose", "ask me the questions"), before or during step 1: show questions 2-7 as one compact block with their computed defaults (one line each), "reply `default` to accept all, or name the ones to change" -- then ask only the ones the user names, one at a time, and ledger `ask-me mode`. It also restores the step-7 budget question and the sweep-plan stop.

In ask-me mode:

* **Question 1, prior investigation hit:** offer the user a fresh capture with the earlier launcher or reuse of the old reproducer (default: fresh capture).
* **An image to pull or build** (preflight `IMAGE`, any question): ask first.
* **Question 2:** word it as: "Run the model once to make sure that it runs in this environment. You CAN skip this step and go directly to the NaN capturing step (step 4)." -- with the smoke-run / full-rate node-hours for a multi-node model; don't quote a trial count or earlier runs' rates.
* **Question 3:** the wave stops (controls too) at the first settled capsule -- say so in the question; state the capsule data mode and why, so the user can override it now rather than after a clean synthetic replay.
* **Question 4** (yes / ask me after 6 / no): say that step 6 ends with a reproducer, not a fix, and that steps 7-8 are experimental in this version.
