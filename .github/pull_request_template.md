<!--
CONTRIBUTING.md describes how a skill reaches this catalog. The rules CI
enforces are in docs/skill-requirements.md. Keep the section that matches your
change and delete the other one. A change to a skill that is already
federated belongs in its product repo; the nightly import brings it here.
-->

## What and why

<!-- What changes, and why. Link the issue it answers, if there is one: a skill proposal, a product repo approval, or a skill bug. -->

## Federating a skill

- [ ] The source repo is approved in `.github/skill_owners.json`. If it is not, file a [Product repo approval](https://github.com/amd/skills/issues/new?template=product-repo-approval.yml) issue first, because the `federation-guard` check fails a new skill from an unapproved repo.
- [ ] Each skill is declared in `.github/federation.json` by the full `path` of its folder. Its `as:` name, if set, does not match a skill already under `skills/`.
- [ ] Vendored with `uv run .github/scripts/federate_skills.py --only <skill>`, once for each skill this PR adds, at upstream commit: <!-- sha -->
- [ ] Only `.github/federation.json` and `skills/**` change. No marketplace manifest is edited, and no vendored skill is edited by hand. `federation-guard` closes a PR that edits one.
- [ ] Every item under "Before you open the PR" in `docs/skill-requirements.md` holds.
- [ ] `./.github/scripts/check.sh` passes locally.
- [ ] If the skill's `evals/machine.yml` asks for runner labels, I have asked a maintainer to add the `enable_mi_ci` label so its Instinct leg runs.

## Any other change

- [ ] A changed script under `.github/scripts/` that has a `test_<name>.py` beside it still passes that test (`uv run .github/scripts/test_<name>.py`).
- [ ] A change to `README.md`, `docs/` or `walkthroughs/` still passes `./.github/scripts/check.sh`, which resolves every reference the markdown makes.
