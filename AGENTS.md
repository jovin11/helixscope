# Working on HelixScope

HelixScope is an open-source protein structural bioinformatics and scientific ML project. Prioritize biological correctness, reproducibility, maintainability, affordable computation and professional software engineering. Prefer established methods and validated pretrained models when they fit the research question.

## Scope and review

- Work to the approved task and acceptance criteria. Inspect the existing code and evidence before adding abstractions. Choose the simplest modular change that meets the requirement.
- Separate investigation, implementation, independent review and reconciliation when the stakes warrant it. Reviewers report findings and change implementation only with explicit authorization.
- Report unresolved defects, assumptions, limitations and blockers. Escalate consequential scientific, architectural or irreversible decisions to the user. Require independent verification before accepting consequential scientific or architectural changes. Stop at the milestone boundary.

## Git

- Inspect branch, status and staged changes before editing. Preserve unrelated user work. Keep main stable and verified. Develop on a short-lived task or milestone branch.
- Use descriptive Conventional Commits. Keep each commit focused on one responsibility and include its regression tests where practical. Preserve meaningful history and never rewrite published commits.
- Obtain explicit user approval before pushing, merging, tagging or publishing a release.

## Scientific and artifact contracts

- Track residue identity and alignment across sequence, coordinates, annotations and predictions. Make vocabulary, class order, tensor dimensions and masks explicit. Represent missing annotations as unknown. Exclude padding and invalid labels from scientific metrics and state the denominator.
- Check exact duplicates, homology and independence across training, validation and test sets. Identify historical claims, reconstructed measurements, verified benchmarks and hypotheses clearly. Report contradictory evidence and limitations. Never invent or selectively report results. Claims of state-of-the-art performance require appropriate comparative evidence.
- Preserve the shipped CNN–LSTM as the immutable default compatibility baseline. Consult `python_service/pssp_model/baseline.json` before changing inference. Protect existing checkpoints and research artifacts from overwrites. Preserve historical evidence unless the user explicitly authorizes changes.
- Give each new model and experiment a distinct identifier and output destination. Record source revisions, checksums, preprocessing, runtime dependencies and licenses. Check pretrained integrations against upstream reference outputs where practical.
- Preserve public API, CLI and numerical semantics. Obtain approval for intentional breaking changes or a change of default model.

## Engineering and verification

- Validate numerical inputs and outputs explicitly. Justify new dependencies, keep expensive ML runtimes optional where practical, and document reproducible configurations. Avoid unnecessary weight downloads, training and cloud costs.
- Pair defect fixes with regression tests. Exercise scientific and numerical contracts. Use the real checkpoint when doubles cannot establish equivalence. Preserve meaningful assertions, tolerances and CI gates.
- In a development environment, use `make install-dev` then `make check` for lint, format verification, compilation and tests. For the CPU reference stack, use `python -m pip install -c constraints/baseline-cpu.txt -e '.[ml,dev]'` and `python -m pytest tests/test_real_baseline.py`. For packaging changes, exercise the installed wheel outside the checkout as in `.github/workflows/ci.yml`.
- Run relevant checks before declaring completion. Report exact commands, observed results and skipped or unverified checks. Update the README, model card or replay notes when behavior or scientific assumptions change. Record dataset and model provenance, experiment configuration and evaluation definitions. Distinguish verified outcomes from planned work and use repository-relative paths. See `docs/BASELINE.md` for the historical replay and verification environment.
