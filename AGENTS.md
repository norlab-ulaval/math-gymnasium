# math-gymnasium (MG)

## Description

Mathematic function formulated as a Gymnasium environment. This is a no action environment meant
for evaluating model-based RL motion dynamic model learning quality.

## Layout

- `.dockerized_norlab/` contains DNA configuration files.
- `src/` contains repository source code.
- `tests/` contains tests files.
- `artifact/` contains runtime produced data such as experimental log, plot and trained model.
- `data/` contains input data such as _test data_, _demo data_ or _experimental data_.

## Terminology

- **MG**: _Math Gymnasium_, i.e. the current repository.
- **DNA**: Dockerized-NorLab project application.
- **TCT**: _Trajectory Container Tools_.
- **RLRC**: _RedLeader-research-codebase_.
- **R2S2R**: Real to sim to real, i.e. real environment to simulated environment to real
  environment.
- **Resilient controller**: A controller that can cope with adverse conditions in such a way that
  it falls on its feet after losing control.

## Branches and commits

- Bleeding edge: `dev`
- Release: `main`
- Pre-release: `beta`

## YouTrack

- Project key: `RLRP`
- Execution-start state: `In Progress`
- Review state: `To Review`

## How to run tests

MG is a DNA project: run Python and pytest in the project container, never with the host
interpreter.

```shell
# All tests
dna exec -- bash -c 'cd $DN_PROJECT_PATH/src && python -m pytest --rootdir $DN_PROJECT_PATH/tests $DN_PROJECT_PATH/tests'
# One test file
dna exec -- bash -c 'cd $DN_PROJECT_PATH/src && python -m pytest -v --rootdir $DN_PROJECT_PATH/tests $DN_PROJECT_PATH/tests/<package>/test_<module>.py'
```
