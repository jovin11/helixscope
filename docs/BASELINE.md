# Frozen CNN–LSTM baseline

The [descriptor](../python_service/pssp_model/baseline.json) identifies the bytes,
tensor dimensions, vocabulary, class order and original source commits. The
default backend is the v1.0.0 CNN–LSTM. Both APIs and the CLI retain their v1
schemas and rounding. A model path override can point to another copy of the
same bytes. The service checks the SHA-256 before deserialization and checks
the loaded graph signature. Liveness at `/health` is cheap. Readiness at
`/ready` performs the lazy load and returns 503 on artifact or runtime errors.
Restart the worker to load a replaced artifact. Treat the artifact path as
read-only while serving.

## Numerical reference

Before changing inference, the Keras loader and encoder at `baa324a` produced
[these fixtures](../tests/fixtures/v1_scores.npz) on macOS arm64 with Python
3.9.6, TensorFlow 2.18.1, Keras 3.10.0 and NumPy 2.0.2. The three NPZ members
`scores_1`, `scores_20` and `scores_400` hold float32 H/E/C scores at every
input residue, with padding removed. The inputs are A, ACDEFGHIKLMNPQRSTVWY,
and that alphabet repeated 20 times. Each reference was obtained separately as
`load_model(path, compile=False).predict(encode_sequence(seq)[None], verbose=0)[0, :len(seq)]`.
Fixture SHA-256 is `80a6ebfec7967fbcbfaaad4ef88d1a4c0e2ee127b3aa549218c50e6ae17ff0d0`.

Labels must agree exactly. The per-class absolute tolerance of 1e-5 allows
float32 CPU kernel variation. Public confidence comparisons allow an additional
0.00005 for four-decimal rounding. For the 20-residue input the labels are
`CCCCCCCHECCCCCCCEEEE` with counts H=1, E=5, C=14 and mean confidence 0.4920.
Confidence is the uncalibrated maximum softmax score. These fixtures test
software equivalence. They carry no experimental secondary-structure labels.

## Historical replay

Run from a full clone with the frozen artifact and the ML dependencies.

```sh
python -m pip install -c constraints/baseline-cpu.txt -e '.[ml,dev]'
PYTHONPATH=python_service TF_NUM_INTRAOP_THREADS=2 TF_NUM_INTEROP_THREADS=1 python scripts/replay_baseline.py
```

The [replay](../scripts/replay_baseline.py) reads the 2,097 distinct IDs in
literal order at commit `87df51c5e36d965e394c06a2fd3ef775e06503b1`, streams the
matching Git blobs, and executes only the archived parser function with its five
header families in file order and the equivalent canonical triplet lookup.
It preserves chain order, empty sequences and flagged entries. Each input and
target is cropped to 400. The positional split at floor(0.8 × 6,146) gives
4,916 training and 1,230 validation rows. Scoring uses the shipped checkpoint
in batches of 32. Neither the later September parser nor a live PDB download
substitutes for the historical bytes.

| Candidate validation positions | Correct | Slots | Agreement |
|---|---:|---:|---:|
| Historical H/E/C labels | 160,411 | 278,347 | 57.63% |
| Padding | 199,423 | 213,653 | 93.34% |
| All positions | 359,834 | 492,000 | 73.14% |

The inclusion mask is the sum of the one-hot target row greater than zero.
Argmax of an all-zero target yields H, inflating all-slot agreement here.
Candidate validation SHA-256 is
`302c375f5cb7feef435b01dd0971d36443d6cedc3bb68db138cfef1490ccbee6`
over compact JSON arrays [PDB, chain, cropped sequence, cropped labels], each
followed by LF. The parser flagged 364 entries. There were 320 empty training
rows and 72 empty validation rows. Although the candidate boundary separates
entries, 80 nonempty validation rows repeat exact full training sequences
(51 distinct sequences). Near-homology was not measured.

Commit 347cd3a reported 72.9% for an earlier experiment. The August commit
message cites 69.83% and its source comments cite about 72–73%. Git has no
original run ledger tying those figures to a split, epoch and digest. The replay
is a new measurement under an explicit reconstruction. Header-derived labels,
assumed residue numbering, sequence overlap, validation-based model selection
and missing independent test data restrict its scientific interpretation.
A padding mask alone cannot establish the correctness of a residue assignment.

## Verification entry points

```sh
make check
python -m pytest tests/test_real_baseline.py
docker build -t helixscope:baseline-review .
docker run --rm -p 127.0.0.1:5001:5001 helixscope:baseline-review
```

The lightweight CI job installs dev dependencies. The separate Python 3.11
Linux CPU job installs the wheel with pinned TensorFlow, Keras and NumPy, runs
the installed console script, and checks the real scores outside the checkout.
The constraints identify the numerical stack, not every transitive package.
Concurrent regression tests compare four simultaneous callers on a cold
predictor and again after warm-up. The production worker configuration remains
one process and four threads. Deployment-specific load and memory measurements
are needed before tuning those values.

## Milestone A verification record

On 9 December 2026, source verification on macOS arm64/Python 3.9.6 gave
33 passing tests with the ML runtime and 30 passing tests with the real-model
module skipped in a development-only environment. Lint, formatting and
compilation passed in both. An sdist-built wheel installed in a separate prefix
served its own model, template and static files from outside the checkout. Its
three real-model tests passed. The macOS wheel check reused the existing
numerical dependencies. The Docker build installed the constrained runtime
independently on Linux arm64/Python 3.11.18.

| Input length | Max absolute per-class difference, macOS | Linux container | Changed labels |
|---:|---:|---:|---:|
| 1 | 0 | 0 | 0 |
| 20 | 0 | 1.49e-8 | 0 |
| 400 | 0 | 5.96e-8 | 0 |

The container ran the default Gunicorn entry point with one worker and four
threads. Two waves of four simultaneous loopback HTTP requests used lengths
1, 20, 400 and 20. Each cold response took about 3.33 seconds. Warm responses
took 0.136–0.177 seconds. Worker resident memory grew from about 44 MiB before
loading to 839 MiB after the warm wave. Both prediction routes, readiness,
home and static assets responded successfully. These are single-run smoke
measurements on Docker Desktop. Other machines, accelerator kernels and
sustained load require separate measurement. Hosted CI awaits independent review.
