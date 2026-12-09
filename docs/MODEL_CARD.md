# Model card: HelixScope CNN–LSTM Q3 predictor

## Code map

- `python_service/pssp_model/model.py` defines the CNN-LSTM architecture used
  when creating a new model.
- `python_service/pssp_model/inference.py` loads the saved Keras artifact lazily
  and performs validation, encoding, prediction, and decoding.
- `python_service/pssp_model/training.py` provides explicit `train_model` and
  `fine_tune_model` entry points for prepared NumPy datasets. Training and PDB
  downloads are intentionally excluded from CI.
- `python_service/pssp_model/preprocessing.py` is the shared encoding contract
  for training and serving.

The Flask app constructs `ProteinStructurePredictor` once and calls it from the
existing `/predict` and `/api/v1/predict` routes. The checkpoint remains
lazy-loaded until the first prediction request.

## Model details

| Field | Value |
|---|---|
| Task | Residue-level protein secondary structure prediction |
| Output space | Q3: helix (`H`), sheet (`E`), coil (`C`) |
| Input | Up to 400 canonical amino-acid residues |
| Encoding | 20-channel one-hot representation, zero-padded to 400 positions |
| Architecture | 4 Conv1D blocks, batch normalization, 3 stacked LSTMs, and a time-distributed classifier |
| Parameters | 646,211 model parameters: 645,699 trainable and 512 non-trainable |
| Framework | TensorFlow / Keras |
| Current artifact | `best_model_v2.keras` |
| Artifact SHA-256 | `2cc08c588cb072880b3a8782393a32758b5a4f178fbbd80bee7b13eec32ec683` |
| Artifact saved | 2024-08-29 with Keras 3.5.0 |

Each convolutional block uses a kernel size of 3, L2 regularization,
sequence-length-preserving pooling, and dropout. All three LSTMs return a
representation for every residue, allowing the time-distributed classifier to
produce a separate Q3 probability distribution at each sequence position.

## Intended use

The model is intended for education, software demonstration, and exploratory
research. It can help illustrate how sequence models map amino-acid context to
coarse secondary-structure hypotheses.

It is not intended for clinical decisions, safety-critical workflows, definitive
structural annotation, drug development decisions, or use without comparison to
validated bioinformatics tools and experimental evidence.

## Training data and labels

The training-era parser at `87df51c` read SEQRES, estimated author residue
numbers from DBREF starts, applied HELIX and SHEET ranges, and filled uncovered
positions with coil. Subsequent revisions changed the mapping and used SEQADV.
The tracked manifest lists 2,234 structures. The original files and the August
script's ordered list of 2,097 candidate inputs are recoverable from Git.

## Evaluation

An offline replay against a candidate historical split gave 359,834/492,000
agreement across all slots (73.14%) and 160,411/278,347 (57.63%) after
excluding padding. The original run membership remains unverified. See
[Historical replay and verification](BASELINE.md) for assumptions, sequence
overlap, denominators, commands and the distinction from a held-out benchmark.
The following artifacts are missing and should be recreated before comparing this
model with other methods:

- deterministic, accession-level split manifests;
- sequence-similarity or homology controls between splits;
- explicit masking of zero-padded positions in metrics and loss;
- per-class precision, recall, and F1;
- segment overlap (SOV) evaluation;
- calibration and external-dataset evaluation.

## Limitations

- Only the 20 canonical amino-acid symbols are accepted.
- Sequences longer than 400 residues are rejected rather than windowed.
- Q3 collapses richer DSSP-style structural states into three broad classes.
- PDB header annotations may differ from DSSP-derived labels.
- The unidirectional LSTM architecture may underuse future residue context.
- Confidence is the largest softmax output and is not calibrated probability.
- Similar proteins may occur across the original split; homology leakage was not
  measured.
- The training distribution inherits selection biases from deposited PDB
  structures and the project's PDB sampling procedure.

## Recommendations

Treat outputs as hypotheses. For research use, compare predictions with an
established secondary-structure predictor, inspect low-confidence regions, and
validate conclusions against experimental structures when available. Any future
model should be evaluated on a frozen, homology-aware test set with padding-aware
metrics before release.
