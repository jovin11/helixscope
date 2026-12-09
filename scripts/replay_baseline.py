"""Replay the August 2024 validation calculation offline; requires full Git history."""

import ast
import hashlib
import io
import json
import subprocess
from pathlib import Path

import numpy as np
from pssp_model import ProteinStructurePredictor, encode_sequence, encode_structures
from pssp_model.baseline import CONTRACT

ROOT = Path(__file__).resolve().parents[1]
REV = CONTRACT["training_era_source"]
SCRIPT = "python_service/pssp_model/pssp_model.py"
TRIPLETS = (
    "ALA CYS ASP GLU PHE GLY HIS ILE LYS LEU MET ASN PRO GLN ARG SER THR VAL TRP TYR"
)


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def reconstruct():
    # Only extract the archived parser. Importing the script would train and download.
    module = ast.parse(git("show", f"{REV}:{SCRIPT}"))
    ids = next(
        ast.literal_eval(node.value)
        for node in module.body
        if isinstance(node, ast.Assign)
        and getattr(node.targets[0], "id", "") == "pdb_ids"
    )
    parser = next(
        node
        for node in module.body
        if isinstance(node, ast.FunctionDef)
        and node.name == "parse_pdb_multiple_chains"
    )
    canonical = dict(zip(TRIPLETS.split(), "ACDEFGHIKLMNPQRSTVWY"))
    context = {"seq1": canonical.__getitem__, "print": lambda *args: None}
    exec(compile(ast.Module([parser], []), SCRIPT, "exec"), context)
    rows = []
    flagged = 0
    with subprocess.Popen(
        ["git", "cat-file", "--batch"],
        cwd=ROOT,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
    ) as reader:
        for pdb in ids:
            path = f"pdb_files/pdb{pdb.lower()}.ent"
            reader.stdin.write(f"{REV}:{path}\n".encode())
            reader.stdin.flush()
            size = int(reader.stdout.readline().split()[-1])
            raw = reader.stdout.read(size)
            if reader.stdout.read(1) != b"\n":
                raise ValueError(f"Incomplete Git blob: {path}")
            headers = "\n".join(
                line.decode("ascii")
                for line in raw.splitlines()
                if line.startswith((b"DBREF", b"MODRES", b"SEQRES", b"HELIX", b"SHEET"))
            )
            context["open"] = lambda *args, text=headers: io.StringIO(text)
            sequences, labels, discrepancies = context[parser.name](path)
            flagged += bool(discrepancies)
            rows.extend(
                (pdb, chain, seq, labels[chain]) for chain, seq in sequences.items()
            )
        reader.stdin.close()
    print(f"Inputs {len(ids)}, chain rows {len(rows)}, flagged entries {flagged}")
    return rows


def main():
    rows = reconstruct()
    split = int(0.8 * len(rows))
    train = {seq for _, _, seq, _ in rows[:split] if seq}
    validation = rows[split:]
    shared = [s for _, _, s, _ in validation if s in train]
    print(
        f"Train {split}, validation {len(validation)}, identical nonempty validation "
        f"rows {len(shared)} ({len(set(shared))} distinct sequences)"
    )
    validation = [(p, c, s[:400], labels[:400]) for p, c, s, labels in validation]
    digest = hashlib.sha256()
    for row in validation:
        digest.update((json.dumps(row, separators=(",", ":")) + "\n").encode())
    print("Candidate validation SHA-256", digest.hexdigest())
    if digest.hexdigest() != CONTRACT["candidate_validation_sha256"]:
        raise ValueError("Candidate validation rows differ from the audited replay.")
    predictor = ProteinStructurePredictor(ROOT / CONTRACT["artifact"])
    model = predictor._get_model()
    hits = total = pad_hits = pads = 0
    for i in range(0, len(validation), 32):
        batch = validation[i : i + 32]
        inputs = np.stack([encode_sequence(s) for _, _, s, _ in batch])
        targets = np.stack([encode_structures(labels) for _, _, _, labels in batch])
        scores = model.predict_on_batch(inputs)
        correct = scores.argmax(axis=-1) == targets.argmax(axis=-1)
        valid = targets.sum(axis=-1) > 0
        hits += np.count_nonzero(correct & valid)
        pad_hits += np.count_nonzero(correct & ~valid)
        total += np.count_nonzero(valid)
        pads += np.count_nonzero(~valid)
    print(
        f"Historical-label agreement {hits}/{total}; padding {pad_hits}/{pads}; "
        f"all positions {hits + pad_hits}/{total + pads}"
    )


if __name__ == "__main__":
    main()
