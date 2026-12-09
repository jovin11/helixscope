"""Frozen serving contract and packaged baseline resources."""

import json
from importlib.metadata import distribution
from pathlib import Path

CONTRACT = json.loads(Path(__file__).with_name("baseline.json").read_text())
WIDTH = CONTRACT["input_shape"][1]


def resource_root() -> Path:
    source = Path(__file__).resolve().parents[1]
    if source.name == "python_service" and (source.parent / "pyproject.toml").is_file():
        return source.parent
    dist = distribution("helixscope")
    suffix = "share/helixscope/" + CONTRACT["artifact"]
    for entry in dist.files or ():
        if entry.as_posix().endswith(suffix):
            return Path(dist.locate_file(entry)).resolve().parent
    raise RuntimeError("HelixScope distribution is missing its resource manifest.")
