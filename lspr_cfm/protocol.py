"""Laboratory text: the second text input of the co-attention block.

The text describes the synthesis on the autonomous hardware: the hot-plate stirrer (the only part that differs
between Hardware 1 and Hardware 2), the seed-mediated growth, the preparation of the seed solution and the UV-vis
characterisation. It follows the Experimental Section of the article that describes the platform (J. Am. Chem. Soc.
2026, 148, 19170) and is not redistributed. The package contains its token embeddings instead (cache/), which is all
that training, evaluation and prediction need.

The text itself is only needed to recompute the embeddings. Place it in the file named by `protocol_text_file` in the
config, a JSON object with one text per hardware: {"lab1": "...", "lab2": "..."}.
"""
import json
from pathlib import Path


def procedure_text(path, lab):
    """The laboratory text of a hardware, read from the JSON file `path`; None if the file is absent."""
    path = Path(path)
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))[lab]
