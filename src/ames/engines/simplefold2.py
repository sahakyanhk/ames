"""SimpleFold2 structure prediction for AMES on CUDA."""

import csv
import json
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from atomworks.io.utils.io_utils import to_pdb_string
from biotite.structure.io import pdbx
from simplefold2 import SF2Model
from simplefold2.confidence.scorer import ConfidenceScorer
from simplefold2.data.query import parse_json
from simplefold2.predict import Predictor

from .queries import normalize_chain, normalize_input_fold_list


@cache
def _predictor() -> Predictor:
    model = SF2Model.from_pretrained("simplefold2_3b", device="cuda")
    return Predictor(model, confidence_model=ConfidenceScorer.from_pretrained())


def _read_pdb(path: Path) -> str:
    atoms = pdbx.get_structure(pdbx.CIFFile.read(path), model=1, extra_fields=["b_factor"])
    # SimpleFold2 gives new SMILES ligands names like LIG1. PDB has three columns.
    atoms.res_name[atoms.hetero & (np.strings.str_len(atoms.res_name) > 3)] = "LIG"
    return to_pdb_string(atoms)


def simplefold2_runner(
    input_fold_list, num_samples: int = 3,
) -> tuple[list[str], list[float], list[float], list[float]]:
    """Return the top-ranked PDB, mean pLDDT, pTM and ipTM for each input, in order."""
    if num_samples < 1:
        raise ValueError("SimpleFold2 requires at least one diffusion sample")

    structures, plddts, ptms, iptms = [], [], [], []
    for index, chains in enumerate(normalize_input_fold_list(input_fold_list), start=1):
        name = f"id{index}"
        native_chains = [normalize_chain(chain, i) for i, chain in enumerate(chains)]
        [query] = parse_json(json.dumps({"queries": {name: {"chains": native_chains}}}))

        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            result = _predictor().run_query(query, directory, num_samples=num_samples, msa_mode="single")
            if not result.get("ranking"):
                details = " ".join(result["warnings"])
                raise RuntimeError(f"SimpleFold2 returned no confidence scores for {name}. {details}")

            with (directory / "ranking_scores.csv").open(newline="") as ranking:
                best = next(csv.DictReader(ranking))
            structures.append(_read_pdb(directory / best["structure"]))
            plddts.append(round(float(best["avg_plddt"]) / 100, 3))
            ptms.append(round(float(best["ptm"]), 3))
            iptms.append(round(float(best["iptm"] or 0), 3))

    return structures, plddts, ptms, iptms
