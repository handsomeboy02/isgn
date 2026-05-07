import argparse
import os
from collections import OrderedDict
from pathlib import Path
import warnings
from typing import Dict, List, Optional, Tuple

import pandas as pd
import torch
from Bio.PDB import PDBParser
from Bio.PDB.PDBExceptions import PDBConstructionWarning
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer


AA3_TO_1 = {
    "ALA": "A",
    "ARG": "R",
    "ASN": "N",
    "ASP": "D",
    "CYS": "C",
    "GLN": "Q",
    "GLU": "E",
    "GLY": "G",
    "HIS": "H",
    "ILE": "I",
    "LEU": "L",
    "LYS": "K",
    "MET": "M",
    "PHE": "F",
    "PRO": "P",
    "SER": "S",
    "THR": "T",
    "TRP": "W",
    "TYR": "Y",
    "VAL": "V",
    "MSE": "M",
    "SEC": "X",
    "PYL": "X",
    "ASX": "X",
    "GLX": "X",
    "UNK": "X",
}


BASE_DIR = Path(__file__).parent
REAL_BASE_DIR = Path(__file__).resolve().parent


DEFAULT_MODEL_DIRS = [
    os.environ.get("ESM_MODEL_DIR", "").strip(),
    str(BASE_DIR / "esm2_650M"),
    str(REAL_BASE_DIR / "esm2_650M"),
    "/home/lh/workspace/Surface_EHIGN/esm2_650M",
    "/dmci_user/lh/workspace/Surface_EHIGN/esm2_650M",
]

DEFAULT_ROOTS = [
    str(BASE_DIR / "data/PdbBind/pdb_files"),
    str(BASE_DIR / "data/PdbBind2019/pdb_files"),
    str(BASE_DIR / "data/PdbBind2013/pdb_files"),
]

DEFAULT_OUTPUT = str(BASE_DIR / ".fusion/esm2_embeddings_650M_ALL.pt")

DEFAULT_COVERAGE_CSVS = [
    str(BASE_DIR / "data/train.csv"),
    str(BASE_DIR / "data/valid.csv"),
    str(BASE_DIR / "data/test.csv"),
    str(BASE_DIR / "cluster_split/train_cluster_split.csv"),
    str(BASE_DIR / "cluster_split/valid_cluster_split.csv"),
    str(BASE_DIR / "data/train2020.csv"),
    str(BASE_DIR / "data/valid2020.csv"),
    str(BASE_DIR / "data/test2013.csv"),
    str(BASE_DIR / "data/test2019.csv"),
]


warnings.simplefilter("ignore", PDBConstructionWarning)


def resolve_model_dir(cli_value: Optional[str]) -> Path:
    candidates: List[str] = []
    if cli_value:
        candidates.append(cli_value)
    candidates.extend(DEFAULT_MODEL_DIRS)
    for candidate in candidates:
        if not candidate:
            continue
        path = Path(candidate).expanduser()
        if path.exists():
            return path.resolve()
    raise FileNotFoundError(
        "Could not locate the local ESM-2 model directory. "
        "Pass --model-dir or set ESM_MODEL_DIR to the folder that contains config.json and pytorch_model.bin."
    )


def discover_roots(explicit_roots: Optional[List[str]]) -> List[Path]:
    if explicit_roots:
        roots = [Path(root).expanduser().resolve() for root in explicit_roots]
        return [root for root in roots if root.exists()]

    roots: List[Path] = []
    for root in DEFAULT_ROOTS:
        path = Path(root)
        if path.exists():
            roots.append(path.resolve())
    return roots


def find_complex_dirs(root: Path) -> List[Path]:
    return sorted([path for path in root.iterdir() if path.is_dir()])


def pick_protein_file(complex_dir: Path, pdb_id: str) -> Optional[Path]:
    candidates = [
        complex_dir / f"{pdb_id}_protein.pdb",
        complex_dir / f"{pdb_id}_pocket.pdb",
        complex_dir / f"{pdb_id}.pdb",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def sequence_from_pdb(pdb_file: Path) -> str:
    seqres_by_chain: OrderedDict[str, List[str]] = OrderedDict()
    has_seqres = False

    with pdb_file.open("r", encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            if not line.startswith("SEQRES"):
                continue
            has_seqres = True
            chain_id = line[11].strip() or "_"
            residues = line[19:].split()
            chain_seq = seqres_by_chain.setdefault(chain_id, [])
            for residue_name in residues:
                chain_seq.append(AA3_TO_1.get(residue_name.upper(), "X"))

    if has_seqres:
        return "".join("".join(chain_seq) for chain_seq in seqres_by_chain.values())

    parser = PDBParser(QUIET=True)
    try:
        structure = parser.get_structure("protein", str(pdb_file))
    except Exception:
        return ""

    seq = []
    for model in structure:
        for chain in model:
            for residue in chain:
                if residue.id[0] != " ":
                    continue
                seq.append(AA3_TO_1.get(residue.get_resname().upper(), "X"))
    return "".join(seq)


def collect_items(roots: List[Path], limit: Optional[int] = None) -> List[Tuple[str, Path]]:
    items: List[Tuple[str, Path]] = []
    seen = set()

    for root in roots:
        for complex_dir in find_complex_dirs(root):
            pdb_id = complex_dir.name.lower()
            if pdb_id in seen:
                continue
            protein_file = pick_protein_file(complex_dir, pdb_id)
            if protein_file is None:
                continue
            items.append((pdb_id, protein_file))
            seen.add(pdb_id)
            if limit is not None and len(items) >= limit:
                return items

    return items


def atomic_save(obj, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(output_path.suffix + ".tmp")
    torch.save(obj, tmp_path)
    os.replace(tmp_path, output_path)


def load_existing_cache(output_path: Path) -> Dict[str, torch.Tensor]:
    if output_path.exists():
        print(f"🔄 Loading existing cache from {output_path}")
        return torch.load(output_path, map_location="cpu")
    return {}


def sequence_batch_iterator(items: List[Tuple[str, str]], batch_size: int):
    for start in range(0, len(items), batch_size):
        yield items[start : start + batch_size]


def check_coverage(cache: Dict[str, torch.Tensor], csv_paths: List[str]) -> None:
    print("\nCoverage check")
    for csv_path in csv_paths:
        path = Path(csv_path)
        if not path.exists():
            continue
        try:
            df = pd.read_csv(path)
        except Exception as exc:
            print(f"⚠️ {csv_path}: failed to read ({exc})")
            continue
        if "pdbid" not in df.columns:
            print(f"⚠️ {csv_path}: no pdbid column")
            continue
        ids = df["pdbid"].astype(str).str.lower().tolist()
        hit_count = sum(1 for pdbid in ids if pdbid in cache)
        coverage = hit_count / len(ids) if ids else 0.0
        print(f"{csv_path}: {hit_count}/{len(ids)} ({coverage:.2%})")
        if coverage < 1.0:
            missing = [pdbid for pdbid in ids if pdbid not in cache][:5]
            print(f"  missing examples: {missing}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate or refresh ESM-2 cache files for PDBbind-style datasets.")
    parser.add_argument(
        "--output",
        default=DEFAULT_OUTPUT,
        help="Path to the torch-saved embedding cache.",
    )
    parser.add_argument(
        "--model-dir",
        default=None,
        help="Local HuggingFace-style ESM-2 directory. Defaults to ESM_MODEL_DIR, ./esm2_650M, or the original Surface_EHIGN path.",
    )
    parser.add_argument(
        "--root",
        action="append",
        dest="roots",
        default=None,
        help="Dataset root containing <pdbid>/<pdbid>_protein.pdb. Repeat to scan multiple roots.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
        help="Inference batch size. Keep this small for the 650M model.",
    )
    parser.add_argument(
        "--max-residues",
        type=int,
        default=1024,
        help="Maximum number of residues to keep per sequence before truncation.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from an existing cache instead of starting from scratch.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Process at most this many complexes. Useful for a smoke test.",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Skip generation and only print coverage for the existing cache.",
    )
    args = parser.parse_args()

    output_path = Path(args.output).expanduser().resolve()
    roots = discover_roots(args.roots)
    if not roots:
        raise FileNotFoundError("No dataset roots were found. Pass --root explicitly.")

    if args.check_only:
        cache = load_existing_cache(output_path)
        check_coverage(cache, DEFAULT_COVERAGE_CSVS)
        return

    model_dir = resolve_model_dir(args.model_dir)
    print(f"🚀 Using local ESM-2 model directory: {model_dir}")
    print(f"📂 Dataset roots: {[str(root) for root in roots]}")

    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    model = AutoModel.from_pretrained(str(model_dir), local_files_only=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device).eval()
    max_residues = min(int(args.max_residues), int(getattr(model.config, "max_position_embeddings", 1026)) - 2)
    if max_residues <= 0:
        raise ValueError("max_residues must be positive after model limit adjustment.")
    print(f"🧠 Inference device: {device}")
    print(f"✂️ Max residues per sequence: {max_residues}")

    cache: Dict[str, torch.Tensor] = {}
    if args.resume and output_path.exists():
        cache = load_existing_cache(output_path)
        print(f"✅ Loaded {len(cache)} cached embeddings.")
    elif output_path.exists():
        backup_path = output_path.with_name(output_path.name + ".bak")
        os.replace(output_path, backup_path)
        print(f"🗄️ Existing cache backed up to {backup_path}")

    items = collect_items(roots, limit=args.limit)
    if not items:
        raise FileNotFoundError("No protein PDB files were found under the configured roots.")

    pending: List[Tuple[str, str]] = []
    new_count = 0
    skipped_count = 0
    truncated_count = 0

    def encode_batch(batch_ids: List[str], batch_sequences: List[str]) -> None:
        nonlocal new_count

        if not batch_ids:
            return

        try:
            with torch.inference_mode():
                inputs = tokenizer(
                    batch_sequences,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=max_residues + 2,
                )
                inputs = {key: value.to(device) for key, value in inputs.items()}
                outputs = model(**inputs)
                hidden_states = outputs.last_hidden_state
        except RuntimeError as exc:
            if device.type == "cuda" and "out of memory" in str(exc).lower() and len(batch_ids) > 1:
                torch.cuda.empty_cache()
                midpoint = len(batch_ids) // 2
                encode_batch(batch_ids[:midpoint], batch_sequences[:midpoint])
                encode_batch(batch_ids[midpoint:], batch_sequences[midpoint:])
                return
            raise

        attention_mask = inputs["attention_mask"]
        for row_idx, pdb_id_item in enumerate(batch_ids):
            token_count = int(attention_mask[row_idx].sum().item())
            residue_count = max(token_count - 2, 0)
            embedding = hidden_states[row_idx, 1 : 1 + residue_count, :].detach().cpu().clone().float()
            cache[pdb_id_item] = embedding
            new_count += 1

        del inputs, outputs, hidden_states
        if device.type == "cuda":
            torch.cuda.empty_cache()

    for pdb_id, pdb_file in tqdm(items, desc="Scanning complexes"):
        if pdb_id in cache:
            skipped_count += 1
            continue

        sequence = sequence_from_pdb(pdb_file).upper().replace(" ", "")
        if not sequence:
            print(f"⚠️ Empty sequence for {pdb_id} ({pdb_file}). Skipping.")
            continue

        if len(sequence) > max_residues:
            sequence = sequence[:max_residues]
            truncated_count += 1

        pending.append((pdb_id, sequence))

        if len(pending) < args.batch_size:
            continue

        batch_ids = [item[0] for item in pending]
        batch_sequences = [item[1] for item in pending]
        pending = []
        encode_batch(batch_ids, batch_sequences)

        if new_count % 100 == 0:
            atomic_save(cache, output_path)

    if pending:
        batch_ids = [item[0] for item in pending]
        batch_sequences = [item[1] for item in pending]
        encode_batch(batch_ids, batch_sequences)

    atomic_save(cache, output_path)

    print(f"✅ Saved {len(cache)} embeddings to {output_path}")
    print(f"   new embeddings: {new_count}")
    print(f"   skipped existing: {skipped_count}")
    print(f"   truncated sequences: {truncated_count}")
    check_coverage(cache, DEFAULT_COVERAGE_CSVS)


if __name__ == "__main__":
    main()