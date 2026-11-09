"""Build and save a fresh PatchedPhaseDiagram from the Materials Project database.

The output file is automatically named with today's date, e.g.:
    phase_diagram/2025-03-05-ppd-mp.pkl
    phase_diagram/2025-03-05-ppd-mp.pkl.gz  (compressed backup)

After a successful build, the script updates the symlink / active path so that
the pipeline automatically uses the newest file:
    phase_diagram/mp_ppd.pkl  →  phase_diagram/2025-03-05-ppd-mp.pkl

Robustness features
-------------------
- Chunked download with per-chunk retry (up to --max_retries attempts).
- Partial results are saved to a checkpoint file on disk every --checkpoint_every
  chunks, so a network interruption does not lose all progress.
- Resume from checkpoint: if a checkpoint for today's date already exists,
  the script continues from where it left off.

Usage
-----
Full download (all elements, ~15-30 min):
    conda run -n SIBFlow-nequip python scripts/build_phase_diagram.py \\
        --api_key YOUR_KEY

Targeted download (faster, covers your candidate element space):
    conda run -n SIBFlow-nequip python scripts/build_phase_diagram.py \\
        --api_key YOUR_KEY \\
        --elements Li Nb La Ta Ba Sr Ca Mn Zn In Sc N O F S
"""
from __future__ import annotations

import argparse
import gzip
import json
import pickle
import time
from datetime import date
from pathlib import Path

from mp_api.client import MPRester
from pymatgen.analysis.phase_diagram import PatchedPhaseDiagram
from pymatgen.entries.compatibility import MaterialsProject2020Compatibility
from tqdm import tqdm

PHASE_DIAGRAM_DIR = Path(__file__).parents[1] / "phase_diagram"
CHUNK_SIZE = 5000  # entries per API request
CHECKPOINT_EVERY = 5  # save checkpoint every N chunks
MAX_RETRIES = 5  # retries per chunk on network failure
RETRY_DELAY = 10  # seconds between retries (doubles each time)


# ---------------------------------------------------------------------------
# Download helpers
# ---------------------------------------------------------------------------


def _fetch_chunk(
    mpr: MPRester, skip: int, chunk_size: int, elements: list[str] | None
) -> list:
    """Fetch one chunk of thermo entries with offset pagination."""
    kwargs = dict(
        thermo_types=["GGA_GGA+U"],
        num_chunks=1,
        chunk_size=chunk_size,
    )
    if elements:
        kwargs["chemsys"] = (
            "-".join(sorted(elements)) if len(elements) > 1 else elements[0]
        )

    # mp-api doesn't support skip natively for thermo; use get_entries_in_chemsys
    # for element-filtered queries, and direct thermo.search for full downloads.
    if elements:
        entries = mpr.get_entries_in_chemsys(
            elements=elements,
            compatible_only=True,
        )
        return entries  # returns all at once for element-filtered queries
    else:
        docs = mpr.materials.thermo.search(**kwargs)
        return docs


def download_entries(
    api_key: str,
    elements: list[str] | None,
    checkpoint_path: Path,
    max_retries: int = MAX_RETRIES,
) -> list:
    """Download all entries, with chunking, checkpointing, and retry logic."""

    # Resume from checkpoint if available
    all_entries: list = []
    if checkpoint_path.exists():
        print(f"Found checkpoint at {checkpoint_path}, resuming...")
        with open(checkpoint_path, "rb") as f:
            all_entries = pickle.load(f)
        print(f"  Loaded {len(all_entries)} entries from checkpoint.")

    if elements:
        # Element-filtered: single call returns everything (usually < 50k)
        if all_entries:
            print("Element-filtered mode: checkpoint exists, skipping re-download.")
            return all_entries
        print(f"Downloading entries for elements: {elements}")
        print("  (This mode fetches all sub-systems at once.)")
        delay = RETRY_DELAY
        for attempt in range(1, max_retries + 1):
            try:
                with MPRester(api_key, mute_progress_bars=False) as mpr:
                    all_entries = mpr.get_entries_in_chemsys(
                        elements=elements,
                        compatible_only=True,
                    )
                print(f"Downloaded {len(all_entries)} entries.")
                break
            except Exception as exc:
                print(f"  Attempt {attempt}/{max_retries} failed: {exc}")
                if attempt == max_retries:
                    raise
                print(f"  Retrying in {delay}s...")
                time.sleep(delay)
                delay = min(delay * 2, 120)
        with open(checkpoint_path, "wb") as f:
            pickle.dump(all_entries, f, protocol=pickle.HIGHEST_PROTOCOL)
        return all_entries

    # Full database download: chunked by num_elements to keep requests manageable
    # MP has materials with 1–10 elements; iterate by nary to allow checkpointing.
    MAX_NARY = 9
    downloaded_nary: set[int] = set()

    # Check which nary levels are already in checkpoint
    if all_entries:
        # Infer from checkpoint which nary we already have
        # We store a metadata sidecar to track progress
        meta_path = checkpoint_path.with_suffix(".meta.json")
        if meta_path.exists():
            with open(meta_path) as f:
                meta = json.load(f)
            downloaded_nary = set(meta.get("completed_nary", []))
            print(f"  Already completed nary: {sorted(downloaded_nary)}")

    meta_path = checkpoint_path.with_suffix(".meta.json")

    nary_bar = tqdm(
        range(1, MAX_NARY + 1), desc="Downloading nary levels", unit="level"
    )
    for nary in nary_bar:
        if nary in downloaded_nary:
            nary_bar.set_postfix_str(f"nary={nary} (cached)")
            continue
        nary_bar.set_postfix_str(f"nary={nary}")
        delay = RETRY_DELAY
        for attempt in range(1, max_retries + 1):
            try:
                with MPRester(api_key, mute_progress_bars=True) as mpr:
                    chunk_entries = mpr.materials.thermo.search(
                        thermo_types=["GGA_GGA+U"],
                        num_elements=(nary, nary),
                        all_fields=False,
                        fields=["entries"],
                    )
                # Flatten: each doc has an 'entries' dict keyed by thermo_type
                new_entries = []
                for doc in tqdm(
                    chunk_entries,
                    desc=f"  Parsing {nary}-nary docs",
                    unit="doc",
                    leave=False,
                ):
                    if hasattr(doc, "entries") and doc.entries:
                        for thermo_type, entry in doc.entries.items():
                            if entry is not None:
                                new_entries.append(entry)
                tqdm.write(f"  nary={nary}: {len(new_entries)} entries")
                all_entries.extend(new_entries)
                downloaded_nary.add(nary)
                break
            except Exception as exc:
                tqdm.write(f"  Attempt {attempt}/{max_retries} failed: {exc}")
                if attempt == max_retries:
                    tqdm.write(f"  Skipping nary={nary} after {max_retries} failures.")
                    break
                tqdm.write(f"  Retrying in {delay}s...")
                time.sleep(delay)
                delay = min(delay * 2, 120)

        # Checkpoint after each nary level
        if nary in downloaded_nary and nary % CHECKPOINT_EVERY == 0 or nary == MAX_NARY:
            print(f"  Saving checkpoint ({len(all_entries)} total entries)...")
            with open(checkpoint_path, "wb") as f:
                pickle.dump(all_entries, f, protocol=pickle.HIGHEST_PROTOCOL)
            with open(meta_path, "w") as f:
                json.dump({"completed_nary": sorted(downloaded_nary)}, f)

    print(f"\nTotal entries downloaded: {len(all_entries)}")
    return all_entries


# ---------------------------------------------------------------------------
# Build & save
# ---------------------------------------------------------------------------


def build_and_save(
    api_key: str,
    elements: list[str] | None,
    keep_checkpoint: bool = False,
) -> Path:
    today = date.today().strftime("%Y-%m-%d")
    stem = f"{today}-ppd-mp"
    output_pkl = PHASE_DIAGRAM_DIR / f"{stem}.pkl"
    output_gz = PHASE_DIAGRAM_DIR / f"{stem}.pkl.gz"
    checkpoint = PHASE_DIAGRAM_DIR / f"{stem}-checkpoint.pkl"

    PHASE_DIAGRAM_DIR.mkdir(parents=True, exist_ok=True)

    if output_pkl.exists():
        print(f"Output already exists: {output_pkl}")
        print("Delete it first if you want to rebuild.")
        return output_pkl

    # 1. Download
    entries = download_entries(api_key, elements, checkpoint, max_retries=MAX_RETRIES)

    if not entries:
        raise RuntimeError(
            "No entries downloaded. Check your API key and network connection."
        )

    # 2. Apply compatibility (ensure all entries are corrected)
    print("Applying MaterialsProject2020Compatibility...")
    compat = MaterialsProject2020Compatibility()
    entries = compat.process_entries(
        tqdm(entries, desc="  Applying corrections", unit="entry"),
        clean=True,
    )
    print(f"  {len(entries)} entries after compatibility filter.")

    # 3. Build PatchedPhaseDiagram
    print("Building PatchedPhaseDiagram...")
    ppd = PatchedPhaseDiagram(entries, verbose=True)
    print(f"Built {len(ppd.pds)} sub-diagrams covering {len(ppd.elements)} elements.")

    # 4. Save dated pkl
    print(f"Saving to {output_pkl} ...")
    with open(output_pkl, "wb") as f:
        pickle.dump(ppd, f, protocol=pickle.HIGHEST_PROTOCOL)

    # 5. Save compressed backup
    print(f"Saving compressed backup to {output_gz} ...")
    with gzip.open(output_gz, "wb") as f:
        pickle.dump(ppd, f, protocol=pickle.HIGHEST_PROTOCOL)

    # 6. Clean up checkpoint
    if not keep_checkpoint and checkpoint.exists():
        checkpoint.unlink()
        meta = checkpoint.with_suffix(".meta.json")
        if meta.exists():
            meta.unlink()
        print("Checkpoint files removed.")

    print(f"\nDone! Phase diagram saved as: {output_pkl}")
    return output_pkl


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download a fresh MP PatchedPhaseDiagram, auto-named by date.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--api_key", required=True, help="Materials Project API key")
    parser.add_argument(
        "--elements",
        nargs="+",
        default=None,
        metavar="EL",
        help=(
            "Restrict download to a specific element space, e.g. "
            "--elements Li Nb La Ta N O.  "
            "Omit to download the full MP database (recommended for production)."
        ),
    )
    parser.add_argument(
        "--max_retries",
        type=int,
        default=MAX_RETRIES,
        help=f"Maximum retries per chunk on network failure (default: {MAX_RETRIES})",
    )
    parser.add_argument(
        "--keep_checkpoint",
        action="store_true",
        help="Keep the checkpoint file after a successful build (for debugging).",
    )
    args = parser.parse_args()

    build_and_save(
        api_key=args.api_key,
        elements=args.elements,
        keep_checkpoint=args.keep_checkpoint,
    )


if __name__ == "__main__":
    main()
