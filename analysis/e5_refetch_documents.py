"""E5 step 1: re-fetch the raw ChEMBL activities, keeping document identifiers.

Two jobs, both of which need the same download.

1. **The noise ceiling.** The deployed curation collapses repeated measurements
   of the same (molecule, isoform) by median and discards which paper each came
   from, so the spread between independent measurements of the same quantity
   cannot be recovered from the training set. Keeping `document_chembl_id` lets
   E5 estimate that spread and turn it into a ceiling on any model's R2.

2. **The filter cascade.** The 40,874 figure is the count *after* SMILES
   cleaning and the pAffinity range cut, not ChEMBL's raw total. The raw totals
   are recorded nowhere in the project, so the chain "raw to 40,874 to 31,253"
   cannot currently be written down. This script records every step.

Filters are deliberately identical to
`data_curation_scripts/fetch_chembl_bioactivity.py`, and the helpers are
imported from it rather than copied, so the two cannot drift apart.

Run from the project root (needs network access, takes a while):
    python -m analysis.e5_refetch_documents
"""
import collections
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

import pandas as pd

sys.path.insert(0, os.getcwd())

from analysis import ledger
from data_curation_scripts.fetch_chembl_bioactivity import (
    API, ISOFORMS, MAX_PAFFINITY, MIN_PAFFINITY, clean_smiles, resolve_target,
)

OUT_CSV = os.path.join("results", "e5_raw_activities.csv.gz")
CASCADE_JSON = os.path.join("results", "e5_filter_cascade.json")
CACHE_DIR = os.path.join("results", "e5_cache")

# Smaller pages and a longer ladder than the curation script uses. The first
# attempt at this fetch timed out part way through CA I and lost 8,000 already
# downloaded rows, so pages are cached per isoform and a rerun resumes instead
# of starting again.
PAGE_SIZE = 500
TIMEOUT = 180
RETRIES = 8


def _get(path, params):
    """ChEMBL GET with exponential backoff. Raises only after RETRIES attempts."""
    url = f"{API}/{path}?{urllib.parse.urlencode(params)}"
    request = urllib.request.Request(url, headers={"User-Agent": "ca-predictor-curation"})
    for attempt in range(RETRIES):
        try:
            with urllib.request.urlopen(request, timeout=TIMEOUT) as response:
                return json.load(response)
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as e:
            if attempt + 1 == RETRIES:
                raise
            delay = min(60, 3 * 2 ** attempt)
            print(f"    retrying in {delay}s after {type(e).__name__}", flush=True)
            time.sleep(delay)

# The deployed fetch keeps four fields. These are those plus the provenance the
# noise estimate needs: which document and which assay a value came from.
FIELDS = ("molecule_chembl_id,canonical_smiles,pchembl_value,standard_type,"
          "document_chembl_id,assay_chembl_id,standard_value,standard_units")


def fetch_with_documents(label, chembl_id):
    """Every usable IC50/Ki activity for one target, with its document.

    Returns (rows, raw_total) where raw_total is ChEMBL's own count for the
    query, before any of this project's filtering. Completed isoforms are
    cached under results/e5_cache/, so a rerun after a network failure skips
    whatever already downloaded.
    """
    os.makedirs(CACHE_DIR, exist_ok=True)
    cache = os.path.join(CACHE_DIR, f"{label.replace(' ', '_')}.json")
    if os.path.exists(cache):
        with open(cache) as f:
            payload = json.load(f)
        print(f"    cached: {len(payload['rows'])}/{payload['raw_total']}", flush=True)
        return payload["rows"], payload["raw_total"]

    rows, offset, raw_total = [], 0, None
    while True:
        payload = _get("activity.json", {
            "target_chembl_id": chembl_id,
            "standard_type__in": "IC50,Ki",
            "standard_relation": "=",
            "standard_units": "nM",
            "pchembl_value__isnull": "false",
            "only": FIELDS,
            "limit": PAGE_SIZE,
            "offset": offset,
        })
        batch = payload.get("activities", [])
        rows += batch
        raw_total = payload["page_meta"]["total_count"]
        offset += PAGE_SIZE
        print(f"    {min(offset, raw_total)}/{raw_total}", flush=True)
        if offset >= raw_total or not batch:
            break

    with open(cache, "w") as f:
        json.dump({"raw_total": raw_total, "rows": rows}, f)
    return rows, raw_total


def main():
    os.makedirs("results", exist_ok=True)
    kept, cascade = [], {}

    for label, (accession, gene) in ISOFORMS.items():
        chembl_id = resolve_target(accession)
        print(f"{label} ({accession} -> {chembl_id}):", flush=True)
        activities, raw_total = fetch_with_documents(label, chembl_id)

        counts = collections.Counter()
        counts["raw_returned"] = len(activities)
        kinds = collections.Counter()

        for activity in activities:
            smiles = clean_smiles(activity.get("canonical_smiles"))
            value = activity.get("pchembl_value")
            if not smiles:
                counts["dropped_unparsable_smiles"] += 1
                continue
            if value is None:
                counts["dropped_no_pchembl"] += 1
                continue
            value = float(value)
            if not MIN_PAFFINITY <= value <= MAX_PAFFINITY:
                counts["dropped_out_of_range"] += 1
                continue
            counts["kept"] += 1
            kinds[activity.get("standard_type")] += 1
            kept.append({
                "target_name": label,
                "accession": accession,
                "chembl_target": chembl_id,
                "molecule_chembl_id": activity.get("molecule_chembl_id"),
                "clean_smiles": smiles,
                "pAffinity": value,
                "standard_type": activity.get("standard_type"),
                "document_chembl_id": activity.get("document_chembl_id"),
                "assay_chembl_id": activity.get("assay_chembl_id"),
            })

        cascade[label] = {
            "chembl_target": chembl_id,
            "chembl_raw_total_count": raw_total,
            **dict(counts),
            "types_kept": dict(kinds),
            "unique_molecules_kept": len({r["clean_smiles"] for r in kept
                                          if r["target_name"] == label}),
            "unique_documents_kept": len({r["document_chembl_id"] for r in kept
                                          if r["target_name"] == label}),
        }
        print(f"  raw {raw_total}, kept {counts['kept']}, "
              f"molecules {cascade[label]['unique_molecules_kept']}, "
              f"documents {cascade[label]['unique_documents_kept']}", flush=True)
        time.sleep(1)

    frame = pd.DataFrame(kept)
    frame.to_csv(OUT_CSV, index=False, compression="gzip")

    totals = {
        "chembl_raw_total_count": sum(c["chembl_raw_total_count"] for c in cascade.values()),
        "raw_returned": sum(c["raw_returned"] for c in cascade.values()),
        "dropped_unparsable_smiles": sum(c.get("dropped_unparsable_smiles", 0) for c in cascade.values()),
        "dropped_no_pchembl": sum(c.get("dropped_no_pchembl", 0) for c in cascade.values()),
        "dropped_out_of_range": sum(c.get("dropped_out_of_range", 0) for c in cascade.values()),
        "kept_measurements": int(len(frame)),
        "pairs_after_median_aggregation": int(
            frame.groupby(["target_name", "clean_smiles"]).ngroups),
        "unique_molecules": int(frame["clean_smiles"].nunique()),
        "unique_documents": int(frame["document_chembl_id"].nunique()),
        "ki_kept": int((frame["standard_type"] == "Ki").sum()),
        "ic50_kept": int((frame["standard_type"] == "IC50").sum()),
    }

    with open(CASCADE_JSON, "w") as f:
        json.dump({"per_isoform": cascade, "totals": totals}, f, indent=2, sort_keys=True)

    ledger.record(
        key="e5_refetch",
        script="analysis/e5_refetch_documents.py",
        values={"totals": totals, "per_isoform": cascade},
        inputs=[],
        seed=None,
        notes="ChEMBL REST re-fetch under the deployed filters plus "
              "document_chembl_id and assay_chembl_id. Supplies the raw-to-kept "
              "filter cascade the project never recorded, and the repeated "
              "measurements the noise ceiling needs. Fetched "
              f"{time.strftime('%Y-%m-%d')}.",
    )

    print("\ntotals:")
    for k, v in totals.items():
        print(f"  {k:36s} {v}")
    print(f"\nwrote {OUT_CSV} and {CASCADE_JSON}")


if __name__ == "__main__":
    main()
