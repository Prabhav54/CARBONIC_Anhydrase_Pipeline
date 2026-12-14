"""E8: what the deployed server does, and how long it takes, measured.

The code comments claim about 25 s for receptor preparation and map building and
30 to 50 s per docking. Comments are claims, not measurements, so this script
times the live deployment and records what it observes.

It also checks each statement the manuscript intends to make about the
interface against the page the server actually returns, because the master plan
for this paper asserted the site has no 3D viewer when it has one, and that kind
of error should be caught by a script rather than by a reader.

Deliberately gentle: docking costs the deployment real compute, so the number
of docking calls is small and stated. Everything is timed from the client, so
the numbers include network latency and a cold serverless instance where noted.
That is the right measurement, because it is what a user waits.

Run from the project root:
    python -m analysis.e8_server_facts
    python -m analysis.e8_server_facts --base http://127.0.0.1:5000
"""
import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

import numpy as np

sys.path.insert(0, os.getcwd())

from analysis import ledger

LIVE = "https://carbonic-anhydrase-pipeline.vercel.app"
TIMEOUT = 300

ACETAZOLAMIDE = "CC(=O)Nc1nnc(s1)S(=O)(=O)N"
METHAZOLAMIDE = "CC(=O)N=c1sc(S(=O)(=O)N)nn1C"
STRUCTURE = "3HS4"

# Repetitions. Docking is the expensive one, so it is deliberately low.
N_PAGE = 5
N_STRUCTURE = 3
N_PREDICT = 5
N_DOCK = 3

# Claims the manuscript may want to make about the interface, each checked
# against the returned HTML. True means the page must contain the pattern;
# False means it must not.
INTERFACE_CLAIMS = {
    "loads a 3Dmol viewer": (True, r"3Dmol(-min)?\.js"),
    "names the twelve isoforms": (True, r"CA XIV"),
    "says a withheld isoform is not scored": (True, r"withheld|not scored|cannot"),
    "offers a molecular sketcher": (False, r"ketcher|jsme|JSME|marvinjs"),
    "draws a radar or spider chart": (False, r"radar|[Cc]hart\.js|[Pp]lotly"),
    "offers analogue or de novo generation": (False, r"de novo|analogue generation|generative"),
    "claims molecular dynamics": (False, r"molecular dynamics|OpenMM"),
    "claims ADMET beyond QED and Lipinski": (False, r"ADMET prediction|toxicity prediction"),
    "names the score as pIC50": (False, r"pIC50"),
}

# Claims that can only be checked on a page that has molecules on it, so they
# are matched against the /predict response rather than the home page. The 2D
# depiction lives here because the home page has nothing to depict: checking it
# on the home page could only ever confirm that a drawing library was loaded,
# not that a molecule was actually drawn.
RESULT_CLAIMS = {
    "depicts each molecule in 2D": (True, r'class="mol"'),
    "falls back to raw SMILES text for any molecule": (False, r'class="mol-fallback"'),
}


def timed_get(url):
    started = time.perf_counter()
    request = urllib.request.Request(url, headers={"User-Agent": "ca-predictor-e8"})
    with urllib.request.urlopen(request, timeout=TIMEOUT) as response:
        body = response.read()
        status = response.status
    return time.perf_counter() - started, status, body


def timed_post_form(url, fields):
    data = urllib.parse.urlencode(fields).encode()
    request = urllib.request.Request(
        url, data=data, headers={"User-Agent": "ca-predictor-e8",
                                 "Content-Type": "application/x-www-form-urlencoded"})
    started = time.perf_counter()
    with urllib.request.urlopen(request, timeout=TIMEOUT) as response:
        body = response.read()
        status = response.status
    return time.perf_counter() - started, status, body


def timed_post_json(url, payload):
    data = json.dumps(payload).encode()
    request = urllib.request.Request(
        url, data=data, headers={"User-Agent": "ca-predictor-e8",
                                 "Content-Type": "application/json"})
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT) as response:
            body = response.read()
            status = response.status
    except urllib.error.HTTPError as e:
        body, status = e.read(), e.code
    return time.perf_counter() - started, status, body


def spread(values):
    """What a timing should be reported as: the range, not a single number."""
    if not values:
        return None
    arr = np.array(values, float)
    return {
        "n": int(len(arr)),
        "min_s": round(float(arr.min()), 2),
        "median_s": round(float(np.median(arr)), 2),
        "max_s": round(float(arr.max()), 2),
        "mean_s": round(float(arr.mean()), 2),
        "all_s": [round(float(v), 2) for v in arr],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default=LIVE, help="base URL to measure")
    args = parser.parse_args()
    base = args.base.rstrip("/")

    values = {"base_url": base, "measured_from": "client, including network latency"}

    # 1. The page itself. The first request may hit a cold serverless instance,
    #    so it is reported separately rather than averaged away.
    print(f"GET {base}/ ...", flush=True)
    cold, status, body = timed_get(f"{base}/")
    html = body.decode("utf-8", "replace")
    warm = []
    for _ in range(N_PAGE - 1):
        t, _, _ = timed_get(f"{base}/")
        warm.append(t)
    values["home_page"] = {
        "status": status,
        "bytes": len(body),
        "first_request_s": round(cold, 2),
        "subsequent": spread(warm),
    }
    print(f"  {status}, {len(body)} bytes, first {cold:.2f}s, "
          f"warm median {values['home_page']['subsequent']['median_s']}s")

    # 2. Interface claims, checked against the returned HTML.
    checks = {}
    for claim, (should_be_present, pattern) in INTERFACE_CLAIMS.items():
        found = bool(re.search(pattern, html))
        checks[claim] = {
            "expected_present": should_be_present,
            "found": found,
            "ok": found == should_be_present,
        }
    values["interface_claims"] = checks
    failed = [k for k, v in checks.items() if not v["ok"]]
    values["interface_claims_failed"] = failed

    # 3. Structure resolution, which includes receptor preparation.
    print(f"GET {base}/structure/{STRUCTURE} ...", flush=True)
    times, payload = [], None
    for i in range(N_STRUCTURE):
        t, status, body = timed_get(f"{base}/structure/{STRUCTURE}")
        times.append(t)
        if i == 0:
            payload = json.loads(body.decode("utf-8", "replace"))
            print(f"  {status}, first {t:.2f}s")
    values["structure_endpoint"] = {
        "pdb_id": STRUCTURE,
        "first_request_s": round(times[0], 2),
        "subsequent": spread(times[1:]),
        "isoform_reported": (payload or {}).get("isoform", {}).get("label")
        if isinstance((payload or {}).get("isoform"), dict) else None,
        "has_site": "site" in (payload or {}),
        "keys": sorted((payload or {}).keys()),
    }

    # 4. Prediction, for one molecule and for five.
    for label, candidates in (("one_molecule", [ACETAZOLAMIDE]),
                              ("five_molecules", [ACETAZOLAMIDE, METHAZOLAMIDE,
                                                  "CCOc1ccc2nc(sc2c1)S(=O)(=O)N",
                                                  "NS(=O)(=O)c1ccccc1",
                                                  "Cc1ccc(cc1)S(=O)(=O)N"])):
        print(f"POST {base}/predict ({label}) ...", flush=True)
        times = []
        for _ in range(N_PREDICT):
            t, status, body = timed_post_form(
                f"{base}/predict",
                {"target_pdb": STRUCTURE, "smiles_input": "\n".join(candidates)})
            times.append(t)
        result_html = body.decode("utf-8", "replace")
        values[f"predict_{label}"] = {
            "n_candidates": len(candidates),
            "status": status,
            "first_request_s": round(times[0], 2),
            "timing": spread(times),
        }
        print(f"  {status}, median {spread(times)['median_s']}s")

    # 4b. Claims that need a page with molecules on it, checked on the last
    #     result page fetched above.
    result_checks = {}
    for claim, (should_be_present, pattern) in RESULT_CLAIMS.items():
        found = bool(re.search(pattern, result_html))
        result_checks[claim] = {
            "expected_present": should_be_present,
            "found": found,
            "ok": found == should_be_present,
        }
    values["result_claims"] = result_checks
    values["result_claims_failed"] = [k for k, v in result_checks.items() if not v["ok"]]

    # 5. Docking. The first call pays receptor preparation and map building if
    #    the instance has not seen this structure; later calls should not.
    print(f"POST {base}/dock ...", flush=True)
    times, first_payload = [], None
    for i in range(N_DOCK):
        t, status, body = timed_post_json(
            f"{base}/dock", {"target_pdb": STRUCTURE, "smiles": ACETAZOLAMIDE})
        times.append(t)
        if i == 0:
            try:
                first_payload = json.loads(body.decode("utf-8", "replace"))
            except Exception:
                first_payload = {"unparsable": body[:200].decode("utf-8", "replace")}
        print(f"  call {i + 1}: {status}, {t:.2f}s", flush=True)

    poses = (first_payload or {}).get("poses") or []
    values["dock"] = {
        "pdb_id": STRUCTURE,
        "smiles": ACETAZOLAMIDE,
        "status": status,
        "first_request_s": round(times[0], 2),
        "subsequent": spread(times[1:]),
        "timing_all": spread(times),
        "n_poses_returned": len(poses),
        "scoring_reported": (first_payload or {}).get("scoring"),
        "isoform_reported": (first_payload or {}).get("isoform"),
        "rank1_score": poses[0].get("score") if poses else None,
        "rank1_zinc_distance_A": poses[0].get("zinc_distance") if poses else None,
        "rank1_zinc_contact": poses[0].get("zinc_contact") if poses else None,
        "error": (first_payload or {}).get("error"),
    }

    values["code_comment_claims_to_check"] = {
        "receptor_and_maps_about_25_s": "see structure_endpoint and dock first_request_s",
        "docking_30_to_50_s": "see dock.subsequent",
    }

    ledger.record(
        key="e8_server_facts",
        script="analysis/e8_server_facts.py",
        values=values,
        inputs=[],
        seed=None,
        notes=f"Timed from the client against {base}. Includes network latency "
              f"and, on a first request, a cold serverless instance. Docking "
              f"calls limited to {N_DOCK} because each costs the deployment "
              f"real compute.",
    )

    print("\ninterface claims:")
    for claim, c in checks.items():
        mark = "ok " if c["ok"] else "FAIL"
        print(f"  [{mark}] {claim}: expected "
              f"{'present' if c['expected_present'] else 'absent'}, "
              f"found {'present' if c['found'] else 'absent'}")
    if failed:
        print(f"\n{len(failed)} interface claim(s) do not hold; fix the "
              f"manuscript text, not the check:")
        for f in failed:
            print(f"  - {f}")


if __name__ == "__main__":
    main()
