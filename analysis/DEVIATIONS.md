# Deviations from `analysis/PROTOCOL.md`

Every departure from the pre-registered protocol is logged here with its date,
what changed, and why. An empty section means no deviation yet.

## Phase 0

No deviations. Phase 0 is the audit that precedes the protocol, so the protocol
does not constrain it.

Two observations made during Phase 0 that constrain later experiments, recorded
here because they were not foreseen when the master prompt was written:

1. **The 3D viewer exists.** The master prompt lists a 3D viewer among the
   features the live site lacks, and asks QA to treat any `3Dmol` occurrence as
   something to remove. 3Dmol.js 2.0.4 is in fact loaded and used on two panels
   (`templates/home.html:842-847, 968-971`). The QA rule in section 10 step 3 of
   the master prompt is amended: `3Dmol` is an allowed hit, and the server
   section may describe the viewer once E8 confirms it renders live. See
   `results/phase0_ground_truth.md` section 8.

2. **The docking numbers are not yet traceable.** The test suite asserts
   RMSD thresholds but does not record the measured values, and no no-zinc
   control exists in the suite. E7 is therefore a new script rather than a
   re-run of `tests/test_docking.py` alone, as section 5 E7 of the master prompt
   partly assumed. See `results/phase0_ground_truth.md` section 7.

## E1 to E8

No deviations yet; these experiments have not been run.
