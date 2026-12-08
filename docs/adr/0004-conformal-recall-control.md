# ADR-0004: Two outputs: high-precision auto-codes and recall-guaranteed suggestions

Auto-codes use per-label F1-optimal thresholds tuned on a dev split. Separately, the suggestion list
for human review is calibrated with Conformal Risk Control on a disjoint calibration split, so that the
expected fraction of true codes missing from the list is ≤ α (default 5%). The guarantee is
distribution-free and finite-sample; it assumes calibration and production encounters are exchangeable
(same site/note type), and must be re-run per site.
