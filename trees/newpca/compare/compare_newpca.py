"""The v3-vs-old comparison (compare/compare_v3.py) rerun with the new PCA indicator set. READOUT.

Same script, same models, same scorecard; only the inputs change:
  v3 walk-forward predictions  -> newpca/v3/results/predictions.csv
  old walk-forward predictions -> newpca/old_walkforward/results/predictions.csv
  old single split             -> refit on pca/pca_features_v3.csv, checked against
                                  newpca/old_single/results/classification.csv
  v3 single split              -> v3 code with the new PCA block (newpca/v3/run_v3_newpca.configure)

Run: python newpca/compare/compare_newpca.py   (writes newpca/compare/results/ and figures/)
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
NEWPCA = os.path.dirname(HERE)
TREES = os.path.dirname(NEWPCA)
ROOT = os.path.dirname(TREES)
sys.path[:0] = [TREES, NEWPCA, os.path.join(NEWPCA, "v3"), os.path.join(TREES, "compare")]
import compare_v3 as cv  # noqa: E402
import run_v3_newpca  # noqa: E402

if __name__ == "__main__":
    run_v3_newpca.configure()                      # new PCA block inside walkforward_v3 (v3 single split)
    cv.V3_PRED = os.path.join(NEWPCA, "v3/results/predictions.csv")
    cv.OLD_WF_PRED = os.path.join(NEWPCA, "old_walkforward/results/predictions.csv")
    cv.OLD_CLASSIFICATION = os.path.join(NEWPCA, "old_single/results/classification.csv")
    cv.OLD_PCA_FILE = os.path.join(ROOT, "pca/pca_features_v3.csv")
    cv.INCLUDE_TEAMMATE = False                    # the teammate's models exist only with the old PCA set
    cv.OUT = os.path.join(HERE, "results")
    cv.FIG = os.path.join(HERE, "figures")
    cv.main()
