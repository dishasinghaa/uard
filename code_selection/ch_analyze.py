"""
ch_analyze.py  -- thin wrapper so there is exactly ONE implementation of the analysis.

The selection-experiment analysis (complete candidate sets, DEV-tuned lambda, baselines, ablations, exploratory bootstrap CIs, saved analysis settings) lives inside
ch_select.py (v5.2).  This file just runs it in analyze-only mode and forwards every argument:

    python ch_analyze.py --out select.jsonl                 # same as: python ch_select.py --analyze_only --out select.jsonl
    python ch_analyze.py --out select.jsonl --sandbox_mode netns --B 4000

Keep ch_select.py in the same folder.  The OLD AUC-style analysis (does disagreement predict a visible-pass/holdout-fail gap?) is preserved unchanged as
ch_analyze_old_auc.py for the pilot data only; it does not use the action-relative J and must not be reported as a test of UARD's selection mechanism.
"""
import os, subprocess, sys

here = os.path.dirname(os.path.abspath(__file__))
sys.exit(subprocess.call([sys.executable, os.path.join(here, "ch_select.py"), "--analyze_only"] + sys.argv[1:]))
