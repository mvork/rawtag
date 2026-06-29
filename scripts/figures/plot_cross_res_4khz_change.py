#!/usr/bin/env python
"""4 kHz -> 16 kHz fine-tuning score-change bar charts (MTAT), PR-AUC and ROC-AUC:
the 4 kHz-pretrained counterpart of plot_cross_res_change.py, measured against
each model's native 16 kHz baseline."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plot_cross_res_change as base

DATA_ROC = {
    "CCNN-CCNN":       {"source": base.DATA_ROC["CCNN-CCNN"]["scratch16_base"],       "zeroshot": 85.80,
                        "finetune": [85.3, 84.7, 85.9, 85.9, 86.4],
                        "scratch16": base.DATA_ROC["CCNN-CCNN"]["scratch16"],
                        "scratch16_base": base.DATA_ROC["CCNN-CCNN"]["scratch16_base"]},
    "CCNN-BiMamba":    {"source": base.DATA_ROC["CCNN-BiMamba"]["scratch16_base"],    "zeroshot": 86.20,
                        "finetune": [85.4, 85.6, 85.7, 86.1, 86.1],
                        "scratch16": base.DATA_ROC["CCNN-BiMamba"]["scratch16"],
                        "scratch16_base": base.DATA_ROC["CCNN-BiMamba"]["scratch16_base"]},
    "S4D-S4D":         {"source": base.DATA_ROC["S4D-S4D"]["scratch16_base"],         "zeroshot": 80.02,
                        "finetune": [84.9, 84.2, 80.5, 84.1, 84.32],
                        "scratch16": base.DATA_ROC["S4D-S4D"]["scratch16"],
                        "scratch16_base": base.DATA_ROC["S4D-S4D"]["scratch16_base"]},
    "S4D-BiMamba":     {"source": base.DATA_ROC["S4D-BiMamba"]["scratch16_base"],     "zeroshot": 82.57,
                        "finetune": [77.9, 86.9, 86.4, 85.4, 84.16],
                        "scratch16": base.DATA_ROC["S4D-BiMamba"]["scratch16"],
                        "scratch16_base": base.DATA_ROC["S4D-BiMamba"]["scratch16_base"]},
    "BiMamba-BiMamba": {"source": base.DATA_ROC["BiMamba-BiMamba"]["scratch16_base"], "zeroshot": 68.93,
                        "finetune": [83.5, 86.6, 88.1, 88.6, 88.42],
                        "scratch16": base.DATA_ROC["BiMamba-BiMamba"]["scratch16"],
                        "scratch16_base": base.DATA_ROC["BiMamba-BiMamba"]["scratch16_base"]},
}

DATA_PR = {
    "CCNN-CCNN":       {"source": base.DATA_PR["CCNN-CCNN"]["scratch16_base"],       "zeroshot": 29.02,
                        "finetune": [28.0, 27.7, 28.8, 28.7, 29.7],
                        "scratch16": base.DATA_PR["CCNN-CCNN"]["scratch16"],
                        "scratch16_base": base.DATA_PR["CCNN-CCNN"]["scratch16_base"]},
    "CCNN-BiMamba":    {"source": base.DATA_PR["CCNN-BiMamba"]["scratch16_base"],    "zeroshot": 29.56,
                        "finetune": [28.2, 28.0, 28.7, 29.2, 29.2],
                        "scratch16": base.DATA_PR["CCNN-BiMamba"]["scratch16"],
                        "scratch16_base": base.DATA_PR["CCNN-BiMamba"]["scratch16_base"]},
    "S4D-S4D":         {"source": base.DATA_PR["S4D-S4D"]["scratch16_base"],         "zeroshot": 21.40,
                        "finetune": [28.5, 28.8, 22.8, 27.4, 27.09],
                        "scratch16": base.DATA_PR["S4D-S4D"]["scratch16"],
                        "scratch16_base": base.DATA_PR["S4D-S4D"]["scratch16_base"]},
    "S4D-BiMamba":     {"source": base.DATA_PR["S4D-BiMamba"]["scratch16_base"],     "zeroshot": 24.31,
                        "finetune": [20.8, 30.6, 30.6, 29.1, 27.36],
                        "scratch16": base.DATA_PR["S4D-BiMamba"]["scratch16"],
                        "scratch16_base": base.DATA_PR["S4D-BiMamba"]["scratch16_base"]},
    "BiMamba-BiMamba": {"source": base.DATA_PR["BiMamba-BiMamba"]["scratch16_base"], "zeroshot": 11.86,
                        "finetune": [25.6, 31.0, 35.1, 34.6, 34.62],
                        "scratch16": base.DATA_PR["BiMamba-BiMamba"]["scratch16"],
                        "scratch16_base": base.DATA_PR["BiMamba-BiMamba"]["scratch16_base"]},
}

METRICS = {
    "4khz_roc_auc": ("ROC-AUC", DATA_ROC),
    "4khz_pr_auc":  ("PR-AUC", DATA_PR),
}


def main():
    base.configure_style()
    base.HIGHLIGHTS = []
    for metric_key, (label, data) in METRICS.items():
        base.make_bar_figure(metric_key, label, data)


if __name__ == "__main__":
    main()
