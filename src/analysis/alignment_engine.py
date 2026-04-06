# src/analysis/alignment_engine.py
import numpy as np
from scipy.stats import spearmanr, pearsonr

class AlignmentEngine:
    """
    Measures how faithfully VLMs replicate human perception 
    of motion quality.
    """
    def __init__(self):
        self.results = {}

    def compute_alignment(self, vlm_scores, human_scores):
        # Spearman is crucial here as we care about the RANKING of 
        # 'naturalness' more than the raw scalar value.
        rho, p_val = spearmanr(vlm_scores, human_scores)
        pearson, _ = pearsonr(vlm_scores, human_scores)
        
        self.results = {
            "spearman_rho": rho,
            "pearson_r": pearson,
            "significance": p_val < 0.05
        }
        return self.results

    def report(self):
        print(f"--- VLM-Human Alignment Report ---")
        print(f"Rank Correlation (Spearman): {self.results.get('spearman_rho'):.4f}")
        print(f"Linear Correlation (Pearson): {self.results.get('pearson_r'):.4f}")