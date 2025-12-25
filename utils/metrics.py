from sklearn.metrics import roc_auc_score, average_precision_score
import torch
import numpy as np

def evaluate_scores(pos_scores, neg_scores):
    # Combine scores and labels
    scores = torch.cat([pos_scores, neg_scores]).cpu().numpy()
    labels = torch.cat([torch.ones(pos_scores.size(0)), 
                       torch.zeros(neg_scores.size(0))]).cpu().numpy()
    
    # Check for NaN and replace with mean or remove
    if np.isnan(scores).any():
        print(f"Warning: {np.isnan(scores).sum()} NaN values found in scores")
        # Option 1: Replace NaN with mean
        scores = np.nan_to_num(scores, nan=np.nanmean(scores))
        # Option 2: Remove NaN values (also remove corresponding labels)
        # mask = ~np.isnan(scores)
        # scores = scores[mask]
        # labels = labels[mask]
    
    # Calculate metrics
    auc = roc_auc_score(labels, scores)
    ap = average_precision_score(labels, scores)
    
    return auc, ap