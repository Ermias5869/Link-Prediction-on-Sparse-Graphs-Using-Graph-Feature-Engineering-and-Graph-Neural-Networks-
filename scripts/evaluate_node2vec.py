# evaluate_node2vec.py
import torch
from utils.data_loader import load_cora
from utils.metrics import evaluate_scores

# Load data
data, dataset = load_cora()
device = 'cuda' if torch.cuda.is_available() else 'cpu'

# Load Node2Vec embeddings
emb = torch.load("results/node2vec_embeddings.pt").to(device)

# Compute scores for test edges
pos_test = (emb[data.test_pos_edge_index[0]] * emb[data.test_pos_edge_index[1]]).sum(dim=1)
neg_test = (emb[data.test_neg_edge_index[0]] * emb[data.test_neg_edge_index[1]]).sum(dim=1)

# Evaluate
auc, ap = evaluate_scores(pos_test, neg_test)
print("Node2Vec AUC:", auc, "AP:", ap)
