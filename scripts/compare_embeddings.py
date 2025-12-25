# scripts/compare_embeddings_correct.py
import torch
from utils.data_loader import load_cora
from utils.metrics import evaluate_scores
from utils.sparsity import make_sparse # NEED NEW FUNCTION!

# Device
device = 'cuda' if torch.cuda.is_available() else 'cpu'

# Load dataset and apply sparsity CORRECTLY
data, _ = load_cora()
data_sparse = make_sparse(data, remove_ratio=0.6)  # Use corrected function
data_sparse = data_sparse.to(device)

# Load embeddings (trained on sparse graph)
gcn_emb = torch.load("results/embeddings.pt").to(device)  # Note filename
node2vec_emb = torch.load("results/node2vec_embeddings.pt").to(device)

# CRITICAL: Test on SPARSE data's test edges
pos_test = data_sparse.test_pos_edge_index
neg_test = data_sparse.test_neg_edge_index

# Evaluate GCN
auc_gcn, ap_gcn = evaluate_scores(
    (gcn_emb[pos_test[0]] * gcn_emb[pos_test[1]]).sum(dim=1),  # No sigmoid needed
    (gcn_emb[neg_test[0]] * gcn_emb[neg_test[1]]).sum(dim=1)
)

# Evaluate Node2Vec
auc_node2vec, ap_node2vec = evaluate_scores(
    (node2vec_emb[pos_test[0]] * node2vec_emb[pos_test[1]]).sum(dim=1),
    (node2vec_emb[neg_test[0]] * node2vec_emb[neg_test[1]]).sum(dim=1)
)

# Print results
print(f"Sparsity Level: 60% (only {data_sparse.train_pos_edge_index.size(1)} training edges)")
print("GCN -> AUC: {:.4f}, AP: {:.4f}".format(auc_gcn, ap_gcn))
print("Node2Vec -> AUC: {:.4f}, AP: {:.4f}".format(auc_node2vec, ap_node2vec))
print(f"GCN improvement: +{(auc_gcn - auc_node2vec)*100:.1f}% AUC")