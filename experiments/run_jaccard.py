# run_jaccard.py
from utils.data_loader import load_cora
from utils.save_results import append_results
from utils.sparsity import make_sparse
from torch_geometric.utils import to_networkx, negative_sampling
from networkx.algorithms.link_prediction import jaccard_coefficient
from utils.metrics import evaluate_scores

data, _ = load_cora()
sparse = make_sparse(data, remove_ratio=0.6)  # Apply 60% sparsity

G = to_networkx(sparse, to_undirected=True)
pos_edges = sparse.test_pos_edge_index.t().tolist()
neg_edges = negative_sampling(
    sparse.edge_index, sparse.num_nodes, num_neg_samples=len(pos_edges)
).t().tolist()

pos_scores = []
for u, v in pos_edges:
    try:
        s = list(jaccard_coefficient(G, [(u,v)]))[0][2]
    except:
        s = 0
    pos_scores.append(s)

neg_scores = []
for u, v in neg_edges:
    try:
        s = list(jaccard_coefficient(G, [(u,v)]))[0][2]
    except:
        s = 0
    neg_scores.append(s)

import torch
auc, ap = evaluate_scores(torch.tensor(pos_scores), torch.tensor(neg_scores))
print("Jaccard AUC:", auc, "AP:", ap)

append_results(
    method="Jaccard",
    epoch=None,
    auc=auc,
    ap=ap,
    notes="Jaccard coefficient on sparse Cora"
)