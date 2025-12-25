# run_node2vec.py
import torch
from utils.data_loader import load_cora
from utils.save_results import append_results
from utils.sparsity import make_sparse
from torch_geometric.nn import Node2Vec
from utils.metrics import evaluate_scores

data, _ = load_cora()
data = make_sparse(data, remove_ratio=0.6)

device = 'cuda' if torch.cuda.is_available() else 'cpu'
model = Node2Vec(
    data.edge_index, embedding_dim=64,
    walk_length=20, context_size=10,
    walks_per_node=10
).to(device)

loader = model.loader(batch_size=256, shuffle=True)
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

for epoch in range(30):
    model.train()
    loss_total = 0
    for pos_rw, neg_rw in loader:
        optimizer.zero_grad()
        loss = model.loss(pos_rw.to(device), neg_rw.to(device))
        loss.backward()
        optimizer.step()
        loss_total += loss.item()
    print("Epoch:", epoch, "Loss:", loss_total)

emb = model().cpu().detach()

pos = (emb[data.test_pos_edge_index[0]] * emb[data.test_pos_edge_index[1]]).sum(dim=1)
neg = (emb[data.test_neg_edge_index[0]] * emb[data.test_neg_edge_index[1]]).sum(dim=1)

auc, ap = evaluate_scores(pos, neg)
print("Node2Vec:", auc, ap)
# Save embeddings
torch.save(emb, "results/node2vec_embeddings.pt")

append_results(
    method="Node2Vec",
    epoch=None,  # Node2Vec is unsupervised, no epoch tracking
    auc=auc,
    ap=ap,
    notes="Node2Vec embeddings on sparse Cora"
)