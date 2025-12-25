import torch
from utils.data_loader import load_cora
from utils.sparsity import make_sparse  # ← ADD THIS
from models.gcn_encoder import GCNEncoder
from models.decoder import dot_decoder
from utils.metrics import evaluate_scores
from torch_geometric.utils import negative_sampling
import torch.nn as nn
from utils.save_results import append_results

# -------------------------
# Load data WITH SPARSITY
# -------------------------
data, dataset = load_cora()
sparsity_level = 0.6  # ← SET DESIRED SPARSITY (0.2, 0.6, 0.8)
data = make_sparse(data, remove_ratio=sparsity_level)  # ← APPLY SPARSITY

device = 'cuda' if torch.cuda.is_available() else 'cpu'

# -------------------------
# Initialize GCN model
# -------------------------
model = GCNEncoder(dataset.num_node_features, 64, 64).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
criterion = nn.BCEWithLogitsLoss()

x = data.x.to(device)
train_edges = data.train_pos_edge_index.to(device)  # ← NOW SPARSE edges

best_auc = 0
best_epoch = 0
best_ap = 0  # ← ADD to track best AP too

# -------------------------
# Training loop
# -------------------------
for epoch in range(200):
    model.train()
    optimizer.zero_grad()
    z = model(x, train_edges)

    # Positive edges (from SPARSE graph)
    pos = dot_decoder(z, train_edges)

    # Negative edges
    neg_edges = negative_sampling(
        edge_index=train_edges,  # ← Uses SPARSE edges
        num_nodes=data.num_nodes,
        num_neg_samples=train_edges.size(1)
    ).to(device)
    neg = dot_decoder(z, neg_edges)

    # Labels and scores
    labels = torch.cat([
        torch.ones(pos.size(0), device=device),
        torch.zeros(neg.size(0), device=device)
    ])
    scores = torch.cat([pos, neg])

    # Compute loss
    loss = criterion(scores, labels)
    loss.backward()
    optimizer.step()

    # Evaluation every 20 epochs
    if epoch % 20 == 0:
        model.eval()
        with torch.no_grad():
            z = model(x, train_edges)
            pos_test = dot_decoder(z, data.test_pos_edge_index.to(device))
            neg_test = dot_decoder(z, data.test_neg_edge_index.to(device))

            # Handle any potential NaN
            pos_test = torch.nan_to_num(pos_test, nan=0.0)
            neg_test = torch.nan_to_num(neg_test, nan=0.0)

            auc, ap = evaluate_scores(pos_test, neg_test)

        print(f"Epoch {epoch}: Loss={loss.item():.4f}, AUC={auc:.4f}, AP={ap:.4f}")

        # Track best model (FIXED: track both AUC and AP)
        if auc > best_auc:
            best_auc = auc
            best_ap = ap  # ← Save AP at same time
            best_epoch = epoch
            torch.save(z, f"results/embeddings.pt")

# -------------------------
# Final results
# -------------------------
print(f"\nBest Model (Sparsity={sparsity_level*100}%):")
print(f"Epoch {best_epoch}, AUC={best_auc:.4f}, AP={best_ap:.4f}")
print(f"Saved embeddings to results/embeddings.pt")

append_results(
    method="GCN",
    epoch=best_epoch,
    auc=best_auc,
    ap=best_ap,  # ← Use best_ap, not last ap
    notes=f"GCN on {sparsity_level*100:.0f}% sparse Cora"
)