# train_gcn.py
import torch
import numpy as np
import random
from utils.data_loader import load_cora
from models.gcn_encoder import GCNEncoder
from models.decoder import dot_decoder
from utils.metrics import evaluate_scores
from torch_geometric.utils import negative_sampling
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--hidden", type=int, default=64)
parser.add_argument("--dropout", type=float, default=0.5)
args = parser.parse_args()


# -------------------------
# Reproducibility
# -------------------------
torch.manual_seed(42)
np.random.seed(42)
random.seed(42)

# -------------------------
# Load data
# -------------------------
data, dataset = load_cora()
device = "cuda" if torch.cuda.is_available() else "cpu"

# -------------------------
# Build encoder
# -------------------------
model = GCNEncoder(
    dataset.num_node_features,
    args.hidden,
    args.hidden
).to(device)

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.01,
    weight_decay=1e-4
)
criterion = torch.nn.BCEWithLogitsLoss()

x = data.x.to(device)
train_edges = data.train_pos_edge_index.to(device)

# -------------------------
# Track results
# -------------------------
history = {"epoch": [], "loss": [], "auc": [], "ap": []}
best_auc = 0.0
best_state = None

# -------------------------
# Train
# -------------------------
for epoch in range(1, 201):
    model.train()
    optimizer.zero_grad()

    # forward
    z = model(x, train_edges)

    # positive edges
    pos = dot_decoder(z, train_edges)

    # negative edges
    neg_edges = negative_sampling(
        edge_index=train_edges,
        num_nodes=data.num_nodes,
        num_neg_samples=train_edges.size(1)
    ).to(device)
    neg = dot_decoder(z, neg_edges)

    # labels
    labels = torch.cat([
        torch.ones(pos.size(0), device=device),
        torch.zeros(neg.size(0), device=device)
    ])

    scores = torch.cat([pos, neg])
    loss = criterion(scores, labels)
    loss.backward()
    optimizer.step()

    # evaluate
    if epoch % 20 == 0:
        model.eval()
        with torch.no_grad():
            z = model(x, train_edges)
            pos_test = dot_decoder(z, data.test_pos_edge_index.to(device))
            neg_test = dot_decoder(z, data.test_neg_edge_index.to(device))
            auc, ap = evaluate_scores(pos_test, neg_test)

        # save history
        history["epoch"].append(epoch)
        history["loss"].append(float(loss))
        history["auc"].append(float(auc))
        history["ap"].append(float(ap))

        print(f"Epoch {epoch}: Loss={loss:.4f}  AUC={auc:.4f}  AP={ap:.4f}")

        # track best
        if auc > best_auc:
            best_auc = auc
            best_state = {
                "epoch": epoch,
                "state_dict": model.state_dict(),
                "auc": auc,
                "ap": ap
            }

# -------------------------
# Print best result
# -------------------------
print("\nBest Model:")
print(f"Epoch {best_state['epoch']}  AUC={best_state['auc']:.4f}  AP={best_state['ap']:.4f}")

# -------------------------
# Save embeddings for later
# -------------------------
model.load_state_dict(best_state["state_dict"])
model.eval()
with torch.no_grad():
    final_z = model(x, train_edges).cpu()

torch.save(final_z, "results/embeddings.pt")
print("Saved embeddings to results/embeddings.pt")
