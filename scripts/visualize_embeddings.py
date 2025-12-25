# visualize_embeddings.py
import torch
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
from utils.data_loader import load_cora

# Load embeddings and labels
emb = torch.load("results/embeddings.pt").cpu().numpy()
data, dataset = load_cora()
labels = data.y.cpu().numpy()

# Reduce to 2D
tsne = TSNE(n_components=2, random_state=42)
emb_2d = tsne.fit_transform(emb)

# Plot
plt.figure(figsize=(8, 6))
scatter = plt.scatter(emb_2d[:,0], emb_2d[:,1], c=labels, cmap='tab10', s=30)
plt.legend(*scatter.legend_elements(), title="Classes")
plt.title("GCN Node Embeddings (TSNE)")
plt.show()
