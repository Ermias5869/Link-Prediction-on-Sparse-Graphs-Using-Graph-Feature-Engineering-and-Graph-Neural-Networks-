# use_embeddings.py
import torch
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.cluster import KMeans
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
from utils.data_loader import load_cora
from sklearn.metrics.pairwise import cosine_similarity

# -------------------------
# Settings
# -------------------------
embedding_file = "results/embeddings.pt"
use_tsne = True
num_clusters = 7  # For Cora

# -------------------------
# Load embeddings
# -------------------------
embeddings = torch.load(embedding_file)
print("Loaded embeddings:", embeddings.shape)

# Load node labels for classification
_, dataset = load_cora()
labels = dataset.data.y.numpy()

# -------------------------
# 1. Node Classification
# -------------------------
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(
    embeddings.detach().cpu().numpy(), labels, test_size=0.3, random_state=42
)


clf = LogisticRegression(max_iter=1000)
clf.fit(X_train, y_train)
y_pred = clf.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"Node Classification Accuracy: {acc:.4f}")

# -------------------------
# 2. Clustering
# -------------------------
kmeans = KMeans(n_clusters=num_clusters, random_state=42)
clusters = kmeans.fit_predict(embeddings.detach().cpu().numpy())
print(f"Cluster assignments (first 10 nodes): {clusters[:10]}")

# -------------------------
# 3. Link Prediction (example)
# -------------------------

similarity = cosine_similarity(embeddings.detach().cpu().numpy())

node_a, node_b = 0, 1
score = similarity[node_a, node_b]
print(f"Predicted link score between node {node_a} and {node_b}: {score:.4f}")

# -------------------------
# 4. Visualization (optional)
# -------------------------
if use_tsne:
    tsne = TSNE(n_components=2, random_state=42)
    emb_2d = tsne.fit_transform(embeddings.detach().cpu().numpy())
    plt.figure(figsize=(8,6))
    plt.scatter(emb_2d[:, 0], emb_2d[:, 1], c=labels, cmap='tab10', s=20)
    plt.colorbar()
    plt.title("Node embeddings visualization (t-SNE)")
    plt.show()
