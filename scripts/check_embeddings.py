# scrips/check_embeddings.py

import torch

emb = torch.load("results/embeddings.pt")
print("Embedding shape:", emb.shape)  # Should be [num_nodes, embedding_dim]
