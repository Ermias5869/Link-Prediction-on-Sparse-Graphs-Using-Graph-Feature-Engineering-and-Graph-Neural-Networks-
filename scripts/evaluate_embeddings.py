# evaluate_embeddings.py
import torch
from utils.metrics import evaluate_scores
from models.decoder import dot_decoder
from utils.data_loader import load_cora

# Load data
data, dataset = load_cora()
device = 'cuda' if torch.cuda.is_available() else 'cpu'

# Load saved embeddings
emb = torch.load("results/embeddings.pt").to(device)

# Decode positive and negative test edges
pos_test = dot_decoder(emb, data.test_pos_edge_index.to(device))
neg_test = dot_decoder(emb, data.test_neg_edge_index.to(device))

# Evaluate
auc, ap = evaluate_scores(pos_test, neg_test)
print("Test AUC:", auc)
print("Test AP:", ap)
