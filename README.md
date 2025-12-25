📊 Link Prediction on Sparse Graphs using GCNs

This repository presents a systematic experimental study of link prediction under graph sparsity, comparing traditional similarity-based and embedding-based methods against Graph Convolutional Networks (GCNs).

Experiments are conducted on the Cora citation network, where increasing levels of edge sparsity are introduced to analyze robustness and performance degradation.

📌 Project Objectives

Evaluate how graph sparsity affects link prediction performance

Compare Jaccard, Node2Vec, and GCN methods

Quantify performance degradation as edges are removed

Determine whether the additional complexity of GCNs is justified
justified

🧠 Methods Compared
Method Category Description

Jaccard Coefficient Heuristic Measures neighborhood overlap

Node2Vec Embedding-based Random-walk-based node embeddings

GCN Deep Learning Learns representations using node features and graph structure
📂 Dataset: Cora Citation Network

Nodes: 2,708 scientific papers

Edges: 5,429 citation links

Features: 1,433 bag-of-words features per node

Classes: 7 research topics

Preprocessing Steps

Convert graph to undirected

Remove self-loops

Split edges:

85% training

5% validation

10% testing

Apply sparsity only to training edges (prevents data leakage)

🧪 Sparsity Design

Edge removal is applied at four levels:

20% sparsity (80% edges remain)

40% sparsity

60% sparsity

80% sparsity (extreme sparsity)

Sparsity is applied randomly using the following function:
def make_sparse(data, remove_ratio):
edge_index = data.train_pos_edge_index
num_edges = edge_index.size(1)
keep = int(num_edges \* (1 - remove_ratio))
perm = torch.randperm(num_edges)
new_edge_index = edge_index[:, perm[:keep]]
data.train_pos_edge_index = new_edge_index
data.edge_index = to_undirected(new_edge_index)
return data
📐 Evaluation Metrics

AUC (Area Under ROC Curve)
Measures overall ranking quality

Range: 0.5 (random) → 1.0 (perfect)

AP (Average Precision)
Focuses on top-ranked predictions

Especially important for imbalanced data

🏗️ GCN Architecture

2-layer Graph Convolutional Network

Hidden dimension: 64

Dropout: 0.5

Dot-product decoder for link prediction

Binary Cross-Entropy loss

Negative sampling ratio: 1.0

Optimizer: Adam

📊 Key Experimental Results
Performance Summary (AUC)
Sparsity Jaccard Node2Vec GCN
20% 0.6899 0.8301 0.9138
40% 0.6631 0.8249 0.9069
60% 0.6149 0.7193 0.8543
80% 0.5455 0.5800 0.7659
Key Observations

GCN consistently outperforms all baselines

Performance gap increases with sparsity

Jaccard approaches random performance at high sparsity

Node2Vec degrades sharply beyond 60% sparsity

📉 Robustness to Sparsity (20% → 80%)
Method Total AUC Drop
GCN −16.18%
Node2Vec −30.13%
Jaccard −20.93%

➡️ GCN is the most robust method under missing edges

⏱️ Computational Cost
Method Training Time GPU Required
Jaccard < 1 second ❌
Node2Vec ~2.3 minutes ❌
GCN ~4.8 minutes ✅

📁 Repository Structure
project/
├── experiments/ # Main experiment scripts
├── models/ # Model architectures
├── utils/ # Utility functions
├── scripts/ # Analysis & plotting
├── results/ # Generated outputs
├── docs/ # Documentation
├── requirements.txt
└── README.md
⚙️ Installation
git clone https://github.com/your-username/your-repo-name.git
cd your-repo-name
pip install -r requirements.txt

🚀 Running Experiments
python experiments/run_jaccard.py
python experiments/run_node2vec.py
python experiments/run_gcn.py
Limitations

Evaluated only on the Cora dataset

Static graph setting (no temporal dynamics)

Homogeneous graph assumption

Scalability beyond medium-sized graphs not tested

🔮 Future Work

Test on Citeseer, PubMed, and social networks

Compare with GAT, GraphSAGE, DeepWalk

Extend to dynamic and heterogeneous graphs

Improve scalability via mini-batch training

📚 References

Kipf & Welling (2017). Graph Convolutional Networks

Grover & Leskovec (2016). Node2Vec

Liben-Nowell & Kleinberg (2007). Link Prediction in Networks

✅ Final Takeaway

For link prediction on sparse graphs (≥40% missing edges), GCNs provide significantly superior and statistically robust performance, justifying their additional computational cost.
