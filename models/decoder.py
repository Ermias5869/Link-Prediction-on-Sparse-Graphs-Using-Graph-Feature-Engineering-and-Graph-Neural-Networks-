import torch

def dot_decoder(z, edge_index):
    # z: node embeddings, edge_index: [2, num_edges]
    return (z[edge_index[0]] * z[edge_index[1]]).sum(dim=1)
