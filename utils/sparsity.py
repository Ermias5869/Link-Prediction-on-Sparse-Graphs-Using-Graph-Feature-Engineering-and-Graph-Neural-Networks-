import torch
from torch_geometric.utils import to_undirected

def make_sparse(data, remove_ratio):
    edge_index = data.train_pos_edge_index
    num_edges = edge_index.size(1)
    keep = int(num_edges * (1 - remove_ratio))
    perm = torch.randperm(num_edges)
    new_edge_index = edge_index[:, perm[:keep]]
    data.train_pos_edge_index = new_edge_index
    data.edge_index = to_undirected(new_edge_index)
    return data
