from torch_geometric.datasets import Planetoid
from torch_geometric.utils import train_test_split_edges

def load_cora():
    dataset = Planetoid(root='data/Cora', name='Cora')
    data = dataset[0]
    data = train_test_split_edges(data)
    return data, dataset
