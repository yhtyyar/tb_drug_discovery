"""Graph Neural Network modules for molecular property prediction.

This package provides:
- Molecular graph featurization (SMILES → PyTorch Geometric Data)
- GNN architectures (GCN, GAT, MPNN, AttentiveFP)
- Graph Transformer architectures (GraphGPS)
- Training and evaluation pipelines
- Ensemble models combining QSAR + GNN

Classes:
    MolecularGraphFeaturizer: Convert molecules to graphs
    GCNModel: Graph Convolutional Network
    GATModel: Graph Attention Network
    MPNNModel: Message Passing Neural Network
    AttentiveFPModel: Attentive Fingerprint model
    GraphGPS: Graph Transformer architecture
    GNNTrainer: Training pipeline
    EnsembleModel: QSAR + GNN ensemble
"""

from src.gnn.ensemble import EnsembleModel
from src.gnn.featurizer import MolecularGraphFeaturizer, MoleculeDataset
from src.gnn.models import AttentiveFPModel, GATModel, GCNModel, MPNNModel, create_model
from src.gnn.trainer import EarlyStopping, GNNTrainer

# Graph Transformer (may not be available without PyG)
try:
    from src.gnn.graph_transformer import (
        GraphGPS,
        LightGraphTransformer,
        create_graph_transformer,
    )

    HAS_GRAPH_TRANSFORMER = True
except ImportError:
    HAS_GRAPH_TRANSFORMER = False

__all__ = [
    "AttentiveFPModel",
    "EarlyStopping",
    "EnsembleModel",
    "GATModel",
    "GCNModel",
    "GNNTrainer",
    "MPNNModel",
    "MolecularGraphFeaturizer",
    "MoleculeDataset",
    "create_model",
]

if HAS_GRAPH_TRANSFORMER:
    __all__.extend(
        [
            "GraphGPS",
            "LightGraphTransformer",
            "create_graph_transformer",
        ]
    )
