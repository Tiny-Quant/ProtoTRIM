import torch

from prototrim2.similarity.base import ComparisonView
from prototrim2.similarity.embedding import task_readout


def test_graph_readout():
    view = ComparisonView(
        node_embeddings=torch.tensor([
            [[1.0, 0.0],
             [0.0, 2.0]]
        ]),
        node_validity=torch.tensor([[True, True]]),
        node_mass=torch.tensor([[2.0, 3.0]]),
    )

    result = task_readout(view, task="graph_classification")

    expected = torch.tensor([[2.0, 6.0]])

    torch.testing.assert_close(result, expected)
