import numpy as np
import pytest
from scipy.sparse import csr_array

from pagerank import create_markov_matrix


@pytest.mark.parametrize(
    "graph_fixture",
    [
        "cycle_graph",
        "star_graph",
        "deadend_graph",
        "disconnected_graph",
        "asymmetric_graph",
    ],
)
def test_create_markov_matrix_properties(graph_fixture, request):
    graph = request.getfixturevalue(graph_fixture)
    markov = create_markov_matrix(graph)

    assert isinstance(markov, csr_array)
    assert markov.shape == graph.shape
    assert np.all(np.isfinite(markov.data))

    original_col_sums = np.asarray(graph.sum(axis=0)).ravel()
    markov_col_sums = np.asarray(markov.sum(axis=0)).ravel()

    non_deadend_cols = original_col_sums > 0
    deadend_cols = original_col_sums == 0

    assert np.allclose(markov_col_sums[non_deadend_cols], 1.0)
    assert np.allclose(markov_col_sums[deadend_cols], 0.0)
