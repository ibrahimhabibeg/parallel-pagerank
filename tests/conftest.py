import numpy as np
import pytest
from scipy.sparse import csr_array


def make_graph(num_nodes: int, edges: list[tuple[int, int]]) -> csr_array:
    if not edges:
        return csr_array((num_nodes, num_nodes), dtype=np.float32)

    rows = [target for _, target in edges]
    cols = [source for source, _ in edges]
    weights = np.ones(len(edges), dtype=np.float32)
    return csr_array((weights, (rows, cols)), shape=(num_nodes, num_nodes))


@pytest.fixture
def cycle_graph() -> csr_array:
    return make_graph(4, [(0, 1), (1, 2), (2, 3), (3, 0)])


@pytest.fixture
def star_graph() -> csr_array:
    return make_graph(4, [(1, 0), (2, 0), (3, 0)])


@pytest.fixture
def deadend_graph() -> csr_array:
    return make_graph(4, [(0, 1), (1, 2)])


@pytest.fixture
def disconnected_graph() -> csr_array:
    return make_graph(4, [(0, 1), (1, 0), (2, 3), (3, 2)])


@pytest.fixture
def asymmetric_graph() -> csr_array:
    return make_graph(3, [(0, 1), (0, 2), (1, 2), (2, 0)])


@pytest.fixture
def random_graph() -> csr_array:
    rng = np.random.default_rng(42)
    adj = (rng.random((50, 50)) < 0.08).astype(np.float32)
    np.fill_diagonal(adj, 0.0)
    return csr_array(adj)
