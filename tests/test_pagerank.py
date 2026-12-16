from queue import Queue

import numpy as np
import pytest
from scipy.sparse import csr_array

from pagerank import (
    create_markov_matrix,
    pagerank,
    pagerank_sequential,
    pagerank_sequential_step,
    pagerank_worker,
)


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


def test_create_markov_matrix_empty_graph():
    empty_graph = csr_array((4, 4), dtype=np.float32)
    markov = create_markov_matrix(empty_graph)

    assert isinstance(markov, csr_array)
    assert markov.shape == (4, 4)
    assert np.all(markov.toarray() == 0.0)


@pytest.mark.parametrize("alpha", [0.0, 0.5, 0.85, 1.0])
def test_sequential_step_matches_formula(asymmetric_graph, alpha):
    markov = create_markov_matrix(asymmetric_graph)
    v = np.array([0.5, 0.3, 0.2])

    result = pagerank_sequential_step(markov, v, alpha)
    expected = alpha * (markov @ v) + (1 - alpha) / markov.shape[0]

    assert np.allclose(result, expected)


@pytest.mark.parametrize(("start_row", "end_row"), [(0, 2), (2, 4), (2, 2)])
def test_pagerank_worker_row_slices_and_shutdown(star_graph, start_row, end_row):
    markov = create_markov_matrix(star_graph)
    v = np.array([0.4, 0.3, 0.2, 0.1])
    alpha = 0.85

    input_queue = Queue()
    output_queue = Queue()
    input_queue.put(v)
    input_queue.put(None)

    pagerank_worker(
        markov[start_row:end_row],
        alpha,
        start_row,
        end_row,
        input_queue,
        output_queue,
    )

    worker_v, out_start, out_end = output_queue.get_nowait()
    expected = pagerank_sequential_step(markov, v, alpha)[start_row:end_row]

    assert (out_start, out_end) == (start_row, end_row)
    assert np.allclose(worker_v, expected)
    assert output_queue.empty()


def test_pagerank_worker_immediate_shutdown(star_graph):
    markov = create_markov_matrix(star_graph)
    input_queue = Queue()
    output_queue = Queue()
    input_queue.put(None)

    pagerank_worker(markov, 0.85, 0, markov.shape[0], input_queue, output_queue)

    assert output_queue.empty()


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
@pytest.mark.parametrize("alpha", [0.1, 0.5, 0.85, 0.99])
def test_sequential_probability_distribution(graph_fixture, alpha, request):
    graph = request.getfixturevalue(graph_fixture)
    ranks = pagerank_sequential(graph, alpha=alpha)

    assert ranks.shape == (graph.shape[0],)
    assert np.all(ranks > 0)
    assert np.isclose(ranks.sum(), 1.0)


def test_sequential_zero_alpha_is_uniform(deadend_graph):
    ranks = pagerank_sequential(deadend_graph, alpha=0.0)
    expected = np.full(deadend_graph.shape[0], 1.0 / deadend_graph.shape[0])

    assert np.allclose(ranks, expected)


@pytest.mark.parametrize(
    "graph_fixture",
    [
        "cycle_graph",
        "star_graph",
        "deadend_graph",
        "asymmetric_graph",
    ],
)
@pytest.mark.parametrize("number_of_workers", [1, 2, 3, 4, 6])
def test_parallel_matches_sequential_across_worker_counts(
    graph_fixture, number_of_workers, request
):
    graph = request.getfixturevalue(graph_fixture)

    parallel_ranks = pagerank(graph, number_of_workers=number_of_workers)
    sequential_ranks = pagerank_sequential(graph)

    assert np.allclose(parallel_ranks, sequential_ranks, atol=1e-7)


@pytest.mark.parametrize("alpha", [0.1, 0.5, 0.85, 0.99])
def test_parallel_matches_sequential_across_alphas(deadend_graph, alpha):
    parallel_ranks = pagerank(deadend_graph, alpha=alpha, number_of_workers=2)
    sequential_ranks = pagerank_sequential(deadend_graph, alpha=alpha)

    assert np.allclose(parallel_ranks, sequential_ranks, atol=1e-7)
