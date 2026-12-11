"""Helpers for loading the bundled compressed 3-regular graph sets."""

from pathlib import Path


SHORTCODE_DIR = Path(__file__).resolve().parent / "graphs" / "shortcode"


def list_to_edges(graph_data, num_edges):
    edge_counts = {i: 3 for i in range(num_edges)}
    edge_list = []
    current_vertex = 1
    for edge in graph_data:
        if current_vertex < edge:
            # The -1 converts the source's one-based indexing to zero-based indexing.
            edge_list.append((current_vertex - 1, edge - 1))
            edge_counts[current_vertex] -= 1
            edge_counts[edge] -= 1
        while edge_counts[current_vertex] == 0:
            current_vertex += 1
    return edge_list


def return_uncompressed_graphs(filepath, num_qubits):
    """Decompress the graph sequence stored in a shortcode file."""
    num_edges = int(num_qubits / 2 * 3)

    with open(filepath, "rb") as file:
        input_bytes = file.read()

    graph_data = [int(value) for value in input_bytes]
    graphs = []
    first_graph = []
    processed_up_to = 0

    while processed_up_to < len(graph_data):
        identical_length = graph_data[processed_up_to]
        # One byte stores identical_length; the remaining bytes encode the new edges.
        next_chunk_length = 1 + num_edges - identical_length
        second_graph = (
            first_graph[:identical_length]
            + graph_data[processed_up_to + 1:processed_up_to + next_chunk_length]
        )

        processed_up_to += next_chunk_length
        first_graph = second_graph
        graphs.append(list_to_edges(second_graph, num_edges))

    return graphs


def load_shortcode_graphs(num_qubits):
    """Load and decompress the bundled 3-regular graphs for ``num_qubits``."""
    graph_file = SHORTCODE_DIR / f"{num_qubits:02d}_3_3.scd"
    if not graph_file.is_file():
        available_sizes = sorted(
            int(path.name.split("_", 1)[0])
            for path in SHORTCODE_DIR.glob("*_3_3.scd")
            if path.name.split("_", 1)[0].isdigit()
        )
        available = ", ".join(map(str, available_sizes)) or "none"
        raise FileNotFoundError(
            f"No bundled 3-regular graph file for {num_qubits} qubits. "
            f"Available sizes: {available}. Expected {graph_file.name}."
        )

    return return_uncompressed_graphs(graph_file, num_qubits)
