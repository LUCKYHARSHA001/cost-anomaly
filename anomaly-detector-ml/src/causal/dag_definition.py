"""Assumed backdoor DAG for recent-commit exposure and burn-rate change.

The package uses the canonical ``causal`` name for cause-and-effect analysis.
ALB load must be measured before treatment, not downstream of the commit.
Time of day is encoded cyclically to avoid a discontinuity at midnight.
"""

import networkx as nx


TREATMENT = "recent_commit"
OUTCOME = "delta_burn_rate"
CONFOUNDERS = ("alb_request_count", "time_of_day_sin", "time_of_day_cos")


def build_causal_graph():
    """Return a fresh DAG: T -> Y and each Z -> T, Z -> Y.

    These edges are domain assumptions, not relationships learned from data.
    Identification requires no unmeasured common causes, no interference,
    consistency, and adequate treatment/control overlap.
    """
    graph = nx.DiGraph()
    graph.add_edge(TREATMENT, OUTCOME)
    for confounder in CONFOUNDERS:
        graph.add_edge(confounder, TREATMENT)
        graph.add_edge(confounder, OUTCOME)
    return graph


def causal_graph_string():
    """Serialize fixed, internal node names as DOT without Graphviz/pydot."""
    edges = build_causal_graph().edges()
    return "digraph { " + " ".join(f"{a} -> {b};" for a, b in edges) + " }"
