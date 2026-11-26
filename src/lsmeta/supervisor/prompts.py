"""The system and user messages of the Figure 3 graph-profile supervisor."""
from __future__ import annotations

import hashlib
import math

from .types import ClusterProfile


PROMPT_VERSION = "fig3-phrase-v1"
SYSTEM_MESSAGE = "You are a graph network analyst. Be concise."


def build_role_prompt(profile: ClusterProfile) -> str:
    user_mean = profile.baselines["user_degree_mean"]
    item_mean = profile.baselines["item_degree_mean"]
    if not all(math.isfinite(value) and value > 0 for value in (user_mean, item_mean)):
        raise ValueError("The training graph must have positive finite mean degrees")

    # Both sides have the same edge count. Their harmonic mean is 2E / (U + I).
    graph_mean = 2 / (1 / user_mean + 1 / item_mean)
    degree = profile.user_degree
    rank = profile.pagerank
    closure = profile.projection_clustering
    neighbor = profile.neighbor_item_degree
    if not all(math.isfinite(value) and value >= 0 for value in (degree, rank, closure, neighbor)):
        raise ValueError("Invalid structural profile")

    return (
        "Role: Social Network Analyst.\nTask: Profile a user cluster based on graph metrics.\n\nData:\n"
        f"- Activity Level (Avg Degree): {degree:.1f} (Global Avg: {graph_mean:.1f}). "
        f"This is {degree / (graph_mean + 1e-5):.1f}x average.\n"
        f"- Influence (PageRank): {rank:.5f}.\n"
        f"- Cohesiveness (Clustering Coeff): {closure:.3f} ({'High' if closure > 0.1 else 'Low'}).\n"
        f"- Connection Pattern: They tend to interact with {'Popular' if neighbor > graph_mean else 'Niche'} "
        f"(Avg Neighbor Degree: {neighbor:.1f}).\n\n"
        "Analysis Guidelines:\n- High Degree + Low Clustering -> 'Bridge Connectors' or 'Spammers'.\n"
        "- High Degree + High Clustering -> 'Core Community Leaders'.\n"
        "- Low Degree + Interact with Popular -> 'Mainstream Followers'.\n"
        "- Low Degree + Interact with Niche -> 'Niche Explorers'.\n\nOutput:\n"
        "Provide a strictly 3-5 word semantic label that captures the behavioral persona of this group.\n"
        "Format: Just the phrase, nothing else."
    )


def prompt_hash(prompt: str) -> str:
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()
