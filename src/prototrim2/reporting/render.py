"""Bundle-only deterministic ProtoTRIM2 explanation figures."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import networkx as nx  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import to_rgba  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from .bundle import load_example_bundle
from .palette import (
    BASE_EDGE,
    BASE_NODE,
    GT_COLOR,
    GT_EDGE_WIDTH,
    HARD_COLOR,
    HARD_EDGE_WIDTH,
    MUTAG_ATOM_COLORS,
    MUTAG_ATOM_NAMES,
    TARGET_COLOR,
    Z_ATOM_LABEL,
    Z_BACKGROUND_EDGE,
    Z_GT_EDGE,
    Z_GT_NODE_RING,
    Z_HARD_EDGE,
    Z_HARD_NODE_RING,
    Z_NODE,
    Z_TARGET_ONLY_HALO,
    Z_TARGET_RING,
    class_color,
)


def canonical_undirected_edges(edge_index: np.ndarray) -> list[tuple[int, int]]:
    edges: set[tuple[int, int]] = set()
    for source, target in np.asarray(edge_index, dtype=np.int64).T.tolist():
        if int(source) != int(target):
            edges.add((min(int(source), int(target)), max(int(source), int(target))))
    return sorted(edges)


def soft_display_values(probabilities: np.ndarray, scale: str = "raw") -> np.ndarray:
    values = np.asarray(probabilities, dtype=float).reshape(-1)
    if scale == "raw":
        return values
    if scale != "rank":
        raise ValueError("soft scale must be 'raw' or 'rank'")
    if values.size <= 1:
        return np.ones(values.size, dtype=float)
    order = np.argsort(values, kind="stable")
    ranks = np.empty(values.size, dtype=float)
    sorted_values = values[order]
    start = 0
    while start < values.size:
        end = start
        while end + 1 < values.size and sorted_values[end + 1] == sorted_values[start]:
            end += 1
        ranks[order[start:end + 1]] = 0.5 * (start + end)
        start = end + 1
    return ranks / float(values.size - 1)


def _set_z(artist: Any, z: int) -> Any:
    """Force the draw order of a networkx artist.

    ``draw_networkx_edges`` does not accept ``zorder`` and returns either a
    ``LineCollection`` or a list of patches depending on the graph type, so the
    z-order has to be applied afterwards.  Relying on call order instead is
    what previously let the wide ground-truth stroke hide the hard-rationale
    overlay wherever the two agreed.
    """
    if artist is None:
        return artist
    if isinstance(artist, (list, tuple)):
        for item in artist:
            if hasattr(item, "set_zorder"):
                item.set_zorder(z)
        return artist
    if hasattr(artist, "set_zorder"):
        artist.set_zorder(z)
    return artist


def _layout_key(edge_index: np.ndarray, node_count: int) -> str:
    payload = f"{node_count}|{canonical_undirected_edges(edge_index)}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _node_colors(
    x: np.ndarray, arrays: dict[str, np.ndarray], prefix: str, dataset: str
) -> tuple[list[str], dict[int, str], bool]:
    """Node fill hue encodes ground-truth class membership.

    Priority: explicit per-node domain labels, then the MUTAG atom palette,
    then a neutral fill.  Soft participation is never allowed to change the
    hue; it only changes size and opacity.
    """
    domains = arrays.get(f"{prefix}_node_domain")
    if domains is not None:
        values = np.asarray(domains).reshape(-1).astype(int)
        return [class_color(int(value)) for value in values], {}, True
    colors: list[str] = []
    labels: dict[int, str] = {}
    for index, row in enumerate(x):
        if dataset == "mutag" and row.size == len(MUTAG_ATOM_NAMES) and float(np.max(row)) > 0:
            atom = int(np.argmax(row))
            colors.append(MUTAG_ATOM_COLORS[atom])
            labels[index] = MUTAG_ATOM_NAMES[atom]
        else:
            colors.append(BASE_NODE)
    return colors, labels, False


def rationale_caption(rationale: dict[str, Any] | None) -> str:
    """One-line, unambiguous description of the hard-rationale state."""
    if not rationale:
        return "hard rationale: unavailable (no status recorded)"
    status = rationale.get("status")
    hard = rationale.get("hard_edge_count")
    total = rationale.get("total_edge_count")
    overlap = rationale.get("hard_gt_overlap_count")
    gt = rationale.get("gt_edge_count")
    if status == "role_full":
        return "role: FULL (not masked in this state)"
    if status == "target_only":
        return "hard rationale: target-only (0 edges)"
    if status == "unavailable":
        return f"hard rationale: unavailable ({rationale.get('reason') or 'no reason'})"
    caption = f"hard rationale: {hard}/{total} edges"
    if overlap is not None and gt is not None:
        caption += f" ({overlap} of {gt} GT)"
    return caption


def _draw_panel(
    axis: Any,
    title: str,
    metadata: str,
    dataset: str,
    arrays: dict[str, np.ndarray],
    prefix: str,
    soft_scale: str,
    rationale: dict[str, Any] | None = None,
) -> bool:
    """Draw one role panel.  Returns True when a domain palette was used."""
    x = np.asarray(arrays[f"{prefix}_x"])
    edge_index = np.asarray(arrays[f"{prefix}_edge_index"], dtype=np.int64)
    node_scores = soft_display_values(arrays[f"{prefix}_implied_node_probs"], soft_scale)
    hard_nodes = np.asarray(arrays[f"{prefix}_hard_node_mask"], dtype=bool)
    hard_edges = np.asarray(arrays[f"{prefix}_hard_edge_mask"], dtype=bool)
    positions_array = np.asarray(arrays[f"{prefix}_layout"], dtype=float)
    positions = {index: tuple(value) for index, value in enumerate(positions_array)}
    graph = nx.Graph()
    graph.add_nodes_from(range(x.shape[0]))
    undirected = canonical_undirected_edges(edge_index)
    graph.add_edges_from(undirected)

    _set_z(
        nx.draw_networkx_edges(graph, positions, ax=axis, edgelist=undirected,
                               edge_color=BASE_EDGE, width=1.0, alpha=0.55),
        Z_BACKGROUND_EDGE,
    )

    # Ground truth first, hard rationale later and narrower, so an edge that is
    # both reads as an orange underline with a cyan dash on top.
    edge_truth = arrays.get(f"{prefix}_edge_truth")
    if edge_truth is not None:
        truth_edges = _unique_selected(edge_index, np.asarray(edge_truth, dtype=bool))
        if truth_edges:
            _set_z(
                nx.draw_networkx_edges(graph, positions, ax=axis, edgelist=truth_edges,
                                       edge_color=GT_COLOR, width=GT_EDGE_WIDTH),
                Z_GT_EDGE,
            )

    sizes = 180.0 + 420.0 * node_scores
    node_truth = arrays.get(f"{prefix}_node_truth")
    if node_truth is not None:
        truth_nodes = np.flatnonzero(np.asarray(node_truth, dtype=bool)).tolist()
        if truth_nodes:
            _set_z(
                nx.draw_networkx_nodes(graph, positions, ax=axis, nodelist=truth_nodes,
                                       node_size=sizes[np.asarray(truth_nodes)] + 60.0,
                                       node_color="none", edgecolors=GT_COLOR,
                                       linewidths=2.2),
                Z_GT_NODE_RING,
            )

    colors, labels, used_domain_palette = _node_colors(x, arrays, prefix, dataset)
    alpha = 0.4 + 0.6 * node_scores
    rgba = [to_rgba(color, float(value)) for color, value in zip(colors, alpha, strict=True)]
    _set_z(
        nx.draw_networkx_nodes(graph, positions, ax=axis, nodelist=list(range(x.shape[0])),
                               node_size=sizes, node_color=rgba, edgecolors="none"),
        Z_NODE,
    )
    hard_undirected = _unique_selected(edge_index, hard_edges)
    if hard_undirected:
        _set_z(
            nx.draw_networkx_edges(graph, positions, ax=axis, edgelist=hard_undirected,
                                   edge_color=HARD_COLOR, width=HARD_EDGE_WIDTH,
                                   style="dashed"),
            Z_HARD_EDGE,
        )
    hard_node_list = np.flatnonzero(hard_nodes).tolist()
    if hard_node_list:
        _set_z(
            nx.draw_networkx_nodes(graph, positions, ax=axis, nodelist=hard_node_list,
                                   node_size=sizes[hard_nodes] + 35.0, node_color="none",
                                   edgecolors=HARD_COLOR, linewidths=2.0),
            Z_HARD_NODE_RING,
        )

    target_index = arrays.get(f"{prefix}_target_node_index")
    node = None
    if target_index is not None and np.asarray(target_index).size:
        node = int(np.asarray(target_index).reshape(-1)[0])
        _set_z(
            nx.draw_networkx_nodes(graph, positions, ax=axis, nodelist=[node],
                                   node_size=float(sizes[node]) + 110.0, node_color="none",
                                   edgecolors=TARGET_COLOR, linewidths=2.6),
            Z_TARGET_RING,
        )

    # A valid target-only rationale has no edge to draw.  Rather than invent
    # one, mark the target with a secondary cyan halo so the panel is not
    # mistaken for missing data.
    status = (rationale or {}).get("status")
    if status == "target_only" and node is not None:
        for extra, width in ((150.0, 2.0), (210.0, 1.4)):
            halo = nx.draw_networkx_nodes(
                graph, positions, ax=axis, nodelist=[node],
                node_size=float(sizes[node]) + extra,
                node_color="none", edgecolors=HARD_COLOR, linewidths=width,
            )
            halo.set_linestyle("dashed")
            _set_z(halo, Z_TARGET_ONLY_HALO)

    # Atom identity is the final visual layer, above rationale and target rings.
    if labels:
        label_artists = nx.draw_networkx_labels(
            graph, positions, labels=labels, ax=axis, font_size=6
        )
        for label_artist in label_artists.values():
            label_artist.set_zorder(Z_ATOM_LABEL)

    caption = rationale_caption(rationale)
    axis.set_title(f"{title}\n{metadata}\n{caption}", fontsize=8, linespacing=1.35)
    axis.axis("off")
    return used_domain_palette


def _unique_selected(edge_index: np.ndarray, mask: np.ndarray) -> list[tuple[int, int]]:
    """Unique undirected edges selected by a per-arc boolean mask."""
    selected: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()
    for (source, target), flag in zip(edge_index.T.tolist(), mask.tolist(), strict=True):
        if not flag or int(source) == int(target):
            continue
        pair = (min(int(source), int(target)), max(int(source), int(target)))
        if pair not in seen:
            seen.add(pair)
            selected.append(pair)
    return sorted(selected)


def _parent_caption(
    info: dict[str, Any],
    parent: dict[str, Any] | None,
    class_names: Any = None,
) -> str:
    """Prototype panel subtitle: the REAL parent's identity and GT metadata."""
    lines = [
        f"{info.get('slot_id')} ({_class_label(class_names, int(info.get('class_index', -1)))})",
        f"parent {info.get('parent_graph_id')}",
    ]
    if parent:
        extras = []
        if parent.get("niche") is not None:
            extras.append(f"niche {parent['niche']}")
        if parent.get("orientation") is not None:
            extras.append(f"orient {parent['orientation']}")
        if parent.get("target_node_id") is not None:
            extras.append(f"node {parent['target_node_id']}")
        if extras:
            lines[-1] += " | " + " | ".join(extras)
    lines.append(
        f"sim {float(info.get('similarity', 0.0)):.3f} | "
        f"weight {float(info.get('weight', 0.0)):.3f} | "
        f"contrib {float(info.get('contribution', 0.0)):.3f}"
    )
    return "\n".join(lines)


def _class_label(class_names: Any, class_index: int) -> str:
    """Resolve an optional display name without changing numeric class IDs."""
    if isinstance(class_names, dict):
        name = class_names.get(str(class_index), class_names.get(class_index))
    elif isinstance(class_names, (list, tuple)) and 0 <= class_index < len(class_names):
        name = class_names[class_index]
    else:
        name = None
    return f"class{class_index} ({name})" if name is not None else f"class{class_index}"


def render_from_bundle(
    json_path: str | Path,
    npz_path: str | Path,
    out_path: str | Path,
    *,
    soft_scale: str = "raw",
) -> Path:
    meta, arrays = load_example_bundle(json_path, npz_path)
    if soft_scale not in {"raw", "rank"}:
        raise ValueError("soft scale must be 'raw' or 'rank'")
    figure, axes = plt.subplots(1, 3, figsize=(16.2, 6.2), constrained_layout=True)
    dataset = str(meta.get("dataset", "")).lower()
    roles_meta = meta.get("roles", {})
    truth_provenance = meta.get("truth_provenance") or {}
    planted_motif_truth = truth_provenance.get("edge") == "exact_planted_motif"
    probabilities = ", ".join(
        f"{_class_label(meta.get('class_names'), index)} {float(value):.3f}"
        for index, value in enumerate(meta.get("class_probabilities", []))
    )
    margin = meta.get("true_class_margin")
    unit = "target" if "instance_target_node_index" in arrays else "graph"
    header = (
        f"{dataset.upper()} | {unit} {meta.get('graph_id')}\n"
        f"true {_class_label(meta.get('class_names'), int(meta.get('true_label', -1)))} | "
        f"pred {_class_label(meta.get('class_names'), int(meta.get('predicted_label', -1)))} | "
        f"{'Correct' if meta.get('correct') else 'Incorrect'} | P[{probabilities}] | "
        f"margin {float(margin):.3f}"
    )
    figure.suptitle(header, fontsize=11)

    example_metadata = meta.get("example_metadata") or {}
    instance_subtitle = f"true class{meta.get('true_label')}"
    if example_metadata.get("niche"):
        instance_subtitle += (
            f" | niche {example_metadata['niche']}"
            f" | orientation {example_metadata.get('orientation', 'none')}"
        )
    used_domain_palette = _draw_panel(
        axes[0],
        "INPUT EGO GRAPH" if unit == "target" else "INPUT GRAPH",
        instance_subtitle, dataset, arrays, "instance", soft_scale,
        roles_meta.get("instance", {}).get("rationale"),
    )

    truth = meta.get("truth", {})
    with_truth = truth.get("instance", {}).get("status") == "available"
    for axis, prefix, title in (
        (axes[1], "winning", "WINNING PROTOTYPE"),
        (axes[2], "counterfactual", "COUNTERFACTUAL PROTOTYPE"),
    ):
        info = meta.get(prefix, {})
        if info.get("status") == "unavailable":
            axis.set_title(
                f"{title}\nunavailable: {info.get('reason', 'not available')}", fontsize=9
            )
            axis.axis("off")
            continue
        with_truth = with_truth or truth.get(prefix, {}).get("status") == "available"
        role_meta = roles_meta.get(prefix, {})
        used_domain_palette |= _draw_panel(
            axis,
            title,
            _parent_caption(info, role_meta.get("parent"), meta.get("class_names")),
            dataset, arrays, prefix, soft_scale, role_meta.get("rationale"),
        )

    handles = [
        Patch(facecolor=BASE_NODE, edgecolor="black", label="soft participation (size/opacity)"),
        Line2D(
            [0], [0], color=GT_COLOR, linewidth=3,
            label=("planted motif GT edge" if planted_motif_truth else "GT witness edge"),
        ),
        Line2D([0], [0], color=HARD_COLOR, linewidth=2, linestyle="--",
               label="hard rationale edge"),
    ]
    if planted_motif_truth:
        handles.extend(
            [
                Line2D(
                    [0], [0], marker="o", color="none", markerfacecolor="none",
                    markeredgecolor=GT_COLOR, markeredgewidth=2, markersize=9,
                    label="planted motif GT node",
                ),
                Line2D(
                    [0], [0], marker="o", color="none", markerfacecolor="none",
                    markeredgecolor=HARD_COLOR, markeredgewidth=2, markersize=9,
                    label="hard rationale node",
                ),
            ]
        )
    if not with_truth:
        handles.pop(1)
    if any(
        roles_meta.get(role, {}).get("rationale", {}).get("status") == "target_only"
        for role in ("instance", "winning", "counterfactual")
    ):
        handles.append(
            Line2D([0], [0], marker="o", color="none", markerfacecolor="none",
                   markeredgecolor=HARD_COLOR, markeredgewidth=2, markersize=11,
                   linestyle="--", label="target-only rationale (0 edges)")
        )
    if unit == "target":
        handles.append(
            Line2D([0], [0], marker="o", color="none", markerfacecolor="none",
                   markeredgecolor=TARGET_COLOR, markeredgewidth=2, markersize=9,
                   label="target node")
        )
    if used_domain_palette:
        count = len(meta.get("class_probabilities", [])) or 1
        handles.extend(
            Patch(facecolor=class_color(index), edgecolor="none", label=f"GT class{index}")
            for index in range(count)
        )
    figure.legend(
        handles=handles,
        loc="lower center",
        ncol=min(len(handles), 5),
        frameon=False,
        fontsize=8,
    )
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(target, dpi=160)
    plt.close(figure)
    return target
