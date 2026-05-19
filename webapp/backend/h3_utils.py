"""Small H3 helpers shared by web services."""

from __future__ import annotations

from typing import Iterable, List, Set

import h3


def h3_cell_boundary(cell: str) -> List[List[float]]:
    """Return a closed H3 cell boundary as [[lat, lon], ...]."""
    if not cell:
        return []

    try:
        if hasattr(h3, "cell_to_boundary"):
            boundary = h3.cell_to_boundary(cell)
        else:
            boundary = h3.h3_to_geo_boundary(cell)
    except Exception:
        return []

    coords = [[float(lat), float(lon)] for lat, lon in boundary]
    if coords and coords[0] != coords[-1]:
        coords.append(coords[0])
    return coords


def h3_cell_boundaries(cells: List[str]) -> List[List[List[float]]]:
    """Return boundaries for a list of H3 cells, preserving order."""
    return [h3_cell_boundary(cell) for cell in cells]


def _grid_path(start_cell: str, end_cell: str) -> List[str]:
    if not start_cell or not end_cell:
        return []
    if start_cell == end_cell:
        return [start_cell]

    try:
        if hasattr(h3, "grid_path_cells"):
            return list(h3.grid_path_cells(start_cell, end_cell))
        return list(h3.h3_line(start_cell, end_cell))
    except Exception:
        return [start_cell, end_cell]


def h3_path_cells(cells: Iterable[str], include_endpoints: bool = False) -> List[str]:
    """Return H3 cells traversed by consecutive sampled cells."""
    cell_list = [cell for cell in cells if cell]
    if len(cell_list) < 2:
        return []

    sampled: Set[str] = set(cell_list)
    traversed: List[str] = []
    seen: Set[str] = set()

    for start_cell, end_cell in zip(cell_list, cell_list[1:]):
        for cell in _grid_path(start_cell, end_cell):
            if not include_endpoints and cell in sampled:
                continue
            if cell in seen:
                continue
            traversed.append(cell)
            seen.add(cell)

    return traversed


def h3_path_boundaries(cells: List[str], include_endpoints: bool = False) -> List[List[List[float]]]:
    """Return boundaries for cells crossed between sampled H3 cells."""
    return h3_cell_boundaries(h3_path_cells(cells, include_endpoints=include_endpoints))
