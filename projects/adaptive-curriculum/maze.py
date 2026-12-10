"""Procedural navigation with independent task banks and a BFS oracle."""

from collections import deque
from dataclasses import dataclass
from hashlib import sha256
from random import Random

SIZE = 9
HORIZON = 40
DIFFICULTY = ((3, 5), (6, 8), (9, 11), (12, 16))
DIRECTIONS = ((0, -1), (1, 0), (0, 1), (-1, 0))
BARRIER_SHIFT = "barrier"


@dataclass(frozen=True)
class Action:
    destination: int
    tiles: tuple[int, ...]


@dataclass(frozen=True)
class Task:
    layout: tuple[bool, ...]  # True denotes a wall.
    start: int
    goal: int
    optimal_steps: int
    actions: tuple[tuple[Action, ...], ...]


def coordinates(cell: int) -> tuple[int, int]:
    return (cell % SIZE, cell // SIZE)


def blocked(layout: tuple[bool, ...], x: int, y: int) -> bool:
    return not (0 <= x < SIZE and 0 <= y < SIZE) or layout[y * SIZE + x]


def distances_to_goal(layout: tuple[bool, ...], goal: int) -> dict[int, int]:
    distances = {goal: 0}
    queue = deque([goal])
    while queue:
        cell = queue.popleft()
        x, y = coordinates(cell)
        for dx, dy in DIRECTIONS:
            if blocked(layout, x + dx, y + dy):
                continue
            neighbor = (y + dy) * SIZE + x + dx
            if neighbor not in distances:
                distances[neighbor] = distances[cell] + 1
                queue.append(neighbor)
    return distances


def sign(value: int) -> int:
    return (value > 0) - (value < 0)


def encode_actions(layout, goal, cell, tile_ids, extend_tiles):
    """Use only relative goal direction and local geometry; no BFS features."""
    if layout[cell]:
        return ()
    x, y = coordinates(cell)
    gx, gy = coordinates(goal)
    actions = []
    for dx, dy in DIRECTIONS:
        nx, ny = x + dx, y + dy
        if blocked(layout, nx, ny):
            continue
        # Use the action as the reference direction to share weights across rotations.
        rx, ry = -dy, dx
        forward = (gx - x) * dx + (gy - y) * dy
        lateral = (gx - x) * rx + (gy - y) * ry
        front2 = blocked(layout, x + 2 * dx, y + 2 * dy)
        left = blocked(layout, x - rx, y - ry)
        right = blocked(layout, x + rx, y + ry)
        rear = blocked(layout, x - dx, y - dy)
        left_next = blocked(layout, nx - rx, ny - ry)
        right_next = blocked(layout, nx + rx, ny + ry)
        goal_vector = (sign(forward), sign(lateral))
        close_goal = (gx == nx and gy == ny)
        tiles = (
            ("bias",),
            ("goal", *goal_vector),
            ("distance", *goal_vector, min(abs(forward), 3), min(abs(lateral), 3)),
            ("choice", *goal_vector, left, right, rear),
            ("lookahead", *goal_vector, front2, left_next, right_next),
            ("joint", *goal_vector, front2, left, right, rear, left_next, right_next),
            ("adjacent", close_goal),
        )
        if extend_tiles:
            indices = tuple(tile_ids.setdefault(tile, len(tile_ids)) for tile in tiles)
        else:
            indices = tuple(tile_ids[tile] for tile in tiles if tile in tile_ids)
        actions.append(Action(ny * SIZE + nx, indices))
    return tuple(actions)


def draw_layout(rng, geometry):
    if geometry != BARRIER_SHIFT:
        return tuple(rng.random() < 0.24 for _ in range(SIZE**2))
    # A wall with a narrow crossing changes connectivity without changing action dynamics.
    walls = [rng.random() < 0.12 for _ in range(SIZE**2)]
    barrier_column = rng.randint(2, SIZE - 3)
    gap = rng.randrange(1, SIZE - 1)
    for row in range(SIZE):
        walls[row * SIZE + barrier_column] = row != gap
    if rng.random() < 0.5:
        walls = [walls[y * SIZE + x] for x in range(SIZE) for y in range(SIZE)]
    return tuple(walls)


def build_bank(seed, tasks_per_bin, tile_ids, seen_layouts, geometry="random", *, extend_tiles=False):
    """Draw distinct reachable tasks from each shortest path distance band."""
    rng = Random(seed)
    buckets = [[] for _ in DIFFICULTY]
    for difficulty, (low, high) in enumerate(DIFFICULTY):
        attempts = 0
        while len(buckets[difficulty]) < tasks_per_bin:
            attempts += 1
            if attempts > 500 * tasks_per_bin:
                raise RuntimeError(f"could not fill difficulty bin {difficulty}")
            layout = draw_layout(rng, geometry)
            if layout in seen_layouts:
                continue
            free = [cell for cell, wall in enumerate(layout) if not wall]
            if not free:
                continue
            goal = rng.choice(free)
            distances = distances_to_goal(layout, goal)
            candidates = [cell for cell in free if low <= distances.get(cell, -1) <= high]
            if not candidates:
                continue
            start = rng.choice(candidates)
            seen_layouts.add(layout)
            actions = tuple(
                encode_actions(layout, goal, cell, tile_ids, extend_tiles)
                for cell in range(SIZE**2)
            )
            buckets[difficulty].append(Task(layout, start, goal, distances[start], actions))
    return tuple(tuple(bucket) for bucket in buckets)


def fingerprint(bank) -> str:
    digest = sha256()
    for bucket in bank:
        for task in bucket:
            digest.update(bytes(task.layout))
            digest.update(bytes((task.start, task.goal, task.optimal_steps)))
    return digest.hexdigest()
