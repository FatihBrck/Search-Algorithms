#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Notlar:
- Grid içinde:
    # = duvar
    . = boş yol
    S = başlangıç
    G = hedef
- Heuristik: Manhattan uzaklığı
- Hareket maliyeti: 1

Bu sürümde EKSTRA:
- RBFS ve SMA* için Tkinter görsel arayüz (step-by-step izleme)
- CLI modu da duruyor (istersen --mode cli ile çalıştır)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Tuple, Optional, Dict, Iterable, Any
import argparse
import time
import math

# GUI
import tkinter as tk
from tkinter import ttk

State = Tuple[int, int]  # (row, col)

# -----------------------------
# Pac-Man Grid (örnek arama uzayı)
# -----------------------------
GRID: List[str] = [
    "####################",
    "#S.....#.......#...#",
    "#.###..#.#####.#.#.#",
    "#...#..#...#...#.#.#",
    "###.#.#####.#.###.G#",
    "#...#.......#.....##",
    "#.###########.###..#",
    "#.............#....#",
    "####################",
]

MOVE_DIRS = [
    ("U", (-1, 0)),
    ("D", (1, 0)),
    ("L", (0, -1)),
    ("R", (0, 1)),
]


def parse_grid(grid: List[str]) -> Tuple[State, State, List[List[str]]]:
    rows = len(grid)
    cols = len(grid[0])
    g2 = [list(r) for r in grid]
    start = goal = None
    for r in range(rows):
        if len(grid[r]) != cols:
            raise ValueError("Grid satır uzunlukları eşit olmalı.")
        for c in range(cols):
            if g2[r][c] == "S":
                start = (r, c)
            elif g2[r][c] == "G":
                goal = (r, c)
    if start is None or goal is None:
        raise ValueError("Grid içinde S ve G olmalı.")
    return start, goal, g2


def is_wall(grid2: List[List[str]], s: State) -> bool:
    r, c = s
    return grid2[r][c] == "#"


def in_bounds(grid2: List[List[str]], s: State) -> bool:
    r, c = s
    return 0 <= r < len(grid2) and 0 <= c < len(grid2[0])


def manhattan(a: State, b: State) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def reconstruct_path(goal_node: "Node") -> Tuple[List[State], List[str]]:
    states: List[State] = []
    actions: List[str] = []
    n = goal_node
    while n is not None:
        states.append(n.state)
        if n.action is not None:
            actions.append(n.action)
        n = n.parent
    states.reverse()
    actions.reverse()
    return states, actions


def print_grid_with_path(grid2: List[List[str]], path: List[State]) -> None:
    g = [row[:] for row in grid2]
    for (r, c) in path:
        if g[r][c] in (".",):
            g[r][c] = "$"
    print("\n".join("".join(row) for row in g))


# -----------------------------
# Node tanımı
# -----------------------------
@dataclass(order=False)
class Node:
    state: State
    parent: Optional["Node"] = None
    action: Optional[str] = None
    g: int = 0
    h: int = 0
    f: float = 0.0
    depth: int = 0

    # SMA* için
    children: List["Node"] = field(default_factory=list)
    backup_f: float = math.inf

    def iter_ancestors_states(self) -> Iterable[State]:
        n = self
        while n is not None:
            yield n.state
            n = n.parent

    def contains_in_path(self, s: State) -> bool:
        for st in self.iter_ancestors_states():
            if st == s:
                return True
        return False


# -----------------------------
# Ortak successor üretimi
# -----------------------------
def successors(
    node: Node,
    grid2: List[List[str]],
    goal: State,
    best_g: Optional[Dict[State, int]] = None,
) -> List[Node]:
    out: List[Node] = []
    for act, (dr, dc) in MOVE_DIRS:
        ns = (node.state[0] + dr, node.state[1] + dc)
        if not in_bounds(grid2, ns) or is_wall(grid2, ns):
            continue
        if node.contains_in_path(ns):
            continue

        ng = node.g + 1
        if best_g is not None:
            prev = best_g.get(ns)
            if prev is not None and ng >= prev:
                continue
            best_g[ns] = ng

        nh = manhattan(ns, goal)
        nf = ng + nh
        child = Node(
            state=ns,
            parent=node,
            action=act,
            g=ng,
            h=nh,
            f=nf,
            depth=node.depth + 1,
        )
        out.append(child)
    return out


# -----------------------------
# RBFS (Recursive Best-First Search) - CLI sonuç
# -----------------------------
@dataclass
class SearchResult:
    found: bool
    path: List[State]
    actions: List[str]
    cost: int
    expanded: int
    elapsed_ms: float


def rbfs_search(grid: List[str]) -> SearchResult:
    start, goal, grid2 = parse_grid(grid)
    t0 = time.perf_counter()
    expanded = 0

    start_node = Node(state=start, g=0, h=manhattan(start, goal), f=manhattan(start, goal), depth=0)

    def rbfs(node: Node, f_limit: float) -> Tuple[Optional[Node], float]:
        nonlocal expanded
        if node.state == goal:
            return node, node.f

        expanded += 1
        succs = successors(node, grid2, goal, best_g=None)
        if not succs:
            return None, math.inf

        for s in succs:
            s.f = max(s.g + s.h, node.f)

        while True:
            succs.sort(key=lambda n: (n.f, -n.g))
            best = succs[0]
            if best.f > f_limit:
                return None, best.f
            alternative = succs[1].f if len(succs) > 1 else math.inf
            result, best_f = rbfs(best, min(f_limit, alternative))
            best.f = best_f
            if result is not None:
                return result, best.f

    goal_node, _ = rbfs(start_node, math.inf)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    if goal_node is None:
        return SearchResult(False, [], [], math.inf, expanded, elapsed_ms)

    path, actions = reconstruct_path(goal_node)
    return SearchResult(True, path, actions, goal_node.g, expanded, elapsed_ms)


# -----------------------------
# SMA* (Pratik memory-bounded sürüm) - CLI sonuç
# -----------------------------
def sma_star_search(grid: List[str], memory_limit: int = 500) -> SearchResult:
    start, goal, grid2 = parse_grid(grid)
    t0 = time.perf_counter()

    expanded = 0
    best_g: Dict[State, int] = {start: 0}

    root = Node(state=start, g=0, h=manhattan(start, goal), f=manhattan(start, goal), depth=0)
    open_list: List[Node] = [root]

    def open_sort():
        open_list.sort(key=lambda n: (n.f, -n.g))

    def pick_best() -> Node:
        open_sort()
        return open_list[0]

    def pick_worst_leaf() -> Node:
        open_sort()
        return open_list[-1]

    def backup_to_parent(leaf: Node):
        p = leaf.parent
        if p is None:
            return
        p.backup_f = min(p.backup_f, leaf.f)

        alive_children_f = [ch.f for ch in p.children if ch in open_list]
        best_child_f = min(alive_children_f) if alive_children_f else math.inf
        p.f = max(p.g + p.h, min(best_child_f, p.backup_f))

        if best_child_f == math.inf and p not in open_list:
            open_list.append(p)

    while open_list:
        best = pick_best()

        if best.state == goal:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            path, actions = reconstruct_path(best)
            return SearchResult(True, path, actions, best.g, expanded, elapsed_ms)

        expanded += 1
        if best in open_list:
            open_list.remove(best)

        succs = successors(best, grid2, goal, best_g=best_g)

        if not succs:
            best.f = math.inf
            backup_to_parent(best)
            continue

        for ch in succs:
            ch.f = max(ch.g + ch.h, best.f)
            best.children.append(ch)
            open_list.append(ch)

        while len(open_list) > max(1, memory_limit):
            worst = pick_worst_leaf()
            open_list.remove(worst)
            backup_to_parent(worst)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return SearchResult(False, [], [], math.inf, expanded, elapsed_ms)


# -----------------------------
# CLI çıktı formatı
# -----------------------------
def print_result(title: str, res: SearchResult, grid2: List[List[str]]) -> None:
    print("\n" + "=" * 10 + f" {title} " + "=" * 10)
    if not res.found:
        print("Sonuç: Yol bulunamadı.")
        print(f"Genişletilen düğüm sayısı: {res.expanded}")
        print(f"Süre (ms): {res.elapsed_ms:.2f}")
        return

    print("Sonuç: Yol bulundu")
    print(f"Path cost (g): {res.cost}")
    print(f"Path length: {len(res.path) - 1}")
    print(f"Genişletilen düğüm sayısı: {res.expanded}")
    print(f"Süre (ms): {res.elapsed_ms:.2f}")
    print(f"Aksiyonlar: {' '.join(res.actions)}")
    print("\nGrid üzerinde yol ($):")
    print_grid_with_path(grid2, res.path)


# =================================================
#               GÖRSEL ARAYÜZ
# =================================================

def rbfs_steps(grid: List[str]):
    """
    RBFS'i step-by-step izlemek için generator.
    Snapshot (dict) üretir.
    """
    start, goal, grid2 = parse_grid(grid)

    expanded_count = 0
    expanded_set: set[State] = set()
    pruned_set: set[State] = set()
    stack: List[Node] = []  # recursion stack

    start_node = Node(state=start, g=0, h=manhattan(start, goal), f=manhattan(start, goal), depth=0)

    def snap(
        message: str,
        current: Optional[State],
        frontier: Optional[set[State]] = None,
        best: Optional[State] = None,
        f_limit: Optional[float] = None,
        alternative: Optional[float] = None,
        final_path: Optional[List[State]] = None,
        extra: str = "",
    ) -> Dict[str, Any]:
        return {
            "algo": "RBFS",
            "message": message,
            "extra": extra,
            "current": current,
            "expanded_count": expanded_count,
            "expanded_set": set(expanded_set),
            "frontier": set(frontier) if frontier else set(),
            "stack_path": [n.state for n in stack],
            "best": best,
            "f_limit": f_limit,
            "alternative": alternative,
            "final_path": final_path,
            "pruned": set(pruned_set),
        }

    yield snap("RBFS başladı", current=None, frontier={start}, extra="Start düğümü hazır.")

    def rbfs_gen(node: Node, f_limit: float):
        nonlocal expanded_count

        stack.append(node)
        try:
            yield snap(
                message=f"Node'e giriş: {node.state}",
                current=node.state,
                frontier=set(),
                f_limit=f_limit,
                extra=f"g={node.g}, h={node.h}, f={node.f}"
            )

            if node.state == goal:
                yield snap(
                    message="Hedef bulundu!",
                    current=node.state,
                    f_limit=f_limit,
                    extra="RBFS bu dalda çözümü buldu."
                )
                return (node, node.f)

            expanded_count += 1
            expanded_set.add(node.state)

            succs = successors(node, grid2, goal, best_g=None)
            frontier_states = {s.state for s in succs}

            if not succs:
                pruned_set.add(node.state)
                yield snap(
                    message="Dead-end (çıkmaz)",
                    current=node.state,
                    frontier=set(),
                    f_limit=f_limit,
                    extra="Successor yok, bu dal INF ile geri döner."
                )
                return (None, math.inf)

            # RBFS monotonic f
            for s in succs:
                s.f = max(s.g + s.h, node.f)

            yield snap(
                message="Successor üretildi",
                current=node.state,
                frontier=frontier_states,
                f_limit=f_limit,
                extra=f"{len(succs)} komşu aday üretildi. (f = max(g+h, parent.f))"
            )

            while True:
                succs.sort(key=lambda n: (n.f, -n.g))
                best_node = succs[0]
                alt_f = succs[1].f if len(succs) > 1 else math.inf

                yield snap(
                    message="En iyi aday seçildi",
                    current=node.state,
                    frontier={s.state for s in succs},
                    best=best_node.state,
                    f_limit=f_limit,
                    alternative=alt_f,
                    extra=f"best={best_node.state} f={best_node.f:.1f} | alternative_f={alt_f:.1f}"
                )

                if best_node.f > f_limit:
                    # cutoff
                    pruned_set.add(best_node.state)
                    yield snap(
                        message="Cutoff (best.f > f_limit)",
                        current=node.state,
                        frontier={s.state for s in succs},
                        best=best_node.state,
                        f_limit=f_limit,
                        alternative=alt_f,
                        extra=f"best.f={best_node.f:.1f} > f_limit={f_limit:.1f} => geri dön"
                    )
                    return (None, best_node.f)

                # recursive call
                new_limit = min(f_limit, alt_f)
                yield snap(
                    message="Derine iniliyor (recursive call)",
                    current=best_node.state,
                    frontier={s.state for s in succs},
                    best=best_node.state,
                    f_limit=new_limit,
                    alternative=alt_f,
                    extra=f"Yeni limit = min(f_limit, alternative) = {new_limit:.1f}"
                )

                result, best_f = yield from rbfs_gen(best_node, new_limit)

                # geri dönünce best.f güncellenir
                best_node.f = best_f
                yield snap(
                    message="Geri dönüş (best.f güncellendi)",
                    current=node.state,
                    frontier={s.state for s in succs},
                    best=best_node.state,
                    f_limit=f_limit,
                    alternative=alt_f,
                    extra=f"Geri döndü: best={best_node.state} yeni f={best_f:.1f}"
                )

                if result is not None:
                    return (result, best_node.f)

        finally:
            # bu node'dan çıkarken stack'i popla
            if stack and stack[-1] is node:
                stack.pop()

    goal_node, _ = yield from rbfs_gen(start_node, math.inf)

    if goal_node is None:
        yield snap("RBFS bitti: çözüm yok", current=None, extra="Tüm arama denendi, hedef bulunamadı.")
        return

    path, actions = reconstruct_path(goal_node)
    yield snap(
        "RBFS bitti: çözüm bulundu",
        current=goal_node.state,
        final_path=path,
        extra=f"Cost(g)={goal_node.g} | Actions={' '.join(actions)}"
    )


def sma_steps(grid: List[str], memory_limit: int):
    """
    SMA*'ı step-by-step izlemek için generator.
    memory_limit: OPEN listesi için yaklaşık limit.
    """
    start, goal, grid2 = parse_grid(grid)

    expanded_count = 0
    expanded_set: set[State] = set()
    pruned_set: set[State] = set()

    best_g: Dict[State, int] = {start: 0}
    root = Node(state=start, g=0, h=manhattan(start, goal), f=manhattan(start, goal), depth=0)
    open_list: List[Node] = [root]

    def open_sort():
        open_list.sort(key=lambda n: (n.f, -n.g))

    def pick_best() -> Node:
        open_sort()
        return open_list[0]

    def pick_worst_leaf() -> Node:
        open_sort()
        return open_list[-1]

    def snap(
        message: str,
        current: Optional[State],
        extra: str = "",
        best: Optional[State] = None,
        worst: Optional[State] = None,
        final_path: Optional[List[State]] = None,
        actions: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        return {
            "algo": "SMA*",
            "message": message,
            "extra": extra,
            "current": current,
            "expanded_count": expanded_count,
            "expanded_set": set(expanded_set),
            "frontier": {n.state for n in open_list},
            "best": best,
            "worst": worst,
            "final_path": final_path,
            "actions": actions or [],
            "memory_limit": memory_limit,
            "open_size": len(open_list),
            "pruned": set(pruned_set),
        }

    yield snap("SMA* başladı", current=None, extra=f"OPEN'e root eklendi. memory_limit={memory_limit}")

    def backup_to_parent(leaf: Node):
        p = leaf.parent
        if p is None:
            return
        p.backup_f = min(p.backup_f, leaf.f)

        alive_children_f = [ch.f for ch in p.children if ch in open_list]
        best_child_f = min(alive_children_f) if alive_children_f else math.inf
        p.f = max(p.g + p.h, min(best_child_f, p.backup_f))

        # parent yaprak kalırsa OPEN'a geri ekle
        if best_child_f == math.inf and p not in open_list:
            open_list.append(p)

    while open_list:
        best_node = pick_best()

        yield snap(
            "Best seçildi (min f)",
            current=best_node.state,
            best=best_node.state,
            extra=f"best: g={best_node.g}, h={best_node.h}, f={best_node.f:.1f} | OPEN size={len(open_list)}"
        )

        if best_node.state == goal:
            path, actions = reconstruct_path(best_node)
            yield snap(
                "Hedef bulundu!",
                current=best_node.state,
                best=best_node.state,
                final_path=path,
                actions=actions,
                extra=f"Cost(g)={best_node.g} | PathLen={len(path)-1} | Actions={' '.join(actions)}"
            )
            return

        expanded_count += 1
        expanded_set.add(best_node.state)

        # best'i OPEN'dan çıkar, genişlet
        if best_node in open_list:
            open_list.remove(best_node)

        yield snap(
            "Genişletiliyor (expand)",
            current=best_node.state,
            best=best_node.state,
            extra="Best OPEN'dan çıktı, successor üretilecek."
        )

        succs = successors(best_node, grid2, goal, best_g=best_g)

        if not succs:
            best_node.f = math.inf
            pruned_set.add(best_node.state)
            yield snap(
                "Dead-end",
                current=best_node.state,
                best=best_node.state,
                extra="Successor yok. f=INF yapılıp parent'a backup yayılacak."
            )
            backup_to_parent(best_node)
            continue

        for ch in succs:
            ch.f = max(ch.g + ch.h, best_node.f)
            best_node.children.append(ch)
            open_list.append(ch)

        yield snap(
            "Successor eklendi (OPEN büyüdü)",
            current=best_node.state,
            best=best_node.state,
            extra=f"{len(succs)} successor OPEN'a eklendi. OPEN size={len(open_list)}"
        )

        # bellek kontrolü
        while len(open_list) > max(1, memory_limit):
            worst = pick_worst_leaf()
            open_list.remove(worst)
            pruned_set.add(worst.state)

            yield snap(
                "Prune (memory limit aşıldı)",
                current=best_node.state,
                best=best_node.state,
                worst=worst.state,
                extra=f"Worst leaf prune edildi: {worst.state} f={worst.f:.1f} | OPEN size={len(open_list)}"
            )
            backup_to_parent(worst)

            yield snap(
                "Backup yayıldı",
                current=best_node.state,
                best=best_node.state,
                extra="Prune edilen dalın f bilgisi parent.backup_f üzerinden yukarı taşındı."
            )

    yield snap("SMA* bitti: çözüm yok", current=None, extra="OPEN boşaldı, hedef bulunamadı.")


class SearchVisualizer:
    def __init__(self, grid: List[str]):
        self.grid = grid
        self.start, self.goal, self.grid2 = parse_grid(grid)
        self.rows = len(self.grid2)
        self.cols = len(self.grid2[0])

        self.root = tk.Tk()
        self.root.title("RBFS / SMA* Görsel İzleyici (Step-by-Step)")

        self.cell = 30
        self.canvas_w = self.cols * self.cell
        self.canvas_h = self.rows * self.cell

        # üst kontrol paneli
        top = ttk.Frame(self.root, padding=8)
        top.pack(fill="x")

        ttk.Label(top, text="Algoritma:").pack(side="left")
        self.algo_var = tk.StringVar(value="RBFS")
        ttk.OptionMenu(top, self.algo_var, "RBFS", "RBFS", "SMA*", command=lambda _: self.reset()).pack(side="left", padx=6)

        ttk.Label(top, text="SMA* memory_limit:").pack(side="left", padx=(12, 4))
        self.mem_var = tk.IntVar(value=50)
        self.mem_entry = ttk.Entry(top, width=6, textvariable=self.mem_var)
        self.mem_entry.pack(side="left")

        self.btn_reset = ttk.Button(top, text="Reset", command=self.reset)
        self.btn_reset.pack(side="left", padx=6)

        self.btn_step = ttk.Button(top, text="Adım (Step)", command=self.step_once)
        self.btn_step.pack(side="left", padx=6)

        self.btn_play = ttk.Button(top, text="Oynat", command=self.toggle_play)
        self.btn_play.pack(side="left", padx=6)

        ttk.Label(top, text="Hız (ms):").pack(side="left", padx=(12, 4))
        self.speed = tk.IntVar(value=120)
        ttk.Scale(top, from_=10, to=800, variable=self.speed, orient="horizontal").pack(side="left", fill="x", expand=True)

        # orta alan
        mid = ttk.Frame(self.root, padding=8)
        mid.pack(fill="both", expand=True)

        self.canvas = tk.Canvas(mid, width=self.canvas_w, height=self.canvas_h, bg="white", highlightthickness=0)
        self.canvas.pack(side="left", fill="both", expand=False)

        right = ttk.Frame(mid, padding=(10, 0, 0, 0))
        right.pack(side="left", fill="both", expand=True)

        self.lbl_title = ttk.Label(right, text="Durum", font=("Arial", 12, "bold"))
        self.lbl_title.pack(anchor="w")

        self.lbl_status = ttk.Label(right, text="", wraplength=380, justify="left")
        self.lbl_status.pack(anchor="w", pady=(6, 10))

        self.lbl_stats = ttk.Label(right, text="", wraplength=380, justify="left")
        self.lbl_stats.pack(anchor="w", pady=(0, 12))

        ttk.Label(right, text="Adım Log:", font=("Arial", 10, "bold")).pack(anchor="w")
        self.log = tk.Text(right, height=16, width=52)
        self.log.pack(fill="both", expand=True)
        self.log.configure(state="disabled")

        # grid çizimi
        self.rects: Dict[State, int] = {}
        self.texts: Dict[State, int] = {}

        for r in range(self.rows):
            for c in range(self.cols):
                x1, y1 = c * self.cell, r * self.cell
                x2, y2 = x1 + self.cell, y1 + self.cell
                rect = self.canvas.create_rectangle(x1, y1, x2, y2, outline="#dddddd", width=1)
                self.rects[(r, c)] = rect
                ch = self.grid2[r][c]
                if ch in ("S", "G"):
                    t = self.canvas.create_text(x1 + self.cell/2, y1 + self.cell/2, text=ch, font=("Arial", 14, "bold"))
                    self.texts[(r, c)] = t

        self.running = False
        self.gen = None
        self.last = None

        self.reset()

    def add_log(self, msg: str):
        self.log.configure(state="normal")
        self.log.insert("end", msg + "\n")
        self.log.see("end")
        self.log.configure(state="disabled")

    def base_paint(self):
        for r in range(self.rows):
            for c in range(self.cols):
                s = (r, c)
                rect = self.rects[s]
                if self.grid2[r][c] == "#":
                    self.canvas.itemconfig(rect, fill="#222222")
                else:
                    self.canvas.itemconfig(rect, fill="white")

        # start/goal
        self.canvas.itemconfig(self.rects[self.start], fill="#b7f7c3")
        self.canvas.itemconfig(self.rects[self.goal], fill="#ffb3b3")

    def make_generator(self):
        algo = self.algo_var.get()
        if algo == "RBFS":
            return rbfs_steps(self.grid)
        # SMA*
        mem = max(1, int(self.mem_var.get()))
        return sma_steps(self.grid, memory_limit=mem)

    def reset(self):
        self.running = False
        self.btn_play.configure(text="Oynat")

        # log temizle
        self.log.configure(state="normal")
        self.log.delete("1.0", "end")
        self.log.configure(state="disabled")

        self.gen = self.make_generator()
        self.last = None

        self.base_paint()
        self.step_once()

    def apply_snapshot(self, snap: Dict[str, Any]):
        self.base_paint()

        algo = snap.get("algo", "")
        current = snap.get("current", None)
        expanded_set = snap.get("expanded_set", set())
        frontier = snap.get("frontier", set())
        final_path = snap.get("final_path", None)
        pruned = snap.get("pruned", set())
        stack_path = snap.get("stack_path", [])
        best = snap.get("best", None)
        worst = snap.get("worst", None)

        # pruned
        for s in pruned:
            if s not in (self.start, self.goal):
                self.canvas.itemconfig(self.rects[s], fill="#cfcfcf")

        # expanded
        for s in expanded_set:
            if s not in (self.start, self.goal):
                self.canvas.itemconfig(self.rects[s], fill="#a7d8ff")

        # frontier / OPEN
        for s in frontier:
            if s not in (self.start, self.goal):
                self.canvas.itemconfig(self.rects[s], fill="#ffe08a")

        # RBFS recursion stack
        for s in stack_path:
            if s not in (self.start, self.goal):
                self.canvas.itemconfig(self.rects[s], fill="#e6d6ff")

        # best highlight
        if best and best not in (self.start, self.goal):
            self.canvas.itemconfig(self.rects[best], fill="#66e0d0")

        # worst highlight (SMA*)
        if worst and worst not in (self.start, self.goal):
            self.canvas.itemconfig(self.rects[worst], fill="#ff7aa2")

        # final path
        if final_path:
            for s in final_path:
                if s not in (self.start, self.goal):
                    self.canvas.itemconfig(self.rects[s], fill="#b39ddb")

        # current
        if current and current not in (self.start, self.goal):
            self.canvas.itemconfig(self.rects[current], fill="#ff9f1c")

        # metinler
        msg = snap.get("message", "")
        extra = snap.get("extra", "")
        expanded_count = snap.get("expanded_count", 0)

        stats_lines = [
            f"Algoritma: {algo}",
            f"Expanded (yaklaşık): {expanded_count}",
            f"Start: {self.start}   Goal: {self.goal}",
        ]

        if algo == "SMA*":
            stats_lines.append(f"OPEN size: {snap.get('open_size', 0)} / limit: {snap.get('memory_limit', '?')}")

        if algo == "RBFS":
            f_limit = snap.get("f_limit", None)
            alt = snap.get("alternative", None)
            if f_limit is not None:
                stats_lines.append(f"f_limit: {float(f_limit):.1f}")
            if alt is not None and alt != math.inf:
                stats_lines.append(f"alternative_f: {float(alt):.1f}")

        self.lbl_status.configure(text=f"{msg}\n\n{extra}")
        self.lbl_stats.configure(text="\n".join(stats_lines))

        # log
        one_line = f"[{algo}] {msg}"
        if extra:
            one_line += f" | {extra}"
        self.add_log(one_line)

    def step_once(self):
        if self.gen is None:
            return
        try:
            snap = next(self.gen)
            self.last = snap
            self.apply_snapshot(snap)
        except StopIteration:
            self.running = False
            self.btn_play.configure(text="Oynat")
            self.add_log("=== BİTTİ ===")

    def toggle_play(self):
        self.running = not self.running
        self.btn_play.configure(text="Durdur" if self.running else "Oynat")
        if self.running:
            self.play_loop()

    def play_loop(self):
        if not self.running:
            return
        self.step_once()
        delay = max(5, int(self.speed.get()))
        self.root.after(delay, self.play_loop)

    def run(self):
        self.root.mainloop()


# -----------------------------
# main: GUI / CLI
# -----------------------------
def main():
    parser = argparse.ArgumentParser(description="Pac-Man grid üzerinde RBFS ve SMA* (memory-bounded) arama + GUI")
    parser.add_argument("--mode", choices=["gui", "cli"], default="gui", help="Çalıştırma modu")
    parser.add_argument("--algo", choices=["rbfs", "sma", "both"], default="both", help="CLI için: çalıştırılacak algoritma")
    parser.add_argument("--memory", type=int, default=50, help="CLI için: SMA* OPEN bellek limiti (yaklaşık)")
    args = parser.parse_args()

    start, goal, grid2 = parse_grid(GRID)

    if args.mode == "gui":
        SearchVisualizer(GRID).run()
        return

    # CLI
    print("Pac-Man Grid:")
    print("\n".join(GRID))
    print(f"\nStart: {start}  Goal: {goal}")

    if args.algo in ("rbfs", "both"):
        res = rbfs_search(GRID)
        print_result("RBFS", res, grid2)

    if args.algo in ("sma", "both"):
        res = sma_star_search(GRID, memory_limit=max(1, args.memory))
        print_result("SMA*", res, grid2)


if __name__ == "__main__":
    main()
