import tkinter as tk
from tkinter import ttk
import heapq
from collections import deque

"""
Grid legend:
#  : duvar
.  : boş yol
S  : başlangıç
G  : hedef
"""

GRID = [
    "###############",
    "#S............#",
    "#.##.#.#####..#",
    "#....#.....#..#",
    "####.###.#.#..#",
    "#......#.#....#",
    "#.######.#.##.#",
    "#..........#G.#",
    "###############",
]

ROWS = len(GRID)
COLUMNS = len(GRID[0])


# -------------------------------------------------
# Yardımcı fonksiyonlar
# -------------------------------------------------
def is_wall(r, c):
    return GRID[r][c] == '#'


def find_position(ch):
    for r in range(ROWS):
        for c in range(COLUMNS):
            if GRID[r][c] == ch:
                return (r, c)
    return None


def get_neighbors(pos):
    r, c = pos
    dirs = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    out = []
    for dr, dc in dirs:
        nr, nc = r + dr, c + dc
        if 0 <= nr < ROWS and 0 <= nc < COLUMNS and not is_wall(nr, nc):
            out.append((nr, nc))
    return out


def reconstruct_path(parent_map, start, goal):
    if goal not in parent_map:
        return None
    path = [goal]
    cur = goal
    while cur != start:
        cur = parent_map[cur]
        path.append(cur)
    path.reverse()
    return path


def build_bidirectional_path(meeting_node, parent_from_start, parent_from_goal):
    # start -> meeting
    path_from_start = []
    cur = meeting_node
    while cur is not None:
        path_from_start.append(cur)
        cur = parent_from_start.get(cur)
    path_from_start.reverse()

    # meeting -> goal
    path_from_goal = []
    cur = parent_from_goal.get(meeting_node)
    while cur is not None:
        path_from_goal.append(cur)
        cur = parent_from_goal.get(cur)

    return path_from_start + path_from_goal


# -------------------------------------------------
# Adım adım "generator" algoritmalar
# -------------------------------------------------
def ucs_steps(start, goal):
    pq = []
    heapq.heappush(pq, (0, start))
    best = {start: 0}
    parent = {start: None}
    visited = set()
    expanded = 0

    # initial snapshot
    yield {
        "algo": "UCS",
        "status": "Başladı (UCS)",
        "current": None,
        "visited": set(),
        "frontier": {start},
        "expanded": expanded,
        "path": None,
        "extra": "Frontier'e start eklendi."
    }

    while pq:
        cost, node = heapq.heappop(pq)

        if cost > best.get(node, float("inf")):
            continue

        expanded += 1
        visited.add(node)

        frontier_nodes = {n for _, n in pq}
        yield {
            "algo": "UCS",
            "status": f"Pop: {node} (g={cost})",
            "current": node,
            "visited": set(visited),
            "frontier": set(frontier_nodes),
            "expanded": expanded,
            "path": None,
            "extra": "Bu düğüm genişletilecek."
        }

        if node == goal:
            path = reconstruct_path(parent, start, goal)
            yield {
                "algo": "UCS",
                "status": "Hedef bulundu!",
                "current": node,
                "visited": set(visited),
                "frontier": set(frontier_nodes),
                "expanded": expanded,
                "path": path,
                "extra": f"Toplam maliyet: {cost}"
            }
            return

        for nb in get_neighbors(node):
            new_cost = cost + 1
            if new_cost < best.get(nb, float("inf")):
                best[nb] = new_cost
                parent[nb] = node
                heapq.heappush(pq, (new_cost, nb))

                frontier_nodes = {n for _, n in pq}
                yield {
                    "algo": "UCS",
                    "status": f"Relax: {nb} (g={new_cost})",
                    "current": node,
                    "visited": set(visited),
                    "frontier": set(frontier_nodes),
                    "expanded": expanded,
                    "path": None,
                    "extra": f"{nb} frontier'a eklendi / güncellendi."
                }

    yield {
        "algo": "UCS",
        "status": "Çözüm yok",
        "current": None,
        "visited": set(visited),
        "frontier": set(),
        "expanded": expanded,
        "path": None,
        "extra": "Frontier bitti."
    }


def ids_steps(start, goal, max_depth=None):
    if max_depth is None:
        max_depth = ROWS * COLUMNS

    total_expanded = 0

    yield {
        "algo": "IDS",
        "status": "Başladı (IDS)",
        "current": None,
        "visited": set(),
        "frontier": {start},
        "expanded": total_expanded,
        "path": None,
        "extra": "Derinlik limitleri 0,1,2,... artacak."
    }

    for limit in range(max_depth + 1):
        parent = {start: None}
        path_set = {start}
        seen_in_iter = {start}

        # stack: (node, depth, iterator, expanded_flag)
        stack = [(start, 0, iter(get_neighbors(start)), False)]

        yield {
            "algo": "IDS",
            "status": f"Yeni limit = {limit}",
            "current": start,
            "visited": set(seen_in_iter),
            "frontier": set(path_set),   # DFS stack path'i frontier gibi gösteriyoruz
            "expanded": total_expanded,
            "path": None,
            "extra": "Depth-limited DFS başlıyor."
        }

        found = False
        while stack:
            node, depth, it, did_expand = stack[-1]

            if node == goal:
                found = True
                break

            # Bu node'un komşularını ilk kez deneyeceksek, "expanded" sayalım
            if depth < limit and not did_expand:
                total_expanded += 1
                stack[-1] = (node, depth, it, True)
                yield {
                    "algo": "IDS",
                    "status": f"Expand: {node} (depth={depth})",
                    "current": node,
                    "visited": set(seen_in_iter),
                    "frontier": set(path_set),
                    "expanded": total_expanded,
                    "path": None,
                    "extra": "Komşular deneniyor."
                }

            # Eğer limitteysek daha derine inemeyiz, backtrack
            if depth == limit:
                # cutoff/backtrack
                stack.pop()
                path_set.remove(node)
                yield {
                    "algo": "IDS",
                    "status": f"Cutoff/Backtrack: {node} (limit={limit})",
                    "current": stack[-1][0] if stack else None,
                    "visited": set(seen_in_iter),
                    "frontier": set(path_set),
                    "expanded": total_expanded,
                    "path": None,
                    "extra": "Limit yüzünden geri dönüldü."
                }
                continue

            # Komşu dene
            try:
                nb = next(it)
                if nb in path_set:
                    # cycle engeli
                    yield {
                        "algo": "IDS",
                        "status": f"Skip (cycle): {nb}",
                        "current": node,
                        "visited": set(seen_in_iter),
                        "frontier": set(path_set),
                        "expanded": total_expanded,
                        "path": None,
                        "extra": "Aynı path üstünde tekrar var, atlandı."
                    }
                    continue

                parent[nb] = node
                path_set.add(nb)
                seen_in_iter.add(nb)
                stack.append((nb, depth + 1, iter(get_neighbors(nb)), False))

                yield {
                    "algo": "IDS",
                    "status": f"Go deeper: {nb} (depth={depth+1})",
                    "current": nb,
                    "visited": set(seen_in_iter),
                    "frontier": set(path_set),
                    "expanded": total_expanded,
                    "path": None,
                    "extra": "DFS derine indi."
                }

            except StopIteration:
                # komşular bitti -> backtrack
                stack.pop()
                if node in path_set:
                    path_set.remove(node)
                yield {
                    "algo": "IDS",
                    "status": f"Backtrack: {node}",
                    "current": stack[-1][0] if stack else None,
                    "visited": set(seen_in_iter),
                    "frontier": set(path_set),
                    "expanded": total_expanded,
                    "path": None,
                    "extra": "Bu düğümün komşuları bitti."
                }

        if found:
            path = reconstruct_path(parent, start, goal)
            yield {
                "algo": "IDS",
                "status": f"Hedef bulundu! (limit={limit})",
                "current": goal,
                "visited": set(seen_in_iter),
                "frontier": set(path_set),
                "expanded": total_expanded,
                "path": path,
                "extra": f"Yol uzunluğu: {len(path)-1}"
            }
            return

    yield {
        "algo": "IDS",
        "status": "Çözüm yok (max depth bitti)",
        "current": None,
        "visited": set(),
        "frontier": set(),
        "expanded": total_expanded,
        "path": None,
        "extra": "Hiçbir limitte hedef bulunamadı."
    }


def bids_steps(start, goal):
    if start == goal:
        yield {
            "algo": "BiDS",
            "status": "Start=Goal",
            "current": start,
            "visited_a": {start},
            "visited_b": {goal},
            "frontier_a": {start},
            "frontier_b": {goal},
            "expanded": 0,
            "path": [start],
            "extra": "Zaten hedefte."
        }
        return

    qA = deque([start])
    qB = deque([goal])

    parentA = {start: None}
    parentB = {goal: None}

    visitedA = {start}
    visitedB = {goal}

    expanded = 0

    yield {
        "algo": "BiDS",
        "status": "Başladı (BiDS)",
        "current": None,
        "visited_a": set(visitedA),
        "visited_b": set(visitedB),
        "frontier_a": {start},
        "frontier_b": {goal},
        "expanded": expanded,
        "path": None,
        "extra": "İki uçtan BFS başlıyor."
    }

    while qA and qB:
        # küçük frontier'ı genişlet
        fromA = len(qA) <= len(qB)
        q = qA if fromA else qB
        visited_this = visitedA if fromA else visitedB
        visited_other = visitedB if fromA else visitedA
        parent_this = parentA if fromA else parentB

        node = q.popleft()
        expanded += 1

        yield {
            "algo": "BiDS",
            "status": f"Pop ({'Start' if fromA else 'Goal'} side): {node}",
            "current": node,
            "visited_a": set(visitedA),
            "visited_b": set(visitedB),
            "frontier_a": set(qA),
            "frontier_b": set(qB),
            "expanded": expanded,
            "path": None,
            "extra": "Bu taraftan genişletiliyor."
        }

        for nb in get_neighbors(node):
            if nb in visited_this:
                continue
            visited_this.add(nb)
            parent_this[nb] = node
            q.append(nb)

            # meeting?
            if nb in visited_other:
                path = build_bidirectional_path(nb, parentA, parentB)
                yield {
                    "algo": "BiDS",
                    "status": f"Buluşma! meeting={nb}",
                    "current": nb,
                    "visited_a": set(visitedA),
                    "visited_b": set(visitedB),
                    "frontier_a": set(qA),
                    "frontier_b": set(qB),
                    "expanded": expanded,
                    "path": path,
                    "extra": f"Yol uzunluğu: {len(path)-1}"
                }
                return

            yield {
                "algo": "BiDS",
                "status": f"Enqueue: {nb} ({'Start' if fromA else 'Goal'} side)",
                "current": node,
                "visited_a": set(visitedA),
                "visited_b": set(visitedB),
                "frontier_a": set(qA),
                "frontier_b": set(qB),
                "expanded": expanded,
                "path": None,
                "extra": "Frontier büyüdü."
            }

    yield {
        "algo": "BiDS",
        "status": "Çözüm yok",
        "current": None,
        "visited_a": set(visitedA),
        "visited_b": set(visitedB),
        "frontier_a": set(qA),
        "frontier_b": set(qB),
        "expanded": expanded,
        "path": None,
        "extra": "Frontier boşaldı."
    }


# -------------------------------------------------
# Tkinter Visualizer
# -------------------------------------------------
class SearchVisualizer:
    def __init__(self):
        self.root = tk.Tk()
        self.root.title("Arama Algoritmaları Görsel İzleyici (UCS / IDS / BiDS)")

        self.start = find_position('S')
        self.goal = find_position('G')

        self.cell_size = 34
        w = COLUMNS * self.cell_size
        h = ROWS * self.cell_size

        # Üst panel: kontroller
        top = ttk.Frame(self.root, padding=8)
        top.pack(fill="x")

        ttk.Label(top, text="Algoritma:").pack(side="left")
        self.algo_var = tk.StringVar(value="UCS")
        self.algo_menu = ttk.OptionMenu(top, self.algo_var, "UCS", "UCS", "IDS", "BiDS", command=lambda _: self.reset())
        self.algo_menu.pack(side="left", padx=6)

        self.btn_reset = ttk.Button(top, text="Reset", command=self.reset)
        self.btn_reset.pack(side="left", padx=6)

        self.btn_step = ttk.Button(top, text="Adım (Step)", command=self.step_once)
        self.btn_step.pack(side="left", padx=6)

        self.btn_play = ttk.Button(top, text="Oynat", command=self.toggle_play)
        self.btn_play.pack(side="left", padx=6)

        ttk.Label(top, text="Hız (ms):").pack(side="left", padx=(12, 4))
        self.speed = tk.IntVar(value=120)
        self.speed_scale = ttk.Scale(top, from_=10, to=800, variable=self.speed, orient="horizontal")
        self.speed_scale.pack(side="left", fill="x", expand=True)

        # Orta: Canvas
        mid = ttk.Frame(self.root, padding=8)
        mid.pack(fill="both", expand=True)

        self.canvas = tk.Canvas(mid, width=w, height=h, bg="white", highlightthickness=0)
        self.canvas.pack(side="left", fill="both", expand=False)

        # Sağ panel: bilgi
        right = ttk.Frame(mid, padding=(10, 0, 0, 0))
        right.pack(side="left", fill="both", expand=True)

        self.lbl_title = ttk.Label(right, text="Durum", font=("Arial", 12, "bold"))
        self.lbl_title.pack(anchor="w")

        self.lbl_status = ttk.Label(right, text="", wraplength=360, justify="left")
        self.lbl_status.pack(anchor="w", pady=(6, 12))

        self.lbl_stats = ttk.Label(right, text="", wraplength=360, justify="left")
        self.lbl_stats.pack(anchor="w", pady=(0, 12))

        ttk.Label(right, text="Adım Log:", font=("Arial", 10, "bold")).pack(anchor="w")
        self.log = tk.Text(right, height=14, width=46)
        self.log.pack(fill="both", expand=True)
        self.log.configure(state="disabled")

        # grid çizimi
        self.rects = {}
        self.texts = {}
        for r in range(ROWS):
            for c in range(COLUMNS):
                x1 = c * self.cell_size
                y1 = r * self.cell_size
                x2 = x1 + self.cell_size
                y2 = y1 + self.cell_size
                rect = self.canvas.create_rectangle(x1, y1, x2, y2, outline="#dddddd", width=1)
                self.rects[(r, c)] = rect

                ch = GRID[r][c]
                if ch in ("S", "G"):
                    t = self.canvas.create_text(x1 + self.cell_size / 2, y1 + self.cell_size / 2,
                                                text=ch, font=("Arial", 14, "bold"))
                    self.texts[(r, c)] = t

        self.running = False
        self.generator = None
        self.last_snapshot = None

        self.reset()

    def add_log(self, msg):
        self.log.configure(state="normal")
        self.log.insert("end", msg + "\n")
        self.log.see("end")
        self.log.configure(state="disabled")

    def make_generator(self):
        algo = self.algo_var.get()
        if algo == "UCS":
            return ucs_steps(self.start, self.goal)
        if algo == "IDS":
            return ids_steps(self.start, self.goal, max_depth=ROWS * COLUMNS)
        return bids_steps(self.start, self.goal)

    def reset(self):
        self.running = False
        self.btn_play.configure(text="Oynat")
        self.generator = self.make_generator()
        self.last_snapshot = None

        self.log.configure(state="normal")
        self.log.delete("1.0", "end")
        self.log.configure(state="disabled")

        self.draw_base()
        self.step_once()

    def draw_base(self):
        for r in range(ROWS):
            for c in range(COLUMNS):
                rect = self.rects[(r, c)]
                if is_wall(r, c):
                    self.canvas.itemconfig(rect, fill="#222222")
                else:
                    self.canvas.itemconfig(rect, fill="white")

        # Start/Goal hücrelerini ayrı renkle belirginleştirelim
        sr, sc = self.start
        gr, gc = self.goal
        self.canvas.itemconfig(self.rects[(sr, sc)], fill="#b7f7c3")  # start
        self.canvas.itemconfig(self.rects[(gr, gc)], fill="#ffb3b3")  # goal

    def apply_snapshot(self, snap):
        self.draw_base()

        algo = snap.get("algo", "")
        path = snap.get("path", None)

        # Path çiz (varsa)
        if path:
            for p in path:
                if p not in (self.start, self.goal):
                    self.canvas.itemconfig(self.rects[p], fill="#b39ddb")  # path mor

        # Algo'ya göre visited/frontier boyaması
        if algo in ("UCS", "IDS"):
            visited = snap.get("visited", set())
            frontier = snap.get("frontier", set())

            for p in visited:
                if p not in (self.start, self.goal) and (not path or p not in path):
                    self.canvas.itemconfig(self.rects[p], fill="#a7d8ff")  # visited mavi

            for p in frontier:
                if p not in (self.start, self.goal) and (not path or p not in path):
                    self.canvas.itemconfig(self.rects[p], fill="#ffe08a")  # frontier sarı

        elif algo == "BiDS":
            visited_a = snap.get("visited_a", set())
            visited_b = snap.get("visited_b", set())
            frontier_a = snap.get("frontier_a", set())
            frontier_b = snap.get("frontier_b", set())

            for p in visited_a:
                if p not in (self.start, self.goal) and (not path or p not in path):
                    self.canvas.itemconfig(self.rects[p], fill="#a7d8ff")  # start-visited

            for p in visited_b:
                if p not in (self.start, self.goal) and (not path or p not in path):
                    self.canvas.itemconfig(self.rects[p], fill="#ffd1a6")  # goal-visited

            for p in frontier_a:
                if p not in (self.start, self.goal) and (not path or p not in path):
                    self.canvas.itemconfig(self.rects[p], fill="#fff2b2")  # start-frontier

            for p in frontier_b:
                if p not in (self.start, self.goal) and (not path or p not in path):
                    self.canvas.itemconfig(self.rects[p], fill="#ffe7cf")  # goal-frontier

        # Current node
        cur = snap.get("current", None)
        if cur and cur not in (self.start, self.goal) and (not path or cur not in path):
            self.canvas.itemconfig(self.rects[cur], fill="#ff9f1c")  # current turuncu

        # metinler
        status = snap.get("status", "")
        extra = snap.get("extra", "")
        expanded = snap.get("expanded", 0)

        self.lbl_status.configure(text=f"{status}\n\n{extra}")
        self.lbl_stats.configure(text=f"Algoritma: {algo}\nExpanded (yaklaşık): {expanded}\nStart: {self.start}  Goal: {self.goal}")

        self.add_log(f"[{algo}] {status} | {extra}")

    def step_once(self):
        if self.generator is None:
            return
        try:
            snap = next(self.generator)
            self.last_snapshot = snap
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


if __name__ == "__main__":
    SearchVisualizer().run()
