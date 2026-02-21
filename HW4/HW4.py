import tkinter as tk
import random
import time
from dataclasses import dataclass
from typing import List, Optional, Tuple

# -----------------------------
# 8-Queens (N-Queens) Modeli
# -----------------------------

N = 8
State = List[int]  # state[col] = row (her sütunda 1 vezir)


def random_state(n: int, rng: random.Random) -> State:
    return [rng.randint(0, n - 1) for _ in range(n)]


def compute_attacks(state: State) -> int:
    """
    Heuristic: birbirini yiyen vezir çift sayısı (satır + çapraz).
    Attacks = 0 ise çözüm.
    """
    n = len(state)
    attacks = 0
    for c1 in range(n):
        r1 = state[c1]
        for c2 in range(c1 + 1, n):
            r2 = state[c2]
            if r1 == r2 or abs(r1 - r2) == abs(c1 - c2):
                attacks += 1
    return attacks


def generate_neighbors(state: State) -> List[State]:
    """
    Komşular: bir sütundaki veziri farklı bir satıra taşı.
    Toplam n*(n-1) komşu.
    """
    n = len(state)
    res: List[State] = []
    for col in range(n):
        cur_row = state[col]
        for row in range(n):
            if row != cur_row:
                s = state.copy()
                s[col] = row
                res.append(s)
    return res


# -----------------------------
# Sonuç Yapısı
# -----------------------------

@dataclass
class HCResult:
    state: State
    attacks: int
    steps: int
    restarts: int
    path: List[State]  # animasyon için gittiği durumlar


# -----------------------------
# 1) Steepest-Ascent Hill Climbing
# -----------------------------

def steepest_ascent_hc(initial_state: State, max_steps: int, rng: random.Random) -> HCResult:
    current = initial_state.copy()
    current_h = compute_attacks(current)
    steps = 0
    path = [current.copy()]

    while steps < max_steps and current_h > 0:
        neighbors = generate_neighbors(current)
        best = current
        best_h = current_h

        for nb in neighbors:
            h = compute_attacks(nb)
            if h < best_h:
                best = nb
                best_h = h

        if best_h < current_h:
            current, current_h = best, best_h
            steps += 1
            path.append(current.copy())
        else:
            break

    return HCResult(current, current_h, steps, 0, path)


# -----------------------------
# 2) Stochastic Hill Climbing
# -----------------------------

def stochastic_hc(initial_state: State, max_steps: int, rng: random.Random) -> HCResult:
    current = initial_state.copy()
    current_h = compute_attacks(current)
    steps = 0
    path = [current.copy()]

    while steps < max_steps and current_h > 0:
        neighbors = generate_neighbors(current)
        better: List[Tuple[State, int]] = []

        for nb in neighbors:
            h = compute_attacks(nb)
            if h < current_h:
                better.append((nb, h))

        if not better:
            break

        nb, h = rng.choice(better)
        current, current_h = nb, h
        steps += 1
        path.append(current.copy())

    return HCResult(current, current_h, steps, 0, path)


# -----------------------------
# 3) Random-Restart Hill Climbing
# -----------------------------

def random_restart_hc(
    initial_state: State,
    max_restarts: int,
    max_steps_per_restart: int,
    rng: random.Random
) -> HCResult:
    n = len(initial_state)
    best_state: Optional[State] = None
    best_attacks: Optional[int] = None

    total_steps = 0
    total_path: List[State] = []

    for r in range(max_restarts + 1):
        if r == 0:
            start = initial_state.copy()
        else:
            start = random_state(n, rng)

        if not total_path or total_path[-1] != start:
            total_path.append(start.copy())

        res = steepest_ascent_hc(start, max_steps_per_restart, rng)
        total_steps += res.steps

        if len(res.path) > 1:
            total_path.extend([s.copy() for s in res.path[1:]])

        if res.attacks == 0:
            return HCResult(res.state, 0, total_steps, r, total_path)

        if best_attacks is None or res.attacks < best_attacks:
            best_attacks = res.attacks
            best_state = res.state.copy()

    return HCResult(
        best_state if best_state is not None else initial_state.copy(),
        best_attacks if best_attacks is not None else compute_attacks(initial_state),
        total_steps,
        max_restarts,
        total_path
    )


# -----------------------------
# GUI
# -----------------------------

class EightQueensApp:
    def __init__(self):
        self.root = tk.Tk()
        self.root.title("8-Vezir | Hill Climbing (3 Varyant)")

        # Seed bilgileri (ekranda göstermek için)
        self.start_seed: int = 0
        self.last_run_seed: Optional[int] = None

        # Limitler
        self.max_steps = 500
        self.max_restarts = 50
        self.max_steps_per_restart = 200

        # İlk başlangıç (zaman tabanlı)
        self._make_new_initial_state()

        self.cell_size = 60
        self.margin = 10
        board_px = N * self.cell_size + 2 * self.margin

        top = tk.Frame(self.root)
        top.pack(padx=10, pady=10, fill="x")

        self.info_label = tk.Label(
            top,
            text=self._format_info("Hazır", self.initial_state, 0, compute_attacks(self.initial_state), 0),
            justify="left",
            anchor="w",
            font=("Arial", 11),
        )
        self.info_label.pack(fill="x")

        btns = tk.Frame(self.root)
        btns.pack(padx=10, pady=(0, 10), fill="x")

        self.btn_new_start = tk.Button(btns, text="Yeni Başlangıç", command=self.new_start, width=16)
        self.btn_steepest = tk.Button(btns, text="Steepest-Ascent", command=self.run_steepest, width=16)
        self.btn_stochastic = tk.Button(btns, text="Stochastic", command=self.run_stochastic, width=16)
        self.btn_random = tk.Button(btns, text="Random (Restart)", command=self.run_random_restart, width=16)

        self.btn_new_start.pack(side="left", padx=5)
        self.btn_steepest.pack(side="left", padx=5)
        self.btn_stochastic.pack(side="left", padx=5)
        self.btn_random.pack(side="left", padx=5)

        self.canvas = tk.Canvas(self.root, width=board_px, height=board_px, bg="white")
        self.canvas.pack(padx=10, pady=(0, 10))

        self.current_path: List[State] = []
        self.path_index: int = 0
        self.animating: bool = False
        self.current_status: str = "Hazır"
        self.current_restarts: int = 0

        self.draw_board(self.initial_state)

    # -------- ZAMAN TABANLI SEED / RNG --------
    def _make_time_seed(self) -> int:
        """
        Zaman tabanlı seed üret.
        time.time_ns + time.perf_counter_ns karışımı:
        - tıklamalar arası aynı çıkma ihtimalini iyice düşürür.
        """
        return (time.time_ns() ^ (time.perf_counter_ns() << 1)) & ((1 << 64) - 1)

    def _time_rng(self) -> random.Random:
        """
        Her çalıştırmada yeni seed ile RNG üret.
        Böylece Random-Restart ve Stochastic her tıklamada farklı akar.
        """
        seed = self._make_time_seed()
        # çok nadir aynı seed olursa diye (peş peşe aynı nanosaniye)
        if self.last_run_seed is not None and seed == self.last_run_seed:
            seed = (seed + 1) & ((1 << 64) - 1)
        self.last_run_seed = seed
        return random.Random(seed)

    # -------- BAŞLANGIÇ ÜRETİMİ --------
    def _make_new_initial_state(self):
        """
        Başlangıç tahtasını da zamanla üret.
        """
        self.start_seed = self._make_time_seed()
        init_rng = random.Random(self.start_seed)
        self.initial_state = random_state(N, init_rng)

    # -------- UI YAZISI --------
    def _format_info(self, status: str, state: State, steps: int, attacks: int, restarts: int) -> str:
        run_seed_str = str(self.last_run_seed) if self.last_run_seed is not None else "-"
        return (
            f"Durum: {status}\n"
            f"Adım: {steps} | Çakışma(attack): {attacks} | Restart: {restarts}\n"
            f"Başlangıç Seed (time): {self.start_seed}\n"
            f"Run Seed (time): {run_seed_str}\n"
            f"Başlangıç (sütun->satır): {self.initial_state}\n"
            f"Anlık (sütun->satır): {state}"
        )

    def set_buttons_enabled(self, enabled: bool):
        st = "normal" if enabled else "disabled"
        self.btn_new_start.config(state=st)
        self.btn_steepest.config(state=st)
        self.btn_stochastic.config(state=st)
        self.btn_random.config(state=st)

    def draw_board(self, state: State):
        self.canvas.delete("all")

        for r in range(N):
            for c in range(N):
                x1 = self.margin + c * self.cell_size
                y1 = self.margin + r * self.cell_size
                x2 = x1 + self.cell_size
                y2 = y1 + self.cell_size
                fill = "#f0d9b5" if (r + c) % 2 == 0 else "#b58863"
                self.canvas.create_rectangle(x1, y1, x2, y2, fill=fill, outline="black")

        for col in range(N):
            row = state[col]
            cx = self.margin + col * self.cell_size + self.cell_size // 2
            cy = self.margin + row * self.cell_size + self.cell_size // 2
            self.canvas.create_text(cx, cy, text="♛", font=("Arial", 28, "bold"))

    def animate_path(self, result: HCResult, label_status: str):
        self.current_path = result.path
        self.path_index = 0
        self.animating = True
        self.current_status = label_status
        self.current_restarts = result.restarts
        self.set_buttons_enabled(False)
        self._animate_step(result)

    def _animate_step(self, result: HCResult):
        if not self.animating:
            return

        if self.path_index >= len(self.current_path):
            final_state = self.current_path[-1]
            final_attacks = compute_attacks(final_state)
            self.info_label.config(
                text=self._format_info(self.current_status, final_state, result.steps, final_attacks, result.restarts)
            )
            self.set_buttons_enabled(True)
            self.animating = False
            return

        state = self.current_path[self.path_index]
        attacks = compute_attacks(state)
        self.draw_board(state)

        live_status = "ÇALIŞIYOR..." if self.path_index < len(self.current_path) - 1 else self.current_status
        self.info_label.config(
            text=self._format_info(live_status, state, self.path_index, attacks, self.current_restarts)
        )

        self.path_index += 1
        self.root.after(180, lambda: self._animate_step(result))

    # -------- Yeni Başlangıç Butonu --------
    def new_start(self):
        if self.animating:
            return
        self._make_new_initial_state()
        self.draw_board(self.initial_state)
        self.info_label.config(
            text=self._format_info(
                "Hazır (başlangıç değişti)",
                self.initial_state,
                0,
                compute_attacks(self.initial_state),
                0
            )
        )

    # -------- Algoritma Butonları --------
    def run_steepest(self):
        rng = self._time_rng()  # steepest random kullanmıyor ama run seed güncellensin diye
        res = steepest_ascent_hc(self.initial_state, self.max_steps, rng)
        status = "ÇÖZÜM" if res.attacks == 0 else "BİTTİ (local optimum / limit)"
        self.animate_path(res, status)

    def run_stochastic(self):
        rng = self._time_rng()
        res = stochastic_hc(self.initial_state, self.max_steps, rng)
        status = "ÇÖZÜM" if res.attacks == 0 else "BİTTİ (local optimum / limit)"
        self.animate_path(res, status)

    def run_random_restart(self):
        rng = self._time_rng()

        # Random-Restart'ta "Restart sayısı hep aynı" görünüyorsa bunun sebebi çoğunlukla:
        # r=0'da (initial_state ile) zaten çözüm bulmasıdır -> restart=0 kalır.
        #
        # Bunu engellemek ve her basışta gerçekten farklı davranış görmek için,
        # Random (Restart)'a basınca başlangıcı da (r=0 denemesi) zamanla random yapıyoruz.
        self.initial_state = random_state(N, rng)

        res = random_restart_hc(
            self.initial_state,
            max_restarts=self.max_restarts,
            max_steps_per_restart=self.max_steps_per_restart,
            rng=rng
        )
        status = "ÇÖZÜM" if res.attacks == 0 else "BİTTİ (restart bitti / çözüm yok)"
        self.animate_path(res, status)

    def run(self):
        self.root.mainloop()


if __name__ == "__main__":
    EightQueensApp().run()
