"""Gated recurrent unit (GRU) sequence memory lab, from scratch.

The GRU simplifies the LSTM to two gates:

    z = sigmoid(W_z [x, h] + b_z)          update gate
    r = sigmoid(W_r [x, h] + b_r)          reset gate
    n = tanh   (W_n [x, r * h] + b_n)      candidate state
    h = (1 - z) * h_prev + z * n           interpolation

When z is near 0 the previous hidden state is carried forward almost
unchanged, which is how a GRU remembers over long lags; when z is near
1 the state is overwritten by the candidate.  The recurrent weights are
fixed (reservoir style, update-gate bias set negative so memory is the
default) and a ridge-regression readout on the final hidden state is
trained in closed form.

Demo: classify sequences by the sign of a signal shown only at t=0,
then buried under distractor noise for a variable lag.  Accuracy is
reported for lags 5/15/30/60 to show how memory degrades with distance.
A next-step prediction check and a gate trace are included too.
Standard library only.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

Vector = list[float]
Matrix = list[list[float]]


def sigmoid(value: float) -> float:
    """Numerically stable logistic sigmoid."""
    if value >= 0:
        return 1.0 / (1.0 + math.exp(-value))
    exp_v = math.exp(value)
    return exp_v / (1.0 + exp_v)


@dataclass
class GRUGates:
    """Gate values from one GRU step, kept for inspection."""
    update: Vector
    reset: Vector
    candidate: Vector


class GRUCell:
    """A single GRU cell with explicit update/reset gates."""

    def __init__(self, input_dim: int, hidden_dim: int,
                 seed: int = 8) -> None:
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        rng = random.Random(seed)
        fan_in = input_dim + hidden_dim
        scale = 1.0 / math.sqrt(fan_in)

        def weights() -> Matrix:
            return [[rng.gauss(0.0, scale) for _ in range(fan_in)]
                    for _ in range(hidden_dim)]

        self.w_update = weights()
        self.w_reset = weights()
        self.w_candidate = weights()
        # Negative update bias => z starts small => h is mostly carried
        # forward, so the cell defaults to remembering.
        self.b_update: Vector = [-2.0] * hidden_dim
        self.b_reset: Vector = [0.0] * hidden_dim
        self.b_candidate: Vector = [0.0] * hidden_dim

    @staticmethod
    def _affine(weights: Matrix, bias: Vector, joined: Vector) -> Vector:
        return [sum(w * v for w, v in zip(row, joined)) + b
                for row, b in zip(weights, bias)]

    def step(self, x: Vector, h: Vector) -> tuple[Vector, GRUGates]:
        """Advance one time step; returns (h_new, gates)."""
        joined = list(x) + list(h)
        update = [sigmoid(v) for v in
                  self._affine(self.w_update, self.b_update, joined)]
        reset = [sigmoid(v) for v in
                 self._affine(self.w_reset, self.b_reset, joined)]
        # The reset gate decides how much of h the candidate may see.
        gated_h = [r * value for r, value in zip(reset, h)]
        candidate = [math.tanh(v) for v in self._affine(
            self.w_candidate, self.b_candidate, list(x) + gated_h)]
        h_new = [(1.0 - z) * old + z * cand
                 for z, old, cand in zip(update, h, candidate)]
        return h_new, GRUGates(update, reset, candidate)

    def run(self, sequence: list[Vector]
            ) -> tuple[list[Vector], list[GRUGates]]:
        """Run a whole sequence from a zero hidden state."""
        h: Vector = [0.0] * self.hidden_dim
        states: list[Vector] = []
        all_gates: list[GRUGates] = []
        for x in sequence:
            h, gates = self.step(x, h)
            states.append(list(h))
            all_gates.append(gates)
        return states, all_gates

    def final_state(self, sequence: list[Vector]) -> Vector:
        states, _ = self.run(sequence)
        return states[-1]


def solve_linear_system(matrix: Matrix, rhs: Vector) -> Vector:
    """Gaussian elimination with partial pivoting (small dense systems)."""
    n = len(rhs)
    aug = [list(matrix[i]) + [rhs[i]] for i in range(n)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(aug[r][col]))
        aug[col], aug[pivot] = aug[pivot], aug[col]
        divisor = aug[col][col]
        for j in range(col, n + 1):
            aug[col][j] /= divisor
        for row in range(n):
            if row != col and aug[row][col] != 0.0:
                factor = aug[row][col]
                for j in range(col, n + 1):
                    aug[row][j] -= factor * aug[col][j]
    return [aug[i][n] for i in range(n)]


def ridge_regression(features: list[Vector], targets: list[float],
                     lam: float = 1e-2) -> Vector:
    """Closed-form ridge readout: w = (X^T X + lam I)^-1 X^T y."""
    dim = len(features[0])
    xtx = [[0.0] * dim for _ in range(dim)]
    xty: Vector = [0.0] * dim
    for row, target in zip(features, targets):
        for i in range(dim):
            xty[i] += row[i] * target
            for j in range(dim):
                xtx[i][j] += row[i] * row[j]
    for i in range(dim):
        xtx[i][i] += lam
    return solve_linear_system(xtx, xty)


def predict(weights: Vector, features: Vector) -> float:
    return sum(w * v for w, v in zip(weights, features))


def make_sequence(label: int, lag: int, rng: random.Random) -> list[Vector]:
    """Signal (+/-1) at t=0 on channel 0, then distractor noise.

    Channel 1 carries random pulses throughout so the cell cannot rely
    on 'everything after t=0 is zero' -- it must actually retain the
    first channel's sign in its hidden state.
    """
    sequence = [[float(label), rng.uniform(-0.3, 0.3)]]
    for _ in range(lag):
        sequence.append([rng.uniform(-0.25, 0.25),
                         rng.uniform(-0.5, 0.5)])
    return sequence


def classification_demo() -> None:
    """Accuracy of recalling the t=0 sign after increasing lags."""
    print("--- Demo 1: sequence classification vs memory lag ---")
    print("task: report sign of the t=0 signal after `lag` noisy steps")
    for lag in (5, 15, 30, 60):
        rng = random.Random(1234 + lag)
        cell = GRUCell(input_dim=2, hidden_dim=16, seed=8)
        train_x: list[Vector] = []
        train_y: list[float] = []
        test_x: list[Vector] = []
        test_y: list[int] = []
        for trial in range(200):
            label = 1 if trial % 2 == 0 else -1
            sequence = make_sequence(label, lag, rng)
            row = cell.final_state(sequence) + [1.0]
            if trial < 140:
                train_x.append(row)
                train_y.append(float(label))
            else:
                test_x.append(row)
                test_y.append(label)
        weights = ridge_regression(train_x, train_y)
        scores = [predict(weights, row) for row in test_x]
        correct = sum(1 for s, y in zip(scores, test_y)
                      if (s >= 0) == (y > 0))
        mae = sum(abs(s - y) for s, y in zip(scores, test_y)) / len(test_y)
        print(f"  lag={lag:4d}  test accuracy={correct / len(test_y) * 100:5.1f}%"
              f"  score MAE={mae:.3f}  (chance = 50.0%)")


def next_step_demo() -> None:
    """Next-step prediction of a two-frequency signal from h_t."""
    print("\n--- Demo 2: next-step signal prediction ---")
    cell = GRUCell(input_dim=1, hidden_dim=16, seed=8)
    series = [math.sin(0.12 * t) + 0.4 * math.cos(0.031 * t)
              for t in range(900)]
    states, gates = cell.run([[v] for v in series])
    split = 600
    weights = ridge_regression([h + [1.0] for h in states[:split]],
                               series[1:split + 1], lam=1e-3)
    predictions = [predict(weights, h + [1.0]) for h in states[split:-1]]
    targets = series[split + 1:]
    rmse = math.sqrt(sum((p - t) ** 2 for p, t in zip(predictions, targets))
                     / len(targets))
    persistence = math.sqrt(
        sum((series[split + i] - t) ** 2 for i, t in enumerate(targets))
        / len(targets))
    print(f"  GRU readout RMSE : {rmse:.4f}")
    print(f"  persistence RMSE : {persistence:.4f}")
    avg = lambda values: sum(values) / len(values)  # noqa: E731
    print(f"  mean update gate : {avg([avg(g.update) for g in gates]):.3f} "
          "(small = state mostly carried forward)")
    print(f"  mean reset gate  : {avg([avg(g.reset) for g in gates]):.3f}")


def gate_trace_demo() -> None:
    """Per-step gates for a signal followed by blank steps."""
    print("\n--- Demo 3: gate trace (signal, then blanks) ---")
    cell = GRUCell(input_dim=2, hidden_dim=4, seed=4)
    sequence = [[1.0, 0.0]] + [[0.0, 0.0]] * 4
    h: Vector = [0.0] * 4
    fmt = lambda v: "[" + " ".join(f"{n:+.2f}" for n in v) + "]"  # noqa: E731
    for t, x in enumerate(sequence):
        h, gates = cell.step(x, h)
        print(f"  t={t} update={fmt(gates.update)} reset={fmt(gates.reset)}")
        print(f"       hidden={fmt(h)}")


def main() -> None:
    print("=== GRU Sequence Memory Lab ===")
    print("equations: z,r = sigmoid gates; n = tanh candidate;")
    print("           h = (1-z)*h_prev + z*n\n")
    classification_demo()
    next_step_demo()
    gate_trace_demo()
    print("\nTakeaway: with two gates instead of the LSTM's three, the GRU "
          "still interpolates between remembering and overwriting, so "
          "early signals survive long noisy lags.")


if __name__ == "__main__":
    main()
