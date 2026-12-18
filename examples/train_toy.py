"""Toy training loop: fit y = 3x + 2 with gradient descent, one exptrack run per learning rate.

    uv run python examples/train_toy.py
    uv run exptrack serve   # then open the "toy-linreg" experiment and compare the runs

Uses only the standard library, so it runs anywhere exptrack is installed.
"""

import random

import exptrack

EXPERIMENT = "toy-linreg"
LEARNING_RATES = [0.01, 0.05, 0.1, 0.5]
EPOCHS = 50


def make_data(n: int = 200, seed: int = 0) -> list[tuple[float, float]]:
    """Noisy points on y = 3x + 2 with x in [-1, 1]."""
    rng = random.Random(seed)
    points = []
    for _ in range(n):
        x = rng.uniform(-1, 1)
        points.append((x, 3 * x + 2 + rng.gauss(0, 0.1)))
    return points


def mse(w: float, b: float, data: list[tuple[float, float]]) -> float:
    return sum((w * x + b - y) ** 2 for x, y in data) / len(data)


def train(lr: float, data: list[tuple[float, float]], epochs: int = EPOCHS) -> int:
    """Run full-batch gradient descent, logging params and per-epoch loss. Returns the run id."""
    split = int(len(data) * 0.8)
    train_set, val_set = data[:split], data[split:]
    with exptrack.start_run(experiment=EXPERIMENT, name=f"lr={lr}") as run:
        run.log_params({"lr": lr, "epochs": epochs, "model": "linear"})
        w = b = 0.0
        for epoch in range(epochs):
            grad_w = sum(2 * (w * x + b - y) * x for x, y in train_set) / len(train_set)
            grad_b = sum(2 * (w * x + b - y) for x, y in train_set) / len(train_set)
            w -= lr * grad_w
            b -= lr * grad_b
            run.log_metric("train/loss", mse(w, b, train_set), step=epoch)
            run.log_metric("val/loss", mse(w, b, val_set), step=epoch)
        run.log_metric("w", w)
        run.log_metric("b", b)
        return run.id


def main() -> None:
    data = make_data()
    ids = [train(lr, data) for lr in LEARNING_RATES]
    print(f"Logged runs {ids} to experiment {EXPERIMENT!r}.")
    print(f"Compare them: uv run exptrack runs compare {' '.join(map(str, ids))}")


if __name__ == "__main__":
    main()
