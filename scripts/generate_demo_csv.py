import csv
import math
import os
import random


def main():
    random.seed(42)
    n = 5000

    out_path = os.path.join(os.path.dirname(__file__), "..", "data", "demo_nonlinear.csv")
    out_path = os.path.abspath(out_path)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["x1", "x2", "x3", "x4", "x5", "x6", "x7", "x8", "y"])
        for i in range(n):
            x1 = random.uniform(-2.5, 2.5)
            x2 = random.uniform(-2.0, 2.0)
            x3 = random.uniform(-1.5, 1.5)
            x4 = random.uniform(-2.5, 2.5)
            x5 = random.uniform(-2.5, 2.5)
            x6 = random.uniform(-2.0, 2.0)
            x7 = random.uniform(-1.0, 1.0)
            x8 = random.uniform(-3.0, 3.0)

            y = (
                0.7 * math.sin(x1)
                + 0.35 * (x2 ** 2)
                - 0.4 * x3
                + 0.25 * x4 * x5
                + 0.2 * math.cos(x6)
                + 0.3 * math.exp(-x7 * x7)
                + 0.1 * x8
                + 0.2 * random.gauss(0, 1)
            )
            writer.writerow([
                f"{x1:.6f}",
                f"{x2:.6f}",
                f"{x3:.6f}",
                f"{x4:.6f}",
                f"{x5:.6f}",
                f"{x6:.6f}",
                f"{x7:.6f}",
                f"{x8:.6f}",
                f"{y:.6f}"
            ])

    print(f"Wrote {n} rows to {out_path}")


if __name__ == "__main__":
    main()
