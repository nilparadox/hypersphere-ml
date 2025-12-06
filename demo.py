import numpy as np
import pandas as pd
from hypersphere_ml import HyperSphere


def main():
    # 1. Create a fake dataset: 200 points in 5D
    X = np.random.randn(200, 5)
    df = pd.DataFrame(X, columns=[f"f{i}" for i in range(5)])

    # 2. Fit hypersphere
    hs = HyperSphere(normalize=True).fit(df)
    info = hs.summary()

    print("=== HyperSphere summary ===")
    print(f"Dimensions     : {info['n_dims']}")
    print(f"Points         : {info['n_points']}")
    print(f"Radius         : {info['radius']:.4f}")
    print(f"Center (first 3 dims): {info['center'][:3]}")

    # 3. Create some test points
    X_test = np.random.randn(5, 5)
    dist = hs.distance(X_test)

    print("\nDistances of 5 random test points:")
    for i, d in enumerate(dist, start=1):
        print(f"  Point {i}: {d:.4f}")

    # 4. Optional: show 2D visualization
    try:
        hs.plot_2d(df, title="Hypersphere demo: PCA projection")
    except Exception as e:
        print("\nCould not show plot (maybe no GUI backend):", e)


if __name__ == "__main__":
    main()

