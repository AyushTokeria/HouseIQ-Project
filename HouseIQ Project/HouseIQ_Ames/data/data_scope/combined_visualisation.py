import subprocess
import sys
import os
import math
import matplotlib.pyplot as plt
import matplotlib.image as mpimg

script_dir = os.path.dirname(__file__)
scope_figs_dir = os.path.join(script_dir, "scope_figs")

# Run plot_generation.py to generate individual plots
print("Running plot_generation.py ...")
subprocess.run([sys.executable, os.path.join(script_dir, "plot_generation.py")], check=True)

# Load all generated PNGs
image_paths = sorted([
    os.path.join(scope_figs_dir, f)
    for f in os.listdir(scope_figs_dir)
    if f.endswith(".png")
])

n = len(image_paths)
cols = 8
rows = math.ceil(n / cols)

print(f"Combining {n} plots into one image ({rows} rows x {cols} cols) ...")

fig, axes = plt.subplots(rows, cols, figsize=(cols * 3, rows * 2.5))
axes = axes.flatten()

for i, path in enumerate(image_paths):
    img = mpimg.imread(path)
    axes[i].imshow(img)
    axes[i].axis("off")

for j in range(i + 1, len(axes)):
    axes[j].axis("off")

fig.tight_layout(pad=0.5)
combined_path = os.path.join(script_dir, "all_features_combined.png")
fig.savefig(combined_path, dpi=80)
plt.close(fig)

print(f"Combined image saved to: {combined_path}")

# Combined image of 4 selected features
selected = ["LotArea", "MSSubClass", "LotFrontage", "PoolArea"]
fig2, axes2 = plt.subplots(2, 2, figsize=(14, 10))
axes2 = axes2.flatten()

for i, feature in enumerate(selected):
    path = os.path.join(scope_figs_dir, f"{feature}.png")
    img = mpimg.imread(path)
    axes2[i].imshow(img)
    axes2[i].axis("off")
    axes2[i].set_title(feature, fontsize=12)

fig2.suptitle("Selected Features vs SalePrice", fontsize=14)
fig2.tight_layout()
selected_path = os.path.join(script_dir, "selected_features_combined.png")
fig2.savefig(selected_path, dpi=100)
plt.close(fig2)

print(f"Selected features image saved to: {selected_path}")
