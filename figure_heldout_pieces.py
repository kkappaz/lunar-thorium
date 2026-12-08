"""
figure_heldout_pieces.py -- explain how the nearside "held-out" map is built.

One round of the improved test design cuts the nearside into 5 pieces (groups
of 40-deg blocks). Each piece is held out once: the model trains on the other
pieces (minus a 150 km gap) and predicts the held-out piece. Putting the 5
predicted pieces together gives a full nearside map. This is repeated 10 times
with shifted blocks, and the 10 predictions per region are averaged.

Writes output/spatial_cv/heldout_pieces.png (no model fitting, nearside only).
"""
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

import compare_models as cm
import spatial_cv_models as scv
import spatial_validation as sv

near, _, _, _ = cm.build_data()
rng = np.random.default_rng(scv.SEED + 0)          # round 1 (same as the grading tests)
lat0, lon0 = rng.uniform(0, scv.BLOCK_DEG, 2)
fold = sv.assign_folds(sv.block_ids(near, scv.BLOCK_DEG, lat0, lon0), rng)
fig, axes = plt.subplots(1, 5, figsize=(15, 3.9))
fig.subplots_adjust(wspace=0.04, top=0.86, bottom=0.2)
for f, ax in enumerate(axes):
    te = fold == f
    gap = ~te & (sv.nearest_km(near, near[te]) < scv.BUFFER_KM)
    cat = np.where(te, 1, np.where(gap, 2, 0))
    sv.category_map(ax, near, cat, [sv.COL_TRAIN, sv.COL_TEST_NEAR, sv.COL_BUF], scv.BLOCK_DEG, lat0, lon0,
                    f"Piece {f + 1} held out\n({te.mean():.0%} of nearside)")
fig.legend(handles=[Patch(color=sv.COL_TRAIN, label="Training"), Patch(color=sv.COL_TEST_NEAR, label="Held out and predicted"),
                    Patch(color=sv.COL_BUF, label="Left out: within 150 km")],
           loc="lower center", ncol=3, frameon=False, fontsize=10)
fig.suptitle("One round: each of the 5 pieces is held out once, so every nearside region gets one prediction",
             fontsize=12, y=0.99)
out = scv.OUT / "heldout_pieces.png"
fig.savefig(out, dpi=300, bbox_inches="tight")
print("saved", out)
