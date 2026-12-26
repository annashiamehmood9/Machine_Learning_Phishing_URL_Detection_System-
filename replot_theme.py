"""Re-draws the two charts that use the accent colour from the saved results,
so the report figures match the theme without re-training anything."""
import json, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
GREY, DARK, ACCENT = "#a39a9c", "#2b2b2b", "#6e1f2f"
plt.rcParams.update({"font.size": 10, "font.family": "DejaVu Sans"})
s = json.load(open("outputs/summary.json"))
dlab, vc_tr, vc_te = s["vc"]; sizes, lc_tr, lc_te = s["lc"]
fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
ax[0].plot(dlab, vc_tr, "o-", color=DARK, label="Training accuracy")
ax[0].plot(dlab, vc_te, "s--", color=ACCENT, label="Test accuracy")
ax[0].set_xlabel("Decision tree max depth"); ax[0].set_ylabel("Accuracy"); ax[0].legend(frameon=False)
ax[0].set_title("Validation curve (tree depth)")
ax[1].plot(sizes, lc_tr, "o-", color=DARK, label="Training accuracy")
ax[1].plot(sizes, lc_te, "s--", color=ACCENT, label="Validation accuracy")
ax[1].set_xlabel("Training rows"); ax[1].set_title("Learning curve (Random Forest)"); ax[1].legend(frameon=False)
for a in ax: a.spines[["top", "right"]].set_visible(False); a.grid(alpha=.3)
fig.tight_layout(); fig.savefig("figures/fit_curves.png", dpi=200); plt.close(fig)
r = pd.read_csv("outputs/activity1_results.csv").set_index("Algorithm")[["Accuracy", "Recall", "F1"]]
ax = r.plot.bar(figsize=(7.5, 3.6), color=["#6e1f2f", "#b9a9ac", "#2b2b2b"], rot=0, width=.75)
ax.set_ylim(0.7, 1.0); ax.set_title("Healthcare demo: test scores per algorithm"); ax.legend(frameon=False, ncol=3)
ax.spines[["top", "right"]].set_visible(False); ax.grid(axis="y", alpha=.3)
plt.tight_layout(); plt.savefig("figures/activity1_chart.png", dpi=200)
