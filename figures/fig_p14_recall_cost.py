#!/usr/bin/env python3
"""P14: Recall--cost trade-off schematic (Section 3.9.3).

Schematic, not measured: the shape of the recall--cost trade-off the
evaluation protocol reports (recall--cost curve, with the solved point
tau* anchored at its constraint-satisfying extreme). The measured curves
belong to the results chapter.
"""
from figstyle import setup_font, WIDTH, illustrative, CM
setup_font()
import numpy as np
import matplotlib.pyplot as plt

CONFIG = {
    "UNI_COST": 930.0,   # uniform 256-px tiling, measured on test-dev
    "ORACLE_FULL": 467.0,
    "SUCCESS_MAX_COST": 700.0,   # saving >= 24.8%
}

cost = np.linspace(0, CONFIG["UNI_COST"], 400)
random_cov = cost / CONFIG["UNI_COST"]
oracle_cov = np.clip((cost / CONFIG["ORACLE_FULL"]) ** 0.45, 0, 1)
oracle_cov[cost >= CONFIG["ORACLE_FULL"]] = 1.0
dat_cov = oracle_cov ** 0.62 * 0.35 + random_cov * 0.65
dat_cov = np.clip(dat_cov, 0, 1)
i_tau = np.argmin(np.abs(cost - 0.85 * CONFIG["UNI_COST"]))
tau_point = (cost[i_tau], dat_cov[i_tau])

fig, ax = plt.subplots(figsize=(WIDTH, 9 * CM))
ax.plot(cost, random_cov, color="black", lw=1.2, linestyle=":",
        label="Random-K (reference)")
ax.plot(cost, oracle_cov, color="black", lw=1.2, linestyle="--",
        label="Oracle-K (upper bound)")
ax.plot(cost, dat_cov, color="black", lw=1.6, label="DAT")
ax.axvspan(0, CONFIG["SUCCESS_MAX_COST"], color="grey", alpha=0.12)
ax.text(CONFIG["SUCCESS_MAX_COST"] / 2, 0.06,
        "success region\n(saving $\\geq$ 24.8%)", ha="center", fontsize=8.5)
ax.plot(CONFIG["UNI_COST"], 1.0, "s", color="black")
ax.annotate("uniform 256", (CONFIG["UNI_COST"], 1.0), xytext=(-72, -14),
            textcoords="offset points", fontsize=9)
ax.plot(*tau_point, "o", color="black")
ax.annotate(r"solved $\tau^{*}$", tau_point, xytext=(10, -16),
            textcoords="offset points", fontsize=9,
            arrowprops=dict(arrowstyle="->", lw=0.8))
ax.set_xlabel("Cost per frame (GFLOPs, incl. density pass)")
ax.set_ylabel("Occupied-tile recall")
ax.set_xlim(0, CONFIG["UNI_COST"] * 1.02)
ax.set_ylim(0, 1.05)
ax.grid(True, alpha=0.3)
ax.legend(loc="lower right", fontsize=8.5, frameon=False)
illustrative(fig)
fig.tight_layout()
fig.savefig("../images/recall_cost_schematic.pdf")
fig.savefig("../images/recall_cost_schematic.png", dpi=300)
print("outputs: images/recall_cost_schematic.pdf images/recall_cost_schematic.png")
