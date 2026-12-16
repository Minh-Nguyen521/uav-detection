#!/usr/bin/env python3
"""Shared style helpers for thesis figure scripts."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def setup_font():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
        "font.size": 10,
        "axes.titlesize": 10,
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
        "pdf.fonttype": 42,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "font.weight": "regular",
        "axes.titleweight": "regular",
    })

def panel_label(ax, s):
    ax.text(0.01, 0.98, s, transform=ax.transAxes, va="top", fontsize=11)

def illustrative(fig, loc="lower right"):
    fig.text(0.99, 0.005, "Illustrative", ha="right", va="bottom",
             fontsize=8, alpha=0.8)

CM = 1 / 2.54
WIDTH = 15 * CM
