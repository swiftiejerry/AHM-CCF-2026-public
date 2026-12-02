import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import json
import os

FIGURES_DIR = os.path.join(os.path.dirname(__file__), '..', 'paper', 'latex', 'figures')
os.makedirs(FIGURES_DIR, exist_ok=True)

def fig_horizon():
    configs = ['full_ahm', 'no_memory', 'static_hierarchy', 'flat_retrieval']
    h20 = [0.3713, 0.7275, 0.3150, 0.2538]
    h30 = [0.5200, 0.9863, 0.4588, 0.2988]
    h40 = [0.5950, 1.0000, 0.5325, 0.3300]

    x = np.arange(len(configs))
    width = 0.25

    fig, ax = plt.subplots(figsize=(8, 5))
    bars1 = ax.bar(x - width, h20, width, label='H20', color='#4C72B0')
    bars2 = ax.bar(x, h30, width, label='H30', color='#DD8452')
    bars3 = ax.bar(x + width, h40, width, label='H40', color='#55A868')

    ax.set_ylabel('Success Rate')
    ax.set_title('Horizon-Dependent Success Rates (g15 shuffled-goal, 8 seeds)')
    ax.set_xticks(x)
    ax.set_xticklabels(configs, rotation=15, ha='right')
    ax.set_ylim(0, 1.1)
    ax.legend()
    ax.axhline(y=1.0, color='gray', linestyle='--', alpha=0.3)

    for bars in [bars1, bars2, bars3]:
        for bar in bars:
            height = bar.get_height()
            ax.annotate(f'{height:.2f}',
                        xy=(bar.get_x() + bar.get_width() / 2, height),
                        xytext=(0, 3), textcoords="offset points",
                        ha='center', va='bottom', fontsize=7)

    fig.tight_layout()
    path = os.path.join(FIGURES_DIR, 'fig_horizon.pdf')
    fig.savefig(path, format='pdf')
    plt.close(fig)
    print(f'Saved: {path}')

def fig_tier_selection():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

    g11_semantic = 10870
    g11_episodic = 1226
    g8_semantic = 10339
    g8_episodic = 541

    categories = ['Semantic', 'Episodic']
    colors = ['#4C72B0', '#DD8452']

    ax1.bar(categories, [g11_semantic, g11_episodic], color=colors)
    ax1.set_title('g11 corner-to-corner\n(Sem:Epi = 8.87:1)')
    ax1.set_ylabel('Tier Selections')
    for i, v in enumerate([g11_semantic, g11_episodic]):
        ax1.text(i, v + 200, str(v), ha='center', fontsize=9)

    ax2.bar(categories, [g8_semantic, g8_episodic], color=colors)
    ax2.set_title('g8 shuffled-goal\n(Sem:Epi = 19.11:1)')
    ax2.set_ylabel('Tier Selections')
    for i, v in enumerate([g8_semantic, g8_episodic]):
        ax2.text(i, v + 200, str(v), ha='center', fontsize=9)

    fig.suptitle('Semantic vs Episodic Tier Selections (full_ahm, Stage 3C, 4 seeds)', fontsize=11)
    fig.tight_layout()
    path = os.path.join(FIGURES_DIR, 'fig_tier_selection.pdf')
    fig.savefig(path, format='pdf')
    plt.close(fig)
    print(f'Saved: {path}')

def fig_mgar_h20():
    fig, ax = plt.subplots(figsize=(8, 6))

    data = [
        ('full_ahm\nS2 g11', 0.6010, 0.1700),
        ('no_memory\nS2 g11', 0.0000, 0.3463),
        ('full_ahm\nS3C g11', 0.809, 0.0125),
        ('no_memory\nS3C g11', 0.0000, 0.6450),
        ('full_ahm\nS3C g8', 0.809, 0.3425),
        ('no_memory\nS3C g8', 0.0000, 1.0000),
    ]

    labels = [d[0] for d in data]
    mgars = [d[1] for d in data]
    h20s = [d[2] for d in data]

    colors = ['#4C72B0' if 'full_ahm' in l else '#DD8452' for l in labels]

    scatter = ax.scatter(mgars, h20s, c=colors, s=120, zorder=5, edgecolors='black', linewidths=0.5)

    for i, label in enumerate(labels):
        ax.annotate(label, (mgars[i], h20s[i]),
                    textcoords="offset points", xytext=(8, 5), fontsize=7)

    ax.set_xlabel('MGAR (Memory-Guided Action Rate)')
    ax.set_ylabel('H20 Success Rate')
    ax.set_title('MGAR vs H20: Memory Guidance Is Counterproductive')
    ax.set_xlim(-0.05, 1.0)
    ax.set_ylim(-0.05, 1.1)

    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], marker='o', color='w', markerfacecolor='#4C72B0', markersize=10, label='full_ahm'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='#DD8452', markersize=10, label='no_memory'),
    ]
    ax.legend(handles=legend_elements, loc='upper right')

    ax.axhline(y=0.5, color='gray', linestyle='--', alpha=0.2)
    ax.axvline(x=0.5, color='gray', linestyle='--', alpha=0.2)

    fig.tight_layout()
    path = os.path.join(FIGURES_DIR, 'fig_mgar_h20.pdf')
    fig.savefig(path, format='pdf')
    plt.close(fig)
    print(f'Saved: {path}')

if __name__ == '__main__':
    fig_horizon()
    fig_tier_selection()
    fig_mgar_h20()
    print('All figures generated.')
