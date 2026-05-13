"""
Publication-quality figure generation for stress-strain analysis results.
"""

import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D

# Style consistent with AGU/Elsevier figure guidelines
plt.rcParams.update({
    'font.family':      'serif',
    'font.size':        11,
    'axes.labelsize':   12,
    'axes.titlesize':   13,
    'legend.fontsize':  10,
    'xtick.direction':  'in',
    'ytick.direction':  'in',
    'axes.linewidth':   0.8,
    'lines.linewidth':  1.5,
    'figure.dpi':       150,
})

REGIME_COLORS = {
    'brittle':     '#d62728',
    'semi-brittle':'#ff7f0e',
    'ductile':     '#2ca02c',
}


def plot_stress_strain(strain, stress, params, classification, label='',
                       save_path=None, show=False):
    """
    Plot annotated stress-strain curve with key mechanical parameters marked.

    Annotations: elastic modulus line, yield point (0.2% offset),
    UCS/UTS, failure point, regime colour-coding.
    """
    fig, ax = plt.subplots(figsize=(7, 5))
    regime = classification['regime']
    color  = REGIME_COLORS.get(regime, '#1f77b4')

    # Main curve
    ax.plot(strain * 100, stress, color=color, lw=1.8,
            label=f"{label} ({regime})" if label else regime)

    E          = params['elastic_modulus_MPa']
    intercept  = params['intercept']
    yield_idx  = params['yield_idx']
    peak_idx   = params['peak_idx']
    fail_idx   = params['fail_idx']

    # Elastic modulus line
    e_end = strain[min(yield_idx + 5, len(strain) - 1)]
    e_pts = np.linspace(0, e_end, 50)
    ax.plot(e_pts * 100, E * e_pts + intercept, 'k--', lw=1.0,
            label=f'E = {E/1000:.1f} GPa')

    # 0.2% offset line
    offset = 0.002
    off_pts = np.linspace(0, strain[peak_idx], 60)
    ax.plot((off_pts + offset) * 100, E * off_pts + intercept,
            color='grey', lw=0.9, ls=':', label='0.2% offset')

    # Key points
    ax.scatter(strain[yield_idx] * 100, stress[yield_idx],
               s=60, zorder=5, color='royalblue', label='Yield point')
    ax.scatter(strain[peak_idx] * 100, stress[peak_idx],
               s=80, zorder=5, marker='^', color='darkorange', label='Peak strength')
    ax.scatter(strain[fail_idx] * 100, stress[fail_idx],
               s=80, zorder=5, marker='x', color='crimson', lw=2,
               label='Failure point')

    # Shaded elastic region
    ax.axvspan(0, strain[yield_idx] * 100, alpha=0.07, color='steelblue')

    ax.set_xlabel('Axial Strain (%)')
    ax.set_ylabel('Axial Stress (MPa)')
    title_label = label if label else 'Sample'
    ax.set_title(f'{title_label} — {regime.capitalize()} failure regime')
    ax.legend(loc='upper right', framealpha=0.85)
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)
    ax.grid(True, alpha=0.3, lw=0.5)

    fig.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
        fig.savefig(save_path, bbox_inches='tight')
    if show:
        plt.show()
    plt.close(fig)
    return fig


def plot_energy_diagram(strain, stress, params, classification,
                        label='', save_path=None, show=False):
    """
    Plot fracture energy diagram: area under curve split into elastic and
    inelastic (plastic) energy components.
    """
    fig, ax = plt.subplots(figsize=(6, 4.5))
    fail_idx = params['fail_idx']
    yield_idx = params['yield_idx']

    s_plot = strain[:fail_idx + 1] * 100
    sig_plot = stress[:fail_idx + 1]

    # Total area
    ax.fill_between(s_plot, sig_plot, alpha=0.25,
                    color=REGIME_COLORS.get(classification['regime'], 'grey'),
                    label='Total fracture energy')

    # Elastic portion
    s_el = strain[:yield_idx + 1] * 100
    sig_el = stress[:yield_idx + 1]
    ax.fill_between(s_el, sig_el, alpha=0.45, color='steelblue',
                    label='Elastic energy')

    ax.plot(s_plot, sig_plot,
            color=REGIME_COLORS.get(classification['regime'], 'k'), lw=1.8)

    W_total  = classification['energy_to_fracture_MPa']
    W_e      = classification['elastic_energy_MPa']
    W_p      = W_total - W_e

    ax.set_xlabel('Axial Strain (%)')
    ax.set_ylabel('Stress (MPa)')
    ax.set_title(f'{label} — Energy Breakdown' if label else 'Energy Breakdown')
    ax.legend(loc='upper right', framealpha=0.9)

    textstr = (f"W$_{{total}}$ = {W_total:.1f} MPa\n"
               f"W$_{{elastic}}$ = {W_e:.1f} MPa\n"
               f"W$_{{plastic}}$ = {W_p:.1f} MPa\n"
               f"Ratio W$_e$/W = {classification['energy_ratio']:.2f}")
    ax.text(0.02, 0.97, textstr, transform=ax.transAxes,
            verticalalignment='top', fontsize=9,
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.7))

    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)
    ax.grid(True, alpha=0.3, lw=0.5)
    fig.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
        fig.savefig(save_path, bbox_inches='tight')
    if show:
        plt.show()
    plt.close(fig)
    return fig


def plot_regime_boundary_map(results_list, save_path=None, show=False):
    """
    Plot failure strain vs. softening gradient scatter diagram, with regime
    boundaries overlaid.

    Parameters
    ----------
    results_list : list of dicts, each with keys:
        label, failure_strain, softening_gradient_MPa, regime
    """
    fig, ax = plt.subplots(figsize=(7, 5.5))

    for r in results_list:
        c = REGIME_COLORS.get(r['regime'], 'grey')
        ax.scatter(r['failure_strain'] * 100,
                   abs(r['softening_gradient_MPa']),
                   s=90, color=c, edgecolors='k', lw=0.6, zorder=4)
        ax.annotate(r['label'],
                    (r['failure_strain'] * 100,
                     abs(r['softening_gradient_MPa'])),
                    textcoords='offset points', xytext=(6, 4), fontsize=8)

    # Regime boundary lines
    ax.axvline(1.0, color='grey', lw=1.0, ls='--', alpha=0.7)
    ax.axvline(3.0, color='grey', lw=1.0, ls='--', alpha=0.7)
    ax.text(0.5,  ax.get_ylim()[1] * 0.9, 'Brittle',      ha='center', fontsize=9, color='#d62728')
    ax.text(2.0,  ax.get_ylim()[1] * 0.9, 'Semi-brittle', ha='center', fontsize=9, color='#ff7f0e')
    ax.text(4.5,  ax.get_ylim()[1] * 0.9, 'Ductile',      ha='center', fontsize=9, color='#2ca02c')

    # Legend patches
    patches = [mpatches.Patch(color=v, label=k.capitalize())
               for k, v in REGIME_COLORS.items()]
    ax.legend(handles=patches, loc='upper right')

    ax.set_xlabel('Failure Strain (%)')
    ax.set_ylabel('|Post-peak Softening Gradient| (MPa)')
    ax.set_title('Brittle–Ductile Regime Boundary Map')
    ax.grid(True, alpha=0.3, lw=0.5)
    fig.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
        fig.savefig(save_path, bbox_inches='tight')
    if show:
        plt.show()
    plt.close(fig)
    return fig
