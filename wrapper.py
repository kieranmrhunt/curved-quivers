"""Compare straight arrows, streamlines and curved arrows on the same field."""

import matplotlib.pyplot as plt
import numpy as np

from curved_quivers import curved_quiver


def main():
    w = 3
    y, x = np.mgrid[-w:w:100j, -w:w:100j]
    u, v = -y, x
    speed = np.hypot(u, v)
    grains, scale = 13, 1.45

    fig, axes = plt.subplots(1, 3, figsize=(14, 5), constrained_layout=True)
    for ax, title in zip(axes, ['Quiver', 'Streamplot', 'Curved quivers']):
        shading = ax.contourf(x, y, speed, levels=20, cmap='viridis', alpha=.6)
        ax.set(title=title, aspect='equal', xlim=(-w, w), ylim=(-w, w))

    # Use the same seeds and speed scale in the two quiver panels.
    centres = (np.arange(grains) + .5) * (2 * w / grains) - w
    xs, ys = np.meshgrid(centres, centres)
    straight = axes[0].quiver(xs, ys, -ys, xs, scale_units='width',
                              scale=speed.max() * grains / scale)
    axes[1].streamplot(x, y, u, v, color='k')
    curved = curved_quiver(axes[2], x, y, u, v, color='k', arrowstyle='fancy',
                           scale=scale, grains=grains)
    for ax, arrows in [(axes[0], straight), (axes[2], curved)]:
        ax.quiverkey(arrows, .45, -.12, 3, '3 units', labelpos='E')

    fig.colorbar(shading, ax=axes, label='Speed', shrink=.8)
    plt.show()


if __name__ == '__main__':
    main()
