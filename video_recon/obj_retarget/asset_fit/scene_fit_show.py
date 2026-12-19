"""Boards of a scene fit: each proportion fitted with every video and without a part of them, and the size each
video's rests imply (decisions.jpg), the generated and the decided shape (shape.jpg), and both outlines on every set
(poses_NN.jpg)."""
from pathlib import Path

import numpy as np

from . import show


def decision_board(path, decisions, sizes, disagree):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    panels = list(decisions.items()) + [('size', None)]
    cols = min(3, len(panels))
    rows = int(np.ceil(len(panels) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(6.2 * cols, 3.6 * rows), squeeze=False)
    for ax in axes.ravel()[len(panels):]:
        ax.axis('off')
    for ax, (name, row) in zip(axes.ravel(), panels):
        if row is None:
            names = sorted(sizes)
            for j, v in enumerate(names):
                r = sizes[v]
                color = 'red' if r['disagrees'] else 'C0'
                ax.scatter([j] * len(r['sets']), r['sets'], s=10, color=color, alpha=.6)
                ax.scatter([j], [r['factor']], s=40, color=color, marker='_')
            ax.axhline(1, color='blue', ls='--')
            ax.set_xticks(range(len(names)), names, rotation=90, fontsize=6)
            ax.set_title('size each video\'s rests imply (touching their support), x the shared size\n'
                         f"red: disagrees with the scene, left out ({', '.join(disagree) or 'none'})", fontsize=8)
            ax.set_ylabel('size (x shared)')
        else:
            full, others = row['fits'][0], row['fits'][1:]
            ax.scatter(others, np.zeros(len(others)), s=30, color='C0', alpha=.7, label='without a part of the videos')
            if np.isfinite(full):                         # a fit that failed (nan) is not drawn, the board still is
                ax.axvline(full, color='black', lw=2, label='with every video')
            ax.axvline(1, color='magenta', ls='--', label='generated')
            if row['value'] is not None and np.isfinite(row['value']):
                ax.axvline(row['value'], color='blue', label='decided (median)')
            shown = [x for x in row['fits'] + [1.] if np.isfinite(x)]
            lo, hi = min(shown), max(shown)
            ax.set_xlim(lo - .05, hi + .05)
            ax.set_yticks([])
            ax.legend(fontsize=6, loc='upper right')
            ax.set_title(f"{name}: {row['verdict']}\n{row['reason'][:110]}", fontsize=8)
            ax.set_xlabel('proportion (x generated)')
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return str(path)


def boards(out, task, sets, plan, generated, decided, fits, slices, decisions, sizes, disagree, agreement):
    out = Path(out)
    paths = [decision_board(out / 'decisions.jpg', decisions, sizes, disagree)]
    lines = [f"{name}: {row['verdict']}" + (f" x{row['value']:.3f}" if row['value'] is not None else '') +
             f" - {row['reason'][:110]}" for name, row in decisions.items()]
    for role in ('fit', 'holdout'):
        ids = [k for k, a in agreement.items() if a['role'] == role]
        if ids:
            med = lambda key: float(np.median([agreement[k][key]['iou'] for k in ids]))
            lines.append(f"{role} sets ({len(ids)}): IoU generated {med('generated'):.3f} -> decided {med('calibrated'):.3f}")
            shares = [(agreement[k]['generated'].get('faces_wrong'), agreement[k]['calibrated'].get('faces_wrong')) for k in ids]
            shares = np.array([x for x in shares if None not in x])
            if len(shares):
                lines.append(f"{role} sets: object pixels on a wrong face {np.median(shares[:, 0]):.0%} -> {np.median(shares[:, 1]):.0%}")
    lines.append(f"size disagrees with the scene: {', '.join(disagree) or 'no video'}")
    paths.append(show.shape_board(out / 'shape.jpg', np.asarray(generated.vertices), np.asarray(decided.vertices),
                                  np.asarray(generated.faces), plan.get('axis', 2), plan['parts'], lines))
    meshes = [('magenta = generated', np.asarray(generated.vertices), show.MAGENTA),
              ('blue = scene fit', np.asarray(decided.vertices), show.BLUE)]
    faces = lambda a: (f" faces {a['generated']['faces_wrong']:.0%}->{a['calibrated']['faces_wrong']:.0%} wrong"
                       if a['calibrated'].get('faces_wrong') is not None and a['generated'].get('faces_wrong') is not None else '')
    labels = {k: f"IoU {a['generated']['iou']:.3f}->{a['calibrated']['iou']:.3f}{faces(a)}" for k, a in agreement.items()}
    paths += show.pose_boards(out, 'poses', task, [s for s in sets if s['id'] in agreement], meshes, decided, fits,
                              slices, labels)
    return paths
