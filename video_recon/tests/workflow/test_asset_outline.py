"""asset_fit.outline: a part of the outline off the image while the rest fits."""
import numpy as np

from obj_retarget.asset_fit.outline import MISFIT, misfit


def test_a_leg_too_long_sticks_out_by_its_excess_and_a_person_hides_what_it_covers():
    mask = np.zeros((200, 200), bool); mask[40:120, 40:160] = True          # the object the image shows
    rendered = mask.copy(); rendered[120:140, 50:60] = True                  # the mesh: one leg 20 px too long
    row, (stick, miss) = misfit(rendered, mask, np.zeros_like(mask))
    assert 18 <= row['stick_px'] <= 21 and row['miss_px'] == 0. and stick.sum() == 200 and not miss.any()
    assert row['share'] > MISFIT and abs(row['share'] - row['stick_px'] / row['diagonal_px']) < 1e-3
    person = np.zeros_like(mask); person[115:150, 45:65] = True              # a person in front of that leg: unknown
    hidden, _ = misfit(rendered, mask, person)
    assert hidden['stick_px'] == 0.
    short = mask.copy(); short[100:120, 140:160] = False                    # the mesh misses a corner the image shows
    row, (_, miss) = misfit(short, mask, np.zeros_like(mask))
    assert row['stick_px'] == 0. and row['miss_px'] > 5 and miss.sum() == 400
