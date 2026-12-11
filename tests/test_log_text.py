from trcore.io.matrix import read_matrix
from trcore.steps import shift_time
from trgui.log_text import log_text


def test_chinese_presentation_preserves_core_log(tmp_path):
    p = tmp_path / 'times in ps.csv'
    p.write_text('Delay (ps),500,600\n0,1,2\n1,2,3\n')
    ds = read_matrix(p)
    assert '已导入矩阵 times in ps.csv' in log_text(ds.log[-1])
    shifted = shift_time(ds, 0.125)
    assert shifted.log[-1] == 'Time zero moved to 0.125 ps'
    assert log_text(shifted.log[-1]) == '时间零点移至 0.125 ps'
    assert log_text('future message') == 'future message'


def test_conditional_diagnostics():
    assert '2 列' in log_text("Subtracted the mean of the delays up to -0.5 ps before each column's t0 (0–3 delays per column, per round); 2 column(s) had none and were left as they were")
    assert '已跳过' in log_text('apply_response: skipped (not for TA)')
    assert '各轮等权' in log_text('Round average: rounds pooled by round (equal weight); frames per point 0–5')


def test_every_step_log_has_a_translation(tmp_path):
    """Each step with its default parameters, on synthetic Kerr (TRPL) and matrix (TA) data, writes a log line
    the GUI translates: a change of wording in trcore must come with its translation, not fall back silently."""
    from tests.test_core import _fake_kerr
    from trcore.io.kerr_h5 import read_kerr
    from trcore.steps import STEPS, Recipe
    from trgui.session import DEFAULT_TEMPLATES

    kerr = read_kerr(_fake_kerr(tmp_path / 'k.h5', rounds=3, response=True))
    p = tmp_path / 'ta.csv'
    rows = ['Delay (ps),' + ','.join(str(w) for w in range(500, 521, 4))]
    rows += [f'{t},' + ','.join(f'{(t > 0) * (1 + w / 1000):.4f}' for w in range(500, 521, 4))
             for t in (-2, -1, -0.5, 0, 0.5, 1, 2, 5, 10, 20)]
    p.write_text('\n'.join(rows) + '\n')
    ta = read_matrix(p)
    untranslated = []
    for ds in (kerr, ta):
        lines = [ds.log[-1]]
        for name, s in STEPS.items():
            params = dict(s.defaults)
            if name == 'mask_wavelengths':
                params['ranges'] = [[float(ds.wl[1]), float(ds.wl[2])]]
            if name == 'chirp':
                params['reference'] = float(ds.wl.mean())
            out = Recipe().add(name, **params).apply(ds)
            lines += list(out.log[len(ds.log):])
        for recipe in DEFAULT_TEMPLATES.values():
            out = recipe.apply(ds)
            lines += list(out.log[len(ds.log):])
        untranslated += [line for line in lines if log_text(line) == line]
    assert not untranslated, untranslated
