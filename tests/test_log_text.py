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
