"""Preprocess panel: choice boxes fit the panel; 「这一步做了什么」 compares the options and follows the form before 应用."""
import time

import numpy as np
from PySide6.QtWidgets import QComboBox, QLineEdit

from trcore.model import Dataset
from trgui.app import make_app
from trgui.mainwindow import MainWindow
from trgui.step_help import explain
from trgui.widgets import ParamForm


def _settle(app, seconds=0.5):
    end = time.time() + seconds
    while time.time() < end:
        app.processEvents()


def test_choice_boxes_shrink_with_the_panel():
    app = make_app([])
    form = ParamForm(); form.build('round_average', {'weighting': 'frames', 'saturation': 'window'})
    combos = form.findChildren(QComboBox)
    assert len(combos) == 2
    for c in combos:
        assert c.minimumSizeHint().width() < 160            # no longer the width of the longest option
        assert c.view().minimumWidth() >= c.view().sizeHintForColumn(0)   # the open list stays readable


def test_round_average_explains_options_and_the_data():
    t = np.linspace(0, 5, 6); wl = np.linspace(500, 600, 20)
    data = np.ones((3, 6, 20))
    sat = np.zeros((3, 6, 20), bool); sat[1, 2, 5] = True
    ds = Dataset(t=t, wl=wl, data=data, kind='TRPL', round_used=np.ones(3, bool),
                 aux={'frame_counts': np.array([[3] * 6, [1] * 6, [2] * 6]), 'saturated': sat})
    html = explain('round_average', {'weighting': 'rounds', 'saturation': 'window'}, ds)
    assert '<b>按轮等权</b>（当前）' in html and '<b>按窗口（Kerr Studio）</b>（当前）' in html
    assert '○ 按帧（Kerr Studio）' in html and '○ 只去饱和像素' in html
    assert '1–3' in html and '会有差别' in html                  # frame counts differ
    assert '1 个（轮 × 延时）含饱和像素' in html
    same = explain('round_average', {}, ds.with_(aux={'frame_counts': np.ones((3, 6))}))
    assert '两种合并方式结果相同' in same and '没有饱和点' in same


def test_explanation_and_preview_follow_the_form_before_apply(tmp_path):
    app = make_app([])
    win = MainWindow()
    path = tmp_path / 's.csv'
    path.write_text('Delay (ps),500,550,600,650,700\n-1,1,2,3,2,1\n0,2,3,4,3,2\n1,3,4,5,4,3\n10,2,4,8,4,2\n')
    try:
        win.s.add_entry(path, 'matrix', {}, 'TA-默认', {})
        win.s.set_current(0)
        win.show(); win.show_page('pre')
        pre = win.pages['pre']
        pre.select_step('despike'); pre.refresh(); _settle(app, 0.1)
        assert pre.result_cap.text() == '结果' and '6 倍当地噪声' in pre.explain.text()
        applied = pre.diag.text()
        threshold = [e for e in pre.panel.findChildren(QLineEdit) if e.isVisible() and e.text() == '6'][0]
        threshold.setText('3')
        _settle(app)
        assert '3 倍当地噪声' in pre.explain.text()
        assert '预览' in pre.result_cap.text() and '阈值 3 倍局部噪声' in pre.diag.text()
        assert win.s.step_values('despike')['threshold'] == 6.0          # nothing stored until 应用
        threshold.setText('x')
        _settle(app)
        assert '参数有误' in pre.diag.text()
        threshold.setText('6')
        _settle(app)
        assert pre.result_cap.text() == '结果' and pre.diag.text() == applied
    finally:
        win.s.dirty = False
        win.close(); win.deleteLater(); app.processEvents()
