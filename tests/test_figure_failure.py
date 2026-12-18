"""A figure that fails keeps its reason: run_jobs appends what NatureStyle printed to 出图失败记录.txt in the
output folder, and the figures page shows each figure's reason (tooltip on 失败, red note on the page)."""
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import pytest

from trcore import export
from trgui.app import make_app
from trgui.mainwindow import MainWindow


def fake_runner(monkeypatch, *, failed=(), error='', crash=None):
    def run(cmd, **kw):
        work = Path(cmd[4])
        run_dir = work / 'run-abc'; run_dir.mkdir(parents=True)
        names = [j['name'] for j in json.loads(Path(cmd[3]).read_text(encoding='utf-8'))['jobs']]
        if crash:
            return subprocess.CompletedProcess(cmd, 1, 'Origin worker 1: starting\n', crash)
        rows = ['name,preset,status,seconds,output_base,error']
        for n in names:
            if n in failed:
                rows.append(f'{n},ta_map,failed,1.0,,"{error}"')
            else:
                rows.append(f'{n},ta_map,ok,1.0,{n},')
                for ext in ('.opju', '.png', '.pdf'):
                    (run_dir / f'{n}{ext}').write_text('x')
        (run_dir / 'batch_log.csv').write_text('\n'.join(rows) + '\n', encoding='utf-8-sig')
        line = 'TRSTUDIO_RESULT ' + json.dumps(dict(ok=not failed, failed=list(failed), run_dir=str(run_dir)))
        return subprocess.CompletedProcess(cmd, 0, f'Failed: {list(failed)}\n{line}\n', '')
    monkeypatch.setattr(export.subprocess, 'run', run)


@pytest.fixture
def plotting(tmp_path, monkeypatch):
    p = export.Plotting(tmp_path, tmp_path / 'python.exe')
    monkeypatch.setattr(p, 'problems', lambda: [])
    return p


def jobs(tmp_path, *names):
    return [export.FigureJob('ta_map', [str(tmp_path / 'a.csv')], name=n) for n in names]


def test_failed_figure_reason_is_saved_in_the_output_folder(tmp_path, monkeypatch, plotting):
    out = tmp_path / 'out'
    fake_runner(monkeypatch, failed=['bad'], error='Origin did not answer in 120 s')
    result = export.run_jobs(jobs(tmp_path, 'good', 'bad'), out, plotting)
    assert result['failed'] == ['bad'] and result['errors'] == {'bad': 'Origin did not answer in 120 s'}
    log = Path(result['log_file'])
    assert log == out.resolve() / export.FAILURE_LOG
    text = log.read_text(encoding='utf-8')
    assert '[失败] bad · ta_map · Origin did not answer in 120 s' in text and '[成功] good' in text
    reason = export.failure_reason(result, 'bad')
    assert reason.startswith('Origin did not answer in 120 s') and f'完整记录：{log}' in reason
    export.run_jobs(jobs(tmp_path, 'bad'), out, plotting)            # a later failed run is appended
    assert log.read_text(encoding='utf-8').count('=====') == 4


def test_a_crashed_runner_reports_its_last_output(tmp_path, monkeypatch, plotting):
    fake_runner(monkeypatch, crash='Traceback (most recent call last):\nRuntimeError: Origin could not start')
    result = export.run_jobs(jobs(tmp_path, 'm'), tmp_path / 'out', plotting)
    assert result['failed'] == ['m'] and result['errors'] == {}
    assert 'RuntimeError: Origin could not start' in export.failure_reason(result, 'm')
    assert 'RuntimeError: Origin could not start' in Path(result['log_file']).read_text(encoding='utf-8')


def test_a_successful_run_writes_no_record(tmp_path, monkeypatch, plotting):
    fake_runner(monkeypatch)
    out = tmp_path / 'out'
    result = export.run_jobs(jobs(tmp_path, 'm'), out, plotting)
    assert result['ok'] and 'log_file' not in result and not (out / export.FAILURE_LOG).exists()


@pytest.fixture
def win(tmp_path):
    app = make_app([])
    w = MainWindow()
    path = tmp_path / 's.csv'
    path.write_text('Delay (ps),500,550,600\n-1,1,2,3\n0,2,3,4\n1,3,4,5\n10,2,4,8\n')
    w.s.add_entry(path, 'matrix', {}, '', {})
    w.s.set_current(0)
    w.show()
    app.processEvents()
    yield app, w
    w.s.dirty = False
    w.close()
    w.deleteLater()
    app.processEvents()


def wait(app, test, seconds=20):
    stop = time.monotonic() + seconds
    while not test() and time.monotonic() < stop:
        app.processEvents(); time.sleep(0.01)
    assert test()


def test_figures_page_shows_why_a_figure_failed(win, tmp_path, monkeypatch, plotting):
    app, w = win
    s, page = w.s, w.pages['fig']
    s.set_figures_dir(tmp_path / 'figs')
    s.add_figure('map', {})
    w.show_page('fig')
    monkeypatch.setattr(export.Plotting, 'from_env', classmethod(lambda cls: plotting))
    fake_runner(monkeypatch, failed=[s.build_figure(s.project.figures[0], tmp_path).name],
                error='ta_map: palette has no colours')
    page.generate(False)
    wait(app, lambda: s.project.figures[0]['status'] == 'failed')
    app.processEvents()
    f = s.project.figures[0]
    assert f['error'].startswith('ta_map: palette has no colours') and export.FAILURE_LOG in f['error']
    tip = page.table.item(0, 4).toolTip()
    assert page.table.item(0, 4).text() == '失败' and tip.startswith('失败原因：ta_map: palette has no colours')
    assert not page.error.isHidden() and 'palette has no colours' in page.error.text()
    assert export.FAILURE_LOG in page.error.text()


def test_a_run_that_stops_marks_its_figures_failed(win, tmp_path, monkeypatch):
    app, w = win
    s, page = w.s, w.pages['fig']
    s.add_figure('map', {})
    w.show_page('fig')

    def stop(*a, **k):
        raise RuntimeError('NatureStyle not found at X')
    monkeypatch.setattr(export, 'run_jobs', stop)
    page.generate(False)
    wait(app, lambda: s.project.figures[0]['status'] == 'failed')
    app.processEvents()
    assert 'NatureStyle not found at X' in s.project.figures[0]['error']
    assert 'NatureStyle not found at X' in page.table.item(0, 4).toolTip()
