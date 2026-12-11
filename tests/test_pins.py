from trgui.session import Session
from trcore.project import Project
import json
import pytest


def test_pins_are_local_and_persistent(tmp_path):
    path = tmp_path / 'signal.csv'
    path.write_text(chr(10).join(['Delay (ps),500,600','0,1,2','1,2,3']))
    s = Session()
    first, other = [s.add_entry(path,'matrix',{},'',{}) for _ in range(2)]
    s.set_current(0)
    s.pin('wl',550.)
    s.pin('wl',850.)
    assert s.pins_wl == [(550., False)]
    s.add_step('to_energy')
    assert s.pins_wl[0][0] == pytest.approx(1239.841984 / 550)
    s.set_current(1)
    assert not s.pins_wl
    file = s.project.save(tmp_path / 'pins.trsproj')
    assert Project.open(file).entries[0].pins == first.pins
    old = json.loads(file.read_text(encoding='utf-8'))
    del old['entries'][0]['pins']
    file.write_text(json.dumps(old),encoding='utf-8')
    assert Project.open(file).entries[0].pins == {}
    for unit in ('eV','cm⁻¹'):
        converted = s.convert_pin(550.,'nm',unit)
        assert abs(s.convert_pin(converted,unit,'nm') - 550) < 1e-9
    assert s.convert_pin(0,'nm','eV') is None


def test_curve_colour_matches_its_chip_with_an_out_of_range_pin(tmp_path):
    """An out-of-range pin keeps its chip (and its colour slot); the next pin's curve takes the next colour,
    the same as its chip."""
    import os
    os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
    from trgui.app import make_app
    from trgui.mainwindow import MainWindow
    from trgui import style
    make_app([])
    path = tmp_path / 'signal.csv'
    path.write_text(chr(10).join(['Delay (ps),500,550,600', '0,1,2,3', '1,2,3,4', '2,3,4,5']))
    w = MainWindow()
    s = w.s
    s.add_entry(path, 'matrix', {}, '', {})
    s.set_current(0)
    s.pin('wl', 550.)
    s.entry.pins['wl'].insert(0, dict(value=900., unit='nm', hidden=False))   # out of range, first
    page = w.pages['explore']
    drawn = []
    page.kin.line = lambda x, y, color, width=1.5, dash=False, **kw: drawn.append((color, dash))
    page.refresh()
    page.redraw_curves()
    solid = [c for c, dash in drawn if not dash]
    assert solid and solid[-1] == style.PIN_COLORS[1]
    s.dirty = False
    w.close()
