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
