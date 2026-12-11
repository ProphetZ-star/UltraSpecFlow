from trgui.session import Session


def test_history_roundtrip(tmp_path):
    path = tmp_path / 'signal.csv'
    path.write_text(chr(10).join(['Delay (ps),500,600','0,1,2','1,2,3']))
    s = Session()
    first, other = [s.add_entry(path,'matrix',{},'TA-默认',{}) for _ in range(2)]
    s.set_current(0)
    initial = s._recipe_state(first)
    key = s.data_key(other)
    s.add_step('scale')
    assert s.data_key(other) != key
    s.set_scope('one')
    s.set_params('scale',{'factor':2})
    s.set_enabled('scale',False)
    s.clear_override('scale')
    s.remove_step('scale')
    s.detach()
    final = s._recipe_state(first)
    n = len(s._undo)
    assert n == 7
    for _ in range(n):
        s.undo()
    assert s._recipe_state(first) == initial and s.data_key(other) == key
    for _ in range(n):
        s.redo()
    assert s._recipe_state(first) == final
    s.new_project()
    assert not s._undo and not s._redo
