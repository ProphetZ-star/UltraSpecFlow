"""Explore can show one round on its own; everything else keeps the mean of the rounds in use."""
import numpy as np

from tests.test_trial_ui import ui


def test_explore_shows_a_single_round(ui, monkeypatch):
    app, w, e, _ = ui
    s = w.s
    raw = s.raw

    def three_rounds(*args, **kwargs):          # the CSV holds one round; make three different ones
        one = raw(*args, **kwargs)
        data = np.stack([one.data[0] * f for f in (1.0, 0.5, 2.0)])
        return one.with_(data=data, round_used=np.ones(3, bool))

    monkeypatch.setattr(s, 'raw', three_rounds)
    s._proc.clear()
    e.refresh(); app.processEvents()
    full = s.processed()
    assert full.n_rounds == 3 and e.round_section.isVisible()
    assert e.round_pick.count() == 4 and e.round_pick.currentIndex() == 0
    np.testing.assert_allclose(e.view.z, full.aligned().z, equal_nan=True)
    e.round_pick.setCurrentIndex(2)                     # round 2 alone
    app.processEvents()
    assert e.round_view == 1 and e.ds.rounds_in_use == [1]
    np.testing.assert_allclose(e.view.z, full.aligned().data[1], equal_nan=True)
    assert '第 2 轮' in e.map_card.title.text() and '第 2 轮' in e.kin_card.title.text()
    assert not e.kin_btn.isEnabled() and not e.map_btn.isEnabled()
    assert s.processed().rounds_in_use == [0, 1, 2]     # the session's data is untouched
    e.round_pick.setCurrentIndex(0)                     # back to the mean
    app.processEvents()
    assert e.round_view is None and e.kin_btn.isEnabled() and '轮' not in e.map_card.title.text()
    np.testing.assert_allclose(e.view.z, full.aligned().z, equal_nan=True)


def test_single_round_data_has_no_round_choice(ui):
    app, w, e, _ = ui
    assert w.s.processed().n_rounds == 1 and not e.round_section.isVisible()
