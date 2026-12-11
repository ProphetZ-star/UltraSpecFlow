import numpy as np
import pytest
from trcore.model import Dataset
from trcore.fit import conv_exp
from trcore.globalfit import global_fit, svd


@pytest.mark.parametrize('taus,close', [([2,2.2],True),([1,20],False)])
def test_coverage_and_nearby_lifetimes(taus, close):
    t = np.linspace(-1,40,120)
    z = np.column_stack([conv_exp(t,tau,.1/2.354820045) for tau in taus])
    z[10,0] = np.nan
    ds = Dataset(t,np.array([510.,520.]),z)
    r = global_fit(ds,taus=taus,fit_t0=False,starts=2)
    assert r.coverage == 239/240 and r.rows.sum() == len(t)
    assert len(r.settings['trials']) == 2
    assert any('1.5' in w for w in r.warnings) == close
    assert svd(ds)['coverage'] == 119/120
