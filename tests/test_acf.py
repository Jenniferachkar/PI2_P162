import numpy as np
import pytest
from statsmodels.tsa.stattools import acf as ref_acf, pacf as ref_pacf
from statsmodels.stats.diagnostic import acorr_ljungbox
from pi2.analysis.acf import acf,pacf,confidence_band,ljung_box,plot_acf_pacf

@pytest.fixture
def x():
    return np.random.default_rng(162).normal(size=500)

def test_acf(x):
    np.testing.assert_allclose(acf(x,20),ref_acf(x,nlags=20,fft=False),atol=1e-12)

def test_pacf(x):
    np.testing.assert_allclose(pacf(x,20),ref_pacf(x,nlags=20,method='ywm'),atol=1e-12)

def test_ljung_box(x):
    np.testing.assert_allclose(ljung_box(x,[5,10,20]),acorr_ljungbox(x,lags=[5,10,20],return_df=True),atol=1e-10)

def test_band():
    assert confidence_band(100)==pytest.approx(.19599639845)

@pytest.mark.parametrize('bad',[[1,1,1],[1,np.nan,2],[1],[[1,2],[3,4]]])
def test_invalid(bad):
    with pytest.raises(ValueError): acf(bad,1)

def test_lags(x):
    with pytest.raises(ValueError): acf(x,len(x))
    np.testing.assert_equal(acf(x,0),[1.])

def test_figure(x):
    import matplotlib.pyplot as plt
    fig=plot_acf_pacf(x,20,'Test'); assert len(fig.axes)==2; plt.close(fig)
