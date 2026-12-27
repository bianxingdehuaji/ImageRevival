"""Project adaptation of Qian et al., 10.1186/s43593-022-00035-x. Not the author toolbox."""
import numpy as np


def rank_one_k(side):
    # Signed first order. Keep a 9x9 Fourier window; fit the middle half away from boundaries.
    n,m = side.shape
    assert n==m and n>=64
    freq = np.fft.fftfreq(n)*.5
    rr = np.hypot(freq[:,None],freq)
    z = np.fft.fft2(side)
    peak = np.unravel_index(np.where((rr>=.085)&(rr<=.235),abs(z),0).argmax(),z.shape)
    ix = np.arange(-4,5)
    block = z[np.ix_((peak[0]+ix)%n,(peak[1]+ix)%n)]
    u,s,vh = np.linalg.svd(block,full_matrices=False)
    assert s[0]>0
    t = np.arange(n//4,3*n//4)
    basis = np.exp(2j*np.pi*t[:,None]*ix[None,:]/n)
    def slope(v):
        return np.polyfit(t,np.unwrap(np.angle(basis@v)),1)[0]/(4*np.pi)
    return np.array([freq[peak[0]]+slope(u[:,0]),freq[peak[1]]+slope(vh[0])])
