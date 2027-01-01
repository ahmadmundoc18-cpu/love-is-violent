import sys, json, numpy as np
from scipy.io import wavfile
from scipy.signal import stft, find_peaks
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
O = sys.argv[1]; sr, x = wavfile.read(O + '/song.wav'); x = x / 32768
hop = 256; f, t, Z = stft(x, sr, nperseg=1024, noverlap=1024 - hop); M = np.log1p(200 * np.abs(Z)); fps = sr / hop
flux = np.maximum(0, np.diff(M, axis=1, prepend=M[:, :1])); on = flux.mean(0); low = flux[f < 180].mean(0)
on = np.maximum(0, on - gaussian_filter1d(on, fps * .4)); on /= on.std()
ac = np.correlate(on, on, 'full')[len(on):]; bpm = np.arange(50, 190, .25); sc = [sum(ac[int(round(60 / b * fps * k))] / k ** .5 for k in (1, 2, 4, 8)) * np.exp(-.5 * (np.log2(b / 100) / .8) ** 2) for b in bpm]
top = [bpm[i] for i in np.argsort(sc)[::-1][:12]]; B = top[0]; print('tempo candidates', top)
# dynamic programming beat tracking
per = 60 / B * fps; D = np.zeros(len(on)); P = np.zeros(len(on), int); w = np.arange(int(-2 * per), int(-per / 2)); pen = -100 * np.log(-w / per) ** 2; so = gaussian_filter1d(on, per / 32)
for i in range(len(on)):
    c = np.where(i + w >= 0, D[np.maximum(0, i + w)] + pen, -1e9); j = c.argmax(); D[i] = so[i] + max(0, c[j]); P[i] = i + w[j] if c[j] > 0 else -1
i = int(D[-int(per * 2):].argmax() + len(D) - int(per * 2)); b = []
while i > 0: b.append(i); i = P[i]
b = np.array(b[::-1]) / fps; print('beats', len(b), 'first', b[:6].round(2), 'median gap', np.median(np.diff(b)).round(3), 'spread', np.diff(b).std().round(3))
pk, _ = find_peaks(on, height=1.2, distance=int(.09 * fps)); ons = [(round(p / fps, 3), round(float(on[p]), 2)) for p in pk]
rms = np.sqrt((x[:len(x) // sr * sr].reshape(-1, sr) ** 2).mean(1)); print('loudness per second:'); print(' '.join(f'{int(20*np.log10(v+1e-6))}' for v in rms))
lo = np.sqrt((np.abs(Z[f < 150]) ** 2).sum(0)); hi = np.sqrt((np.abs(Z[f > 3000]) ** 2).sum(0)); n = int(fps * 4)
print('bass/high per 4s:', ' '.join(f'{lo[i:i+n].mean()*100:.1f}/{hi[i:i+n].mean()*100:.1f}' for i in range(0, len(lo) - n // 2, n))); print('onsets per 4s:', ' '.join(str(sum(i <= a < i + 4 for a, _ in ons)) for i in range(0, 198, 4)))
# section changes from novelty of a 13 band profile
E = np.array([M[int(len(f) * (k / 13) ** 2):int(len(f) * ((k + 1) / 13) ** 2) + 1].mean(0) for k in range(13)]); E = gaussian_filter1d(E, fps * .5, axis=1); k = int(4 * fps)
nov = np.zeros(E.shape[1]); cs = np.cumsum(E, 1)
for i in range(k, E.shape[1] - k): nov[i] = np.linalg.norm((cs[:, i + k - 1] - cs[:, i]) / k - (cs[:, i] - cs[:, i - k]) / k)
pk, _ = find_peaks(nov, distance=int(5 * fps), prominence=nov.max() * .08); print('section changes', [(round(p / fps, 1), round(float(nov[p]), 2)) for p in pk])
json.dump({'bpm': float(B), 'beats': b.round(3).tolist(), 'onsets': ons}, open(O + '/beats.json', 'w'))
