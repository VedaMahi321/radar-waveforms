function check_waveforms
% Independent base-MATLAB checks of the radar waveform results (no toolboxes).
fails = 0;
T = 20e-6; B = 10e6; fs = 40e6;

% 1. LFM: first null at 1/B, peak sidelobe about -13.26 dB; Hamming weighting below -40 dB, loss 1.34 dB
s = lfm(T, B, fs); N = numel(s);
c = conv(s, conj(flipud(s)));
[nul, psl] = nullpsl(c);
ok = nul == round(fs/B) && abs(psl + 13.26) < 0.5;
fprintf('LFM TB=200: null %d samples, PSL %.2f dB  %s\n', nul, psl, tf(ok)); fails = fails + ~ok;
w = 0.54 - 0.46*cos(2*pi*(0:N-1)'/(N-1));
c2 = conv(s, conj(flipud(s.*w)));
[~, psl2] = nullpsl(c2);
loss = -10*log10(sum(w)^2/(N*sum(w.^2)));
ok = psl2 < -40 && abs(loss - 1.34) < 0.02;
fprintf('Hamming: PSL %.2f dB, SNR loss %.3f dB  %s\n', psl2, loss, tf(ok)); fails = fails + ~ok;

% 2. Range-Doppler coupling: peak moves by -fd T/B and drops to 1 - |fd|/B
okall = true;
for fd = [50e3 -50e3 100e3 -125e3]
    r = s .* exp(2i*pi*fd*(0:N-1)'/fs);
    cc = abs(conv(r, conj(flipud(s))));
    [m, k] = max(cc);
    okall = okall && (k - N) == round(-fd*T/B*fs) && abs(m/(1 - abs(fd)/B) - 1) < 1e-3;
end
fprintf('LFM range-Doppler coupling, 4 shifts: %s\n', tf(okall)); fails = fails + ~okall;

% 3. Barker-13: sidelobes at most 1, PSL = 20 log10(1/13)
b = [1 1 1 1 1 -1 -1 1 1 -1 1 -1 1]';
cb = conv(b, flipud(b));
side = abs(cb); side(13) = [];
ok = max(side) == 1 && abs(20*log10(max(side)/13) - 20*log10(1/13)) < 1e-12;
fprintf('Barker-13 PSL %.3f dB  %s\n', 20*log10(max(side)/13), tf(ok)); fails = fails + ~ok;

% 4. Zadoff-Chu: ideal periodic autocorrelation
n = (0:62)'; zc = exp(-1i*pi*5*n.*(n+1)/63)/sqrt(63);
p = ifft(abs(fft(zc)).^2);
ok = max(abs(p(2:end))) < 1e-12 && abs(abs(p(1)) - 1) < 1e-12;
fprintf('Zadoff-Chu N=63 periodic sidelobes %.1e  %s\n', max(abs(p(2:end))), tf(ok)); fails = fails + ~ok;

% 5. Ambiguity volume: sum over L >= N Doppler bins and all delays of |chi|^2 = L E^2
x = exp(2i*pi*rand(37,1)); N = numel(x); E = sum(abs(x).^2); okall = true;
for L = [N, 2*N-1, 3*N]
    V = 0; pk = 0;
    for k = 0:L-1
        a = conv(x .* exp(2i*pi*k/L*(0:N-1)'), conj(flipud(x)));
        V = V + sum(abs(a).^2); pk = max(pk, max(abs(a)));
    end
    okall = okall && abs(V/(L*E^2) - 1) < 1e-10 && abs(pk/E - 1) < 1e-12;
end
fprintf('Ambiguity volume L*E^2 for L = N, 2N-1, 3N: %s\n', tf(okall)); fails = fails + ~okall;

if fails, error('check_waveforms: %d check(s) failed', fails); end
fprintf('All radar waveform checks passed\n');
end

function s = lfm(T, B, fs)
n = round(T*fs); t = ((0:n-1)' - (n-1)/2)/fs;
s = exp(1i*pi*(B/T)*t.^2); s = s/norm(s);
end

function [nul, psl] = nullpsl(c)
a = abs(c); [pk, k] = max(a); j = k;
while j < numel(a) && a(j+1) < a(j), j = j + 1; end
nul = j - k;
m = a; m(max(1,k-nul):min(numel(a),k+nul)) = [];
psl = 20*log10(max(m)/pk);
end

function s = tf(ok)
if ok, s = 'PASS'; else, s = 'FAIL'; end
end
