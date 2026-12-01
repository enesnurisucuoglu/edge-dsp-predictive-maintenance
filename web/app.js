"use strict";

(() => {
  const CLASS_LABELS = {
    healthy: "Healthy",
    unbalance: "Unbalance (1X)",
    misalignment: "Misalignment (2X/3X)",
    bearing_outer_race: "Bearing Outer Race",
    mechanical_looseness: "Mechanical Looseness",
  };

  const CLASS_COLORS = {
    healthy: "#10b981",
    unbalance: "#00e5ff",
    misalignment: "#f59e0b",
    bearing_outer_race: "#a78bfa",
    mechanical_looseness: "#38bdf8",
  };

  const KEY_FEATURES = [
    { idx: 0, label: "RMS (g)", fmt: (v) => v.toFixed(3) },
    { idx: 3, label: "Crest Factor", fmt: (v) => v.toFixed(2) },
    { idx: 4, label: "Kurtosis", fmt: (v) => v.toFixed(2) },
    { idx: 7, label: "Centroid (Hz)", fmt: (v) => v.toFixed(1) },
    { idx: 10, label: "1X Energy", fmt: (v) => (v * 100).toFixed(1) + "%" },
    { idx: 11, label: "2X Energy", fmt: (v) => (v * 100).toFixed(1) + "%" },
    { idx: 13, label: "Subharm. E", fmt: (v) => (v * 100).toFixed(1) + "%" },
    { idx: 14, label: "HF Res. E", fmt: (v) => (v * 100).toFixed(1) + "%" },
    { idx: 15, label: "Env BPFO Pk", fmt: (v) => v.toFixed(1) + "x" },
    { idx: 16, label: "Env BPFO E", fmt: (v) => (v * 100).toFixed(1) + "%" },
  ];

  let BUNDLE = null;
  let lastRenderPayload = null;

  const state = {
    fault: "healthy",
    rpm: 1800,
    severity: 1.0,
    snrDb: 12.0,
    mainsHum: true,
    applyFilter: true,
  };

  // --- Deterministic PRNG (Mulberry32 + Box-Muller) ---
  function createRng(seed) {
    let a = seed >>> 0;
    let spare = null;
    function uniform() {
      a |= 0;
      a = (a + 0x6d2b79f5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    }
    function normal(mean = 0, std = 1) {
      if (spare !== null) {
        const val = spare;
        spare = null;
        return mean + std * val;
      }
      let u = 0;
      let v = 0;
      while (u <= 1e-12) u = uniform();
      v = uniform();
      const mag = Math.sqrt(-2.0 * Math.log(u));
      const z0 = mag * Math.cos(2.0 * Math.PI * v);
      const z1 = mag * Math.sin(2.0 * Math.PI * v);
      spare = z1;
      return mean + std * z0;
    }
    return { uniform, normal };
  }

  // --- SKF 6205 Kinematics ---
  function computeKinematics(rpm) {
    const b = BUNDLE
      ? BUNDLE.bearing
      : { n_balls: 9, ball_diameter_mm: 7.94, pitch_diameter_mm: 39.04, contact_angle_deg: 0 };
    const fr = rpm / 60.0;
    const cosPhi = Math.cos((b.contact_angle_deg * Math.PI) / 180.0);
    const ratio = (b.ball_diameter_mm / b.pitch_diameter_mm) * cosPhi;
    const ftf = 0.5 * fr * (1.0 - ratio);
    const bpfo = 0.5 * b.n_balls * fr * (1.0 - ratio);
    const bpfi = 0.5 * b.n_balls * fr * (1.0 + ratio);
    const bsf = (b.pitch_diameter_mm / (2.0 * b.ball_diameter_mm)) * fr * (1.0 - ratio * ratio);
    return { shaft: fr, bpfo, bpfi, bsf, ftf };
  }

  // --- In-Place Radix-2 Cooley-Tukey FFT ---
  function fftRadix2(re, im, inverse = false) {
    const n = re.length;
    for (let i = 1, j = 0; i < n; i++) {
      let bit = n >> 1;
      for (; j & bit; bit >>= 1) j ^= bit;
      j ^= bit;
      if (i < j) {
        const tr = re[i];
        re[i] = re[j];
        re[j] = tr;
        const ti = im[i];
        im[i] = im[j];
        im[j] = ti;
      }
    }
    const dir = inverse ? 1 : -1;
    for (let len = 2; len <= n; len <<= 1) {
      const ang = (dir * 2.0 * Math.PI) / len;
      const wlenRe = Math.cos(ang);
      const wlenIm = Math.sin(ang);
      const half = len >> 1;
      for (let i = 0; i < n; i += len) {
        let wRe = 1.0;
        let wIm = 0.0;
        for (let j = 0; j < half; j++) {
          const uRe = re[i + j];
          const uIm = im[i + j];
          const vRe = re[i + j + half] * wRe - im[i + j + half] * wIm;
          const vIm = re[i + j + half] * wIm + im[i + j + half] * wRe;
          re[i + j] = uRe + vRe;
          im[i + j] = uIm + vIm;
          re[i + j + half] = uRe - vRe;
          im[i + j + half] = uIm - vIm;
          const nextWRe = wRe * wlenRe - wIm * wlenIm;
          wIm = wRe * wlenIm + wIm * wlenRe;
          wRe = nextWRe;
        }
      }
    }
    if (inverse) {
      for (let i = 0; i < n; i++) {
        re[i] /= n;
        im[i] /= n;
      }
    }
  }

  // --- Exact SOS Biquad Cascade (Zero-Phase Forward-Backward with Reflection Padding) ---
  function sosFiltOnePass(x, sos) {
    const n = x.length;
    let cur = x;
    for (let s = 0; s < sos.length; s++) {
      const [b0, b1, b2, a0, a1, a2] = sos[s];
      const out = new Float64Array(n);
      let z1 = 0.0;
      let z2 = 0.0;
      const invA0 = 1.0 / a0;
      const nb0 = b0 * invA0;
      const nb1 = b1 * invA0;
      const nb2 = b2 * invA0;
      const na1 = a1 * invA0;
      const na2 = a2 * invA0;
      for (let i = 0; i < n; i++) {
        const xi = cur[i];
        const yi = nb0 * xi + z1;
        z1 = nb1 * xi - na1 * yi + z2;
        z2 = nb2 * xi - na2 * yi;
        out[i] = yi;
      }
      cur = out;
    }
    return cur;
  }

  function sosFiltFilt(x, sos) {
    const n = x.length;
    const pad = Math.min(256, n - 1);
    const ext = new Float64Array(n + 2 * pad);
    for (let i = 0; i < pad; i++) {
      ext[i] = 2.0 * x[0] - x[pad - i];
    }
    ext.set(x, pad);
    for (let i = 0; i < pad; i++) {
      ext[pad + n + i] = 2.0 * x[n - 1] - x[n - 2 - i];
    }
    const fwd = sosFiltOnePass(ext, sos);
    const revIn = new Float64Array(fwd.length);
    for (let i = 0; i < fwd.length; i++) {
      revIn[i] = fwd[fwd.length - 1 - i];
    }
    const bwd = sosFiltOnePass(revIn, sos);
    const out = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      out[i] = bwd[bwd.length - 1 - (pad + i)];
    }
    return out;
  }

  // --- Live Signal Synthesis (12 kHz, N=4096) ---
  function synthesizeLiveSignal(fault, rpm, severity, snrDb, mainsHum) {
    const fs = BUNDLE.sampling_rate_hz;
    const n = 4096;
    const seedMap = {
      healthy: 101,
      unbalance: 202,
      misalignment: 303,
      bearing_outer_race: 404,
      mechanical_looseness: 505,
      unknown_ood_fault: 606,
    };
    const rng = createRng((seedMap[fault] || 77) + Math.round(rpm));
    const kin = computeKinematics(rpm);
    const fr = kin.shaft;
    const clean = new Float64Array(n);

    const phases = new Float64Array(10);
    for (let i = 0; i < 10; i++) phases[i] = rng.uniform() * 2.0 * Math.PI;

    for (let i = 0; i < n; i++) {
      const t = i / fs;
      clean[i] =
        0.16 * Math.sin(2.0 * Math.PI * fr * t + phases[0]) +
        0.04 * Math.sin(2.0 * Math.PI * 2.0 * fr * t + phases[1]) +
        0.02 * Math.sin(2.0 * Math.PI * 3.0 * fr * t + phases[2]);
    }

    function addBearingImpacts(ampScale) {
      const resFreq = 2800.0;
      const decayTau = 0.0018;
      const period = fs / kin.bpfo;
      const numImpacts = Math.ceil(n / period) + 1;
      const basePhase = rng.uniform() * period;
      const kernelLen = Math.min(n, Math.max(64, Math.round(6.0 * decayTau * fs)));
      const kernel = new Float64Array(kernelLen);
      for (let k = 0; k < kernelLen; k++) {
        const tk = k / fs;
        kernel[k] = Math.exp(-tk / decayTau) * Math.sin(2.0 * Math.PI * resFreq * tk);
      }
      for (let m = 0; m < numImpacts; m++) {
        const jitter = rng.normal(0.0, 0.004 * period);
        const idx = Math.round(basePhase + m * period + jitter);
        if (idx >= 0 && idx < n) {
          const amp = 1.95 * ampScale * (0.92 + 0.16 * rng.uniform());
          const maxK = Math.min(kernelLen, n - idx);
          for (let k = 0; k < maxK; k++) {
            clean[idx + k] += amp * kernel[k];
          }
        }
      }
    }

    if (fault === "unbalance") {
      for (let i = 0; i < n; i++) {
        const t = i / fs;
        clean[i] +=
          1.35 * severity * Math.sin(2.0 * Math.PI * fr * t + phases[0]) +
          0.10 * severity * Math.sin(2.0 * Math.PI * 2.0 * fr * t + phases[1]);
      }
    } else if (fault === "misalignment") {
      for (let i = 0; i < n; i++) {
        const t = i / fs;
        clean[i] +=
          0.40 * severity * Math.sin(2.0 * Math.PI * fr * t + phases[0]) +
          1.05 * severity * Math.sin(2.0 * Math.PI * 2.0 * fr * t + phases[1]) +
          0.70 * severity * Math.sin(2.0 * Math.PI * 3.0 * fr * t + phases[2]) +
          0.18 * severity * Math.sin(2.0 * Math.PI * 4.0 * fr * t + phases[3]);
      }
    } else if (fault === "bearing_outer_race") {
      addBearingImpacts(severity);
    } else if (fault === "mechanical_looseness") {
      const subOrders = [0.5, 1.5, 2.5];
      for (let i = 0; i < n; i++) {
        const t = i / fs;
        let acc = 0.0;
        for (let s = 0; s < 3; s++) {
          acc +=
            ((0.44 * severity) / (1.0 + 0.22 * s)) *
            Math.sin(2.0 * Math.PI * subOrders[s] * fr * t + phases[4 + s]);
        }
        for (let h = 1; h <= 6; h++) {
          acc +=
            ((0.36 * severity) / (1.0 + 0.20 * (h - 1))) *
            Math.sin(2.0 * Math.PI * h * fr * t + phases[h % 10]);
        }
        clean[i] += acc + rng.normal(0.0, 0.22 * severity);
      }
    } else if (fault === "unknown_ood_fault") {
      addBearingImpacts(severity * 1.15);
      for (let i = 0; i < n; i++) {
        const t = i / fs;
        const unbal = 1.35 * severity * Math.sin(2.0 * Math.PI * fr * t + phases[1]);
        const rub =
          1.2 *
          Math.max(0.6, severity * 0.7) *
          Math.sin(2.0 * Math.PI * 3450.0 * t) *
          (1.0 + 0.5 * Math.sin(2.0 * Math.PI * fr * t));
        clean[i] += unbal + rub;
      }
    }

    const sig = new Float64Array(clean);

    // Broadband AWGN calibrated to SNR
    let sigPow = 0.0;
    for (let i = 0; i < n; i++) sigPow += clean[i] * clean[i];
    sigPow /= n;
    const noisePow = Math.max(sigPow, 1e-6) / Math.pow(10.0, snrDb / 10.0);
    const awgnStd = Math.sqrt(noisePow);
    for (let i = 0; i < n; i++) {
      sig[i] += rng.normal(0.0, awgnStd);
    }

    // 50 Hz + 100 Hz Mains Hum + Drift
    if (mainsHum) {
      const p50 = rng.uniform() * 2.0 * Math.PI;
      const p100 = rng.uniform() * 2.0 * Math.PI;
      const pDrift = rng.uniform() * 2.0 * Math.PI;
      for (let i = 0; i < n; i++) {
        const t = i / fs;
        sig[i] +=
          0.44 * Math.sin(2.0 * Math.PI * 50.0 * t + p50) +
          0.15 * Math.sin(2.0 * Math.PI * 100.0 * t + p100) +
          0.24 * Math.sin(2.0 * Math.PI * 1.0 * t + pDrift);
      }
    }

    return sig;
  }

  // --- Live DSP Pipeline & 18-D Feature Extraction (matches features.py) ---
  function computeLiveAnalysis(rawSig, rpm, applyFilter) {
    const fs = BUNDLE.sampling_rate_hz;
    const n = rawSig.length;
    const eps = 1e-12;
    const kin = computeKinematics(rpm);

    let xClean;
    if (applyFilter) {
      xClean = sosFiltFilt(rawSig, BUNDLE.filters.sos_preprocess);
    } else {
      let meanRaw = 0.0;
      for (let i = 0; i < n; i++) meanRaw += rawSig[i];
      meanRaw /= n;
      xClean = new Float64Array(n);
      for (let i = 0; i < n; i++) xClean[i] = rawSig[i] - meanRaw;
    }

    // 1. Time-domain features (7)
    let mu = 0.0;
    for (let i = 0; i < n; i++) mu += xClean[i];
    mu /= n;

    let sumSq = 0.0;
    let sumAbs = 0.0;
    let peak = 0.0;
    let minV = Infinity;
    let maxV = -Infinity;
    let sumC2 = 0.0;
    for (let i = 0; i < n; i++) {
      const v = xClean[i];
      const av = Math.abs(v);
      sumSq += v * v;
      sumAbs += av;
      if (av > peak) peak = av;
      if (v < minV) minV = v;
      if (v > maxV) maxV = v;
      const c = v - mu;
      sumC2 += c * c;
    }
    const rms = Math.sqrt(sumSq / n);
    const peakToPeak = maxV - minV;
    const crestFactor = peak / (rms + eps);
    const impulseFactor = peak / (sumAbs / n + eps);
    const std = Math.sqrt(sumC2 / n);
    let kurtosis = 0.0;
    let skewness = 0.0;
    if (std > eps) {
      let m3 = 0.0;
      let m4 = 0.0;
      for (let i = 0; i < n; i++) {
        const z = (xClean[i] - mu) / std;
        const z2 = z * z;
        m3 += z2 * z;
        m4 += z2 * z2;
      }
      skewness = m3 / n;
      kurtosis = m4 / n - 3.0;
    }

    // 2. Single-sided Hann FFT & PSD features (8)
    const re = new Float64Array(n);
    const im = new Float64Array(n);
    let winSum = 0.0;
    for (let i = 0; i < n; i++) {
      const w = 0.5 * (1.0 - Math.cos((2.0 * Math.PI * i) / (n - 1)));
      winSum += w;
      re[i] = (xClean[i] - mu) * w;
    }
    fftRadix2(re, im, false);

    const nHalf = n / 2 + 1;
    const freqs = new Float64Array(nHalf);
    const fftMag = new Float64Array(nHalf);
    const psd = new Float64Array(nHalf);
    let totalPower = 0.0;
    for (let k = 0; k < nHalf; k++) {
      freqs[k] = (k * fs) / n;
      const mag = Math.hypot(re[k], im[k]);
      fftMag[k] = (2.0 / winSum) * mag;
      const p = mag * mag * (k === 0 || k === n / 2 ? 1.0 : 2.0);
      psd[k] = p;
      totalPower += p;
    }
    totalPower += eps;

    let centroid = 0.0;
    let entropy = 0.0;
    for (let k = 0; k < nHalf; k++) {
      const pn = psd[k] / totalPower;
      centroid += freqs[k] * pn;
      if (pn > 0.0) entropy -= pn * Math.log2(pn);
    }
    entropy /= Math.log2(nHalf);

    let bwVar = 0.0;
    for (let k = 0; k < nHalf; k++) {
      const pn = psd[k] / totalPower;
      const d = freqs[k] - centroid;
      bwVar += d * d * pn;
    }
    const spectralBandwidth = Math.sqrt(bwVar);

    function bandPower(centerHz, halfBw) {
      let s = 0.0;
      const lo = centerHz - halfBw;
      const hi = centerHz + halfBw;
      for (let k = 0; k < nHalf; k++) {
        if (freqs[k] >= lo && freqs[k] <= hi) s += psd[k];
      }
      return s;
    }

    const fr = kin.shaft;
    const bw = Math.max(3.0, 0.08 * fr);
    const e1x = bandPower(1.0 * fr, bw) / totalPower;
    const e2x = bandPower(2.0 * fr, bw) / totalPower;
    const e3x = bandPower(3.0 * fr, bw) / totalPower;
    const eSub =
      (bandPower(0.5 * fr, bw) + bandPower(1.5 * fr, bw) + bandPower(2.5 * fr, bw)) / totalPower;

    let hfPower = 0.0;
    for (let k = 0; k < nHalf; k++) {
      if (freqs[k] >= 1500.0 && freqs[k] <= 4500.0) hfPower += psd[k];
    }
    const hfResRatio = hfPower / totalPower;

    // 3. Hilbert Analytic Envelope (1500-4500 Hz) & features (3)
    const xBp = sosFiltFilt(xClean, BUNDLE.filters.sos_envelope_bp);
    const hRe = new Float64Array(xBp);
    const hIm = new Float64Array(n);
    fftRadix2(hRe, hIm, false);
    for (let k = 1; k < n / 2; k++) {
      hRe[k] *= 2.0;
      hIm[k] *= 2.0;
    }
    for (let k = n / 2 + 1; k < n; k++) {
      hRe[k] = 0.0;
      hIm[k] = 0.0;
    }
    fftRadix2(hRe, hIm, true);

    const envTime = new Float64Array(n);
    let envMean = 0.0;
    for (let i = 0; i < n; i++) {
      const a = Math.hypot(hRe[i], hIm[i]);
      envTime[i] = a;
      envMean += a;
    }
    envMean /= n;

    const eRe = new Float64Array(n);
    const eIm = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      const w = 0.5 * (1.0 - Math.cos((2.0 * Math.PI * i) / (n - 1)));
      eRe[i] = (envTime[i] - envMean) * w;
    }
    fftRadix2(eRe, eIm, false);

    const envMag = new Float64Array(nHalf);
    const bandVals = [];
    let envTotalPow = 0.0;
    for (let k = 0; k < nHalf; k++) {
      const m = (2.0 / winSum) * Math.hypot(eRe[k], eIm[k]);
      envMag[k] = m;
      if (freqs[k] >= 10.0 && freqs[k] <= 500.0) {
        bandVals.push(m);
        envTotalPow += m * m;
      }
    }
    bandVals.sort((a, b) => a - b);
    const envFloor = (bandVals.length ? bandVals[Math.floor(bandVals.length / 2)] : 0.0) + eps;
    envTotalPow += eps;

    const bpfo = kin.bpfo;
    const bpfi = kin.bpfi;
    const envBw = Math.max(3.0, 0.04 * bpfo);
    let bpfoPeak = 0.0;
    let bpfoPow = 0.0;
    let bpfiPeak = 0.0;
    for (let k = 0; k < nHalf; k++) {
      const f = freqs[k];
      if (f >= bpfo - envBw && f <= bpfo + envBw) {
        if (envMag[k] > bpfoPeak) bpfoPeak = envMag[k];
        bpfoPow += envMag[k] * envMag[k];
      }
      if (f >= 2.0 * bpfo - envBw && f <= 2.0 * bpfo + envBw) {
        bpfoPow += envMag[k] * envMag[k];
      }
      if (f >= bpfi - envBw && f <= bpfi + envBw) {
        if (envMag[k] > bpfiPeak) bpfiPeak = envMag[k];
      }
    }

    const features = [
      rms,
      peak,
      peakToPeak,
      crestFactor,
      kurtosis,
      skewness,
      impulseFactor,
      centroid,
      entropy,
      spectralBandwidth,
      e1x,
      e2x,
      e3x,
      eSub,
      hfResRatio,
      bpfoPeak / envFloor,
      bpfoPow / envTotalPow,
      bpfiPeak / envFloor,
    ];

    // Prepare display arrays
    const n150 = Math.min(n, Math.round(0.15 * fs));
    const timeMs = [];
    const wave = [];
    for (let i = 0; i < n150; i += 3) {
      timeMs.push((i / fs) * 1000.0);
      wave.push(xClean[i]);
    }

    const fftFreqsOut = [];
    const fftMagOut = [];
    const envFreqsOut = [];
    const envMagOut = [];
    for (let k = 0; k < nHalf; k++) {
      if (freqs[k] <= 500.0) {
        fftFreqsOut.push(freqs[k]);
        fftMagOut.push(fftMag[k]);
      }
      if (freqs[k] <= 400.0) {
        envFreqsOut.push(freqs[k]);
        envMagOut.push(envMag[k]);
      }
    }

    return {
      timeMs,
      wave,
      fftFreqs: fftFreqsOut,
      fftMag: fftMagOut,
      envFreqs: envFreqsOut,
      envMag: envMagOut,
      features,
    };
  }

  // --- Real Exported Edge-AI Inference in JS (StandardScaler -> MLP -> Mahalanobis) ---
  function runEdgeInference(rawFeatures) {
    const { mean, std } = BUNDLE.scaler;
    const { W1, b1, W2, b2 } = BUNDLE.mlp;
    const { mean: mMean, inv_cov: invCov, threshold } = BUNDLE.anomaly;
    const d = rawFeatures.length;
    const hDim = b1.length;
    const cDim = b2.length;

    const xNorm = new Float64Array(d);
    for (let i = 0; i < d; i++) {
      xNorm[i] = (rawFeatures[i] - mean[i]) / std[i];
    }

    const hidden = new Float64Array(hDim);
    for (let j = 0; j < hDim; j++) {
      let acc = b1[j];
      for (let i = 0; i < d; i++) acc += xNorm[i] * W1[i][j];
      hidden[j] = acc > 0.0 ? acc : 0.0;
    }

    const logits = new Float64Array(cDim);
    let maxLogit = -Infinity;
    for (let k = 0; k < cDim; k++) {
      let acc = b2[k];
      for (let j = 0; j < hDim; j++) acc += hidden[j] * W2[j][k];
      logits[k] = acc;
      if (acc > maxLogit) maxLogit = acc;
    }

    const probs = new Array(cDim);
    let sumExp = 0.0;
    for (let k = 0; k < cDim; k++) {
      probs[k] = Math.exp(logits[k] - maxLogit);
      sumExp += probs[k];
    }
    let bestIdx = 0;
    let bestProb = -1.0;
    for (let k = 0; k < cDim; k++) {
      probs[k] /= sumExp;
      if (probs[k] > bestProb) {
        bestProb = probs[k];
        bestIdx = k;
      }
    }

    // Mahalanobis distance in standardized space
    const diff = new Float64Array(d);
    for (let i = 0; i < d; i++) diff[i] = xNorm[i] - mMean[i];
    let quad = 0.0;
    for (let i = 0; i < d; i++) {
      let rowDot = 0.0;
      const row = invCov[i];
      for (let j = 0; j < d; j++) rowDot += row[j] * diff[j];
      quad += diff[i] * rowDot;
    }
    const anomalyScore = quad > 0.0 ? Math.sqrt(quad) : 0.0;

    return {
      classIdx: bestIdx,
      className: BUNDLE.class_names[bestIdx],
      confidence: bestProb,
      probs,
      anomalyScore,
      threshold,
      isAnomaly: anomalyScore > threshold,
    };
  }

  // --- HiDPI Canvas Plotting ---
  function setupCanvas(canvas) {
    const rect = canvas.parentElement.getBoundingClientRect();
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(260, Math.floor(rect.width));
    const h = Math.max(160, Math.floor(rect.height));
    if (canvas.width !== w * dpr || canvas.height !== h * dpr) {
      canvas.width = w * dpr;
      canvas.height = h * dpr;
    }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { ctx, w, h };
  }

  function drawLineChart(canvas, opts) {
    const { ctx, w, h } = setupCanvas(canvas);
    const pad = { l: 48, r: 16, t: 22, b: 28 };
    const pw = w - pad.l - pad.r;
    const ph = h - pad.t - pad.b;

    ctx.fillStyle = "#080c14";
    ctx.fillRect(0, 0, w, h);

    const { xs, ys, xMin, xMax, yMin, yMax, color, fillColor, xUnit, yUnit, markers, zeroLine } = opts;

    const toX = (v) => pad.l + ((v - xMin) / (xMax - xMin || 1)) * pw;
    const toY = (v) => pad.t + (1 - (v - yMin) / (yMax - yMin || 1)) * ph;

    // Gridlines
    ctx.strokeStyle = "#162032";
    ctx.lineWidth = 1;
    ctx.font = "10.5px ui-monospace, SFMono-Regular, Menlo, monospace";
    ctx.fillStyle = "#64748b";

    const yTicks = 4;
    for (let i = 0; i <= yTicks; i++) {
      const val = yMin + (i / yTicks) * (yMax - yMin);
      const y = toY(val);
      ctx.beginPath();
      ctx.moveTo(pad.l, y);
      ctx.lineTo(w - pad.r, y);
      ctx.stroke();
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      ctx.fillText(Math.abs(val) >= 10 ? val.toFixed(0) : val.toFixed(2), pad.l - 6, y);
    }

    const xTicks = 5;
    for (let i = 0; i <= xTicks; i++) {
      const val = xMin + (i / xTicks) * (xMax - xMin);
      const x = toX(val);
      ctx.beginPath();
      ctx.moveTo(x, pad.t);
      ctx.lineTo(x, h - pad.b);
      ctx.stroke();
      ctx.textAlign = "center";
      ctx.textBaseline = "top";
      ctx.fillText(`${Math.round(val)}${i === xTicks ? " " + xUnit : ""}`, x, h - pad.b + 6);
    }

    if (zeroLine && yMin < 0 && yMax > 0) {
      const zy = toY(0);
      ctx.strokeStyle = "#2b3a55";
      ctx.beginPath();
      ctx.moveTo(pad.l, zy);
      ctx.lineTo(w - pad.r, zy);
      ctx.stroke();
    }

    // Vertical frequency markers
    if (markers && markers.length) {
      let lastLabelX = -999;
      const sorted = [...markers].sort((a, b) => a.x - b.x);
      for (const m of sorted) {
        if (m.x < xMin || m.x > xMax) continue;
        const mx = toX(m.x);
        ctx.save();
        ctx.strokeStyle = m.color;
        ctx.globalAlpha = 0.7;
        ctx.setLineDash([4, 4]);
        ctx.lineWidth = 1.2;
        ctx.beginPath();
        ctx.moveTo(mx, pad.t);
        ctx.lineTo(mx, h - pad.b);
        ctx.stroke();
        ctx.restore();

        // Non-overlapping label row
        const staggerY = Math.abs(mx - lastLabelX) < 42 ? pad.t + 11 : pad.t - 2;
        lastLabelX = mx;
        ctx.fillStyle = m.color;
        ctx.font = "bold 10px ui-monospace, SFMono-Regular, Menlo, monospace";
        ctx.textAlign = "center";
        ctx.textBaseline = "bottom";
        ctx.fillText(m.label, Math.min(w - pad.r - 18, Math.max(pad.l + 18, mx)), staggerY);
      }
    }

    // Trace + optional area fill
    if (xs.length > 1) {
      ctx.save();
      ctx.beginPath();
      ctx.rect(pad.l, pad.t, pw, ph);
      ctx.clip();

      if (fillColor) {
        ctx.beginPath();
        ctx.moveTo(toX(xs[0]), toY(yMin));
        for (let i = 0; i < xs.length; i++) {
          ctx.lineTo(toX(xs[i]), toY(ys[i]));
        }
        ctx.lineTo(toX(xs[xs.length - 1]), toY(yMin));
        ctx.closePath();
        ctx.fillStyle = fillColor;
        ctx.fill();
      }

      ctx.beginPath();
      for (let i = 0; i < xs.length; i++) {
        const px = toX(xs[i]);
        const py = toY(ys[i]);
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.strokeStyle = color;
      ctx.lineWidth = 1.5;
      ctx.stroke();
      ctx.restore();
    }

    // Y unit label
    ctx.fillStyle = "#64748b";
    ctx.font = "10px ui-monospace, SFMono-Regular, Menlo, monospace";
    ctx.textAlign = "left";
    ctx.textBaseline = "top";
    ctx.fillText(yUnit, pad.l + 6, pad.t + 4);
  }

  // --- UI Update Pipeline ---
  function isUsingPreset() {
    const p = BUNDLE && BUNDLE.presets[state.fault];
    if (!p) return false;
    return (
      Math.abs(state.rpm - p.rpm) < 1e-6 &&
      Math.abs(state.severity - p.severity) < 1e-6 &&
      Math.abs(state.snrDb - p.snr_db) < 1e-6 &&
      state.mainsHum === p.mains_hum
    );
  }

  function updateEngine() {
    if (!BUNDLE) return;
    const kin = computeKinematics(state.rpm);

    // Update kinematics card
    document.getElementById("kin-fr").textContent = `${kin.shaft.toFixed(1)} Hz`;
    document.getElementById("kin-bpfo").textContent = `${kin.bpfo.toFixed(1)} Hz`;
    document.getElementById("kin-bpfi").textContent = `${kin.bpfi.toFixed(1)} Hz`;
    document.getElementById("kin-bsf").textContent = `${kin.bsf.toFixed(1)} Hz`;
    document.getElementById("kin-ftf").textContent = `${kin.ftf.toFixed(1)} Hz`;
    document.getElementById("kin-2bpfo").textContent = `${(2 * kin.bpfo).toFixed(1)} Hz`;

    let data;
    const usePreset = isUsingPreset();
    const modePill = document.getElementById("engine-mode-pill");
    const modeText = document.getElementById("engine-mode-text");

    if (usePreset) {
      const p = BUNDLE.presets[state.fault];
      const filt = state.applyFilter;
      data = {
        timeMs: p.time_ms,
        wave: filt ? p.wave_filtered : p.wave_raw,
        fftFreqs: p.fft_freqs,
        fftMag: filt ? p.fft_filtered : p.fft_raw,
        envFreqs: p.env_freqs,
        envMag: filt ? p.env_filtered : p.env_raw,
        features: filt ? p.features_filtered : p.features_raw,
      };
      modePill.className = "mode-pill mode-preset";
      modeText.textContent = "Python-Verified Preset (1800 RPM)";
    } else {
      const rawSig = synthesizeLiveSignal(
        state.fault,
        state.rpm,
        state.severity,
        state.snrDb,
        state.mainsHum
      );
      data = computeLiveAnalysis(rawSig, state.rpm, state.applyFilter);
      modePill.className = "mode-pill mode-live";
      modeText.textContent = "Live JS DSP Engine (12 kHz)";
    }

    const inference = runEdgeInference(data.features);
    lastRenderPayload = { data, kin, inference };

    renderCharts(data, kin);
    renderInference(inference, data.features);
  }

  function renderCharts(data, kin) {
    // 1. Time-Domain
    let maxAbs = 0.25;
    for (let i = 0; i < data.wave.length; i++) {
      const a = Math.abs(data.wave[i]);
      if (a > maxAbs) maxAbs = a;
    }
    const yLim = Math.ceil(maxAbs * 11.5) / 10;
    document.getElementById("badge-rms").textContent = `RMS: ${data.features[0].toFixed(3)} g`;
    document.getElementById("badge-peak").textContent = `Peak: ${data.features[1].toFixed(3)} g`;

    drawLineChart(document.getElementById("canvas-time"), {
      xs: data.timeMs,
      ys: data.wave,
      xMin: 0,
      xMax: 150,
      yMin: -yLim,
      yMax: yLim,
      color: "#00e5ff",
      fillColor: null,
      xUnit: "ms",
      yUnit: "Accel (g)",
      zeroLine: true,
      markers: [],
    });

    // 2. FFT Magnitude Spectrum (0-500 Hz)
    let fftMax = 0.08;
    for (let i = 0; i < data.fftMag.length; i++) {
      if (data.fftMag[i] > fftMax) fftMax = data.fftMag[i];
    }
    drawLineChart(document.getElementById("canvas-fft"), {
      xs: data.fftFreqs,
      ys: data.fftMag,
      xMin: 0,
      xMax: 500,
      yMin: 0,
      yMax: fftMax * 1.18,
      color: "#00e5ff",
      fillColor: "rgba(0, 229, 255, 0.14)",
      xUnit: "Hz",
      yUnit: "Mag (g)",
      zeroLine: false,
      markers: [
        { x: kin.shaft, label: "1X", color: "#00e5ff" },
        { x: 2 * kin.shaft, label: "2X", color: "#00e5ff" },
        { x: 3 * kin.shaft, label: "3X", color: "#00e5ff" },
        { x: 50.0, label: "50Hz", color: "#f43f5e" },
        { x: kin.bpfo, label: "BPFO", color: "#f59e0b" },
      ],
    });

    // 3. Hilbert Envelope Spectrum (0-400 Hz)
    let envMax = 0.05;
    for (let i = 0; i < data.envMag.length; i++) {
      if (data.envMag[i] > envMax) envMax = data.envMag[i];
    }
    drawLineChart(document.getElementById("canvas-env"), {
      xs: data.envFreqs,
      ys: data.envMag,
      xMin: 0,
      xMax: 400,
      yMin: 0,
      yMax: envMax * 1.2,
      color: "#f59e0b",
      fillColor: "rgba(245, 158, 11, 0.16)",
      xUnit: "Hz",
      yUnit: "Env (g)",
      zeroLine: false,
      markers: [
        { x: kin.bpfo, label: "BPFO", color: "#f59e0b" },
        { x: 2 * kin.bpfo, label: "2xBPFO", color: "#f59e0b" },
        { x: kin.bpfi, label: "BPFI", color: "#a78bfa" },
      ],
    });
  }

  function renderInference(inf, features) {
    const badge = document.getElementById("pred-class-badge");
    const confEl = document.getElementById("pred-confidence");
    const noteEl = document.getElementById("pred-note");

    badge.textContent = CLASS_LABELS[inf.className] || inf.className;
    confEl.textContent = `${(inf.confidence * 100).toFixed(1)}%`;

    if (state.fault === "unknown_ood_fault" && inf.anomalyScore > 60) {
      badge.className = "pred-badge danger";
      noteEl.textContent =
        "Closed-set MLP maps to nearest known class, while Mahalanobis OOD detector flags severe unseen anomaly.";
    } else if (inf.className === "healthy") {
      badge.className = "pred-badge";
      noteEl.textContent = "Nominal vibration signature within healthy baseline envelope.";
    } else {
      badge.className = "pred-badge fault";
      noteEl.textContent = `Fault signature isolated via 18-D time, Welch PSD, and Hilbert envelope features.`;
    }

    // 5 Probability bars
    const probList = document.getElementById("prob-list");
    probList.innerHTML = BUNDLE.class_names
      .map((cls, idx) => {
        const pct = inf.probs[idx] * 100;
        const isTop = idx === inf.classIdx;
        const barColor = CLASS_COLORS[cls] || "#00e5ff";
        return `
          <div class="prob-row ${isTop ? "top" : ""}">
            <div class="prob-meta">
              <span class="prob-name">${CLASS_LABELS[cls] || cls}</span>
              <span class="prob-pct">${pct.toFixed(1)}%</span>
            </div>
            <div class="prob-track">
              <div class="prob-fill" style="width:${Math.max(0.8, pct).toFixed(2)}%;background:${barColor};"></div>
            </div>
          </div>
        `;
      })
      .join("");

    // Mahalanobis Anomaly Meter (log1p scaled so threshold 4.15 & OOD 110+ are both clear)
    const scoreEl = document.getElementById("anomaly-score-val");
    const thrEl = document.getElementById("anomaly-thr-val");
    const pillEl = document.getElementById("anomaly-status-pill");
    const fillEl = document.getElementById("anomaly-meter-fill");
    const thrMarker = document.getElementById("anomaly-thr-marker");
    const thrLabel = document.getElementById("meter-thr-label");

    scoreEl.textContent = inf.anomalyScore.toFixed(2);
    scoreEl.className = `anom-big mono-val ${inf.isAnomaly ? "coral" : "emerald"}`;
    thrEl.textContent = inf.threshold.toFixed(2);
    thrLabel.textContent = `${inf.threshold.toFixed(2)} (Thr)`;

    const maxLog = Math.log1p(140.0);
    const scorePct = Math.min(100, (Math.log1p(inf.anomalyScore) / maxLog) * 100);
    const thrPct = Math.min(100, (Math.log1p(inf.threshold) / maxLog) * 100);

    fillEl.style.width = `${scorePct.toFixed(1)}%`;
    fillEl.style.background = inf.isAnomaly
      ? "linear-gradient(90deg, #f59e0b 0%, #f43f5e 100%)"
      : "#10b981";
    thrMarker.style.left = `${thrPct.toFixed(1)}%`;

    if (inf.isAnomaly) {
      pillEl.textContent = "OOD ANOMALY DETECTED";
      pillEl.className = "status-pill status-ood";
    } else {
      pillEl.textContent = "NORMAL";
      pillEl.className = "status-pill status-normal";
    }

    // Live 18-D Feature Telemetry
    const featGrid = document.getElementById("feature-grid");
    featGrid.innerHTML = KEY_FEATURES.map(
      (f) => `
        <div class="feat-cell">
          <span class="feat-k">${f.label}</span>
          <span class="feat-v">${f.fmt(features[f.idx])}</span>
        </div>
      `
    ).join("");
  }

  // --- Populate Benchmarks & C99 Viewer ---
  function highlightC99(source) {
    const escaped = source
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;");

    return escaped.replace(
      /(\/\*[\s\S]*?\*\/|\/\/[^\n]*|"(?:\\.|[^"\\])*"|^\s*#\w+[^\n]*|\b(?:static|const|inline|float|int|bool|void|for|if|return|NULL)\b|\b-?\d+(?:\.\d+)?(?:e[+-]?\d+)?f?\b)/gm,
      (match) => {
        if (match.startsWith("/*") || match.startsWith("//")) {
          return `<span class="tok-com">${match}</span>`;
        }
        if (match.startsWith('"')) {
          return `<span class="tok-str">${match}</span>`;
        }
        if (match.trimStart().startsWith("#")) {
          return `<span class="tok-pre">${match}</span>`;
        }
        if (/^-?\d/.test(match)) {
          return `<span class="tok-num">${match}</span>`;
        }
        return `<span class="tok-kw">${match}</span>`;
      }
    );
  }

  function populateStaticTabs() {
    const b = BUNDLE.benchmarks;
    if (b) {
      document.getElementById("kpi-notch").textContent = `${b.notch_attenuation_db.toFixed(2)} dB`;
      document.getElementById("kpi-acc").textContent = `${(b.test_accuracy * 100).toFixed(1)}%`;
      document.getElementById("kpi-f1").textContent = `Macro F1: ${b.macro_f1.toFixed(4)} (${b.c99_export.num_samples_verified} samples)`;
      document.getElementById("kpi-auroc").textContent = b.anomaly_detection.auroc.toFixed(4);
      document.getElementById("kpi-anom-f1").textContent = `Binary F1: ${b.anomaly_detection.f1.toFixed(4)} (Thr ${b.anomaly_detection.threshold.toFixed(2)})`;
      document.getElementById("kpi-parity").textContent = b.c99_export.max_prob_diff.toExponential(2);
      document.getElementById("kpi-mem").textContent = `${b.c99_export.flash_bytes.toLocaleString()} B / ${b.c99_export.ram_bytes} B`;
    }

    const codeEl = document.getElementById("c99-code");
    codeEl.innerHTML = highlightC99(BUNDLE.c99_header);
    const snippetEl = document.getElementById("mcu-snippet");
    snippetEl.innerHTML = highlightC99(snippetEl.textContent);
  }

  // --- Event Listeners ---
  function bindEvents() {
    // Tab switching
    document.querySelectorAll(".tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const target = btn.dataset.tab;
        document.querySelectorAll(".tab-btn").forEach((b) => {
          b.classList.toggle("active", b === btn);
          b.setAttribute("aria-selected", String(b === btn));
        });
        document.querySelectorAll(".tab-panel").forEach((p) => {
          p.classList.toggle("active", p.id === `tab-${target}`);
        });
        if (target === "tester" && lastRenderPayload) {
          renderCharts(lastRenderPayload.data, lastRenderPayload.kin);
        }
      });
    });

    // Fault buttons
    document.querySelectorAll(".fault-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.fault = btn.dataset.fault;
        document.querySelectorAll(".fault-btn").forEach((b) => b.classList.toggle("active", b === btn));
        // Snap severity to preset default when switching presets at 1800 RPM
        if (state.rpm === 1800 && state.snrDb === 12.0 && state.mainsHum) {
          const defSev = state.fault === "unknown_ood_fault" ? 2.0 : 1.0;
          state.severity = defSev;
          document.getElementById("slider-severity").value = String(defSev);
          document.getElementById("val-severity").textContent = `${defSev.toFixed(2)}×`;
        }
        updateEngine();
      });
    });

    // Sliders
    const rpmSlider = document.getElementById("slider-rpm");
    rpmSlider.addEventListener("input", () => {
      state.rpm = Number(rpmSlider.value);
      document.getElementById("val-rpm").textContent = `${state.rpm} RPM`;
      updateEngine();
    });

    const sevSlider = document.getElementById("slider-severity");
    sevSlider.addEventListener("input", () => {
      state.severity = Number(sevSlider.value);
      document.getElementById("val-severity").textContent = `${state.severity.toFixed(2)}×`;
      updateEngine();
    });

    const snrSlider = document.getElementById("slider-snr");
    snrSlider.addEventListener("input", () => {
      state.snrDb = Number(snrSlider.value);
      document.getElementById("val-snr").textContent = `${state.snrDb.toFixed(1)} dB`;
      updateEngine();
    });

    // Toggles
    const mainsToggle = document.getElementById("toggle-mains");
    mainsToggle.addEventListener("change", () => {
      state.mainsHum = mainsToggle.checked;
      updateEngine();
    });

    const filterToggle = document.getElementById("toggle-filter");
    filterToggle.addEventListener("change", () => {
      state.applyFilter = filterToggle.checked;
      updateEngine();
    });

    // Reset preset button
    document.getElementById("btn-reset-preset").addEventListener("click", () => {
      const defSev = state.fault === "unknown_ood_fault" ? 2.0 : 1.0;
      state.rpm = 1800;
      state.severity = defSev;
      state.snrDb = 12.0;
      state.mainsHum = true;
      state.applyFilter = true;
      rpmSlider.value = "1800";
      sevSlider.value = String(defSev);
      snrSlider.value = "12.0";
      mainsToggle.checked = true;
      filterToggle.checked = true;
      document.getElementById("val-rpm").textContent = "1800 RPM";
      document.getElementById("val-severity").textContent = `${defSev.toFixed(2)}×`;
      document.getElementById("val-snr").textContent = "12.0 dB";
      updateEngine();
    });

    // C99 copy & download
    document.getElementById("btn-copy-c99").addEventListener("click", async () => {
      if (!BUNDLE) return;
      const btn = document.getElementById("btn-copy-c99");
      try {
        await navigator.clipboard.writeText(BUNDLE.c99_header);
        btn.textContent = "Copied!";
        setTimeout(() => (btn.textContent = "Copy C99 Header"), 1600);
      } catch {
        btn.textContent = "Copy Failed";
        setTimeout(() => (btn.textContent = "Copy C99 Header"), 1600);
      }
    });

    document.getElementById("btn-download-c99").addEventListener("click", () => {
      if (!BUNDLE) return;
      const blob = new Blob([BUNDLE.c99_header], { type: "text/plain;charset=utf-8" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = "edge_dsp_model.h";
      a.click();
      URL.revokeObjectURL(url);
    });

    // Lightbox for plots
    const lightbox = document.getElementById("lightbox");
    const lbImg = document.getElementById("lightbox-img");
    const lbCap = document.getElementById("lightbox-caption");

    document.querySelectorAll(".gallery-img-wrap").forEach((wrap) => {
      wrap.addEventListener("click", () => {
        lbImg.src = wrap.dataset.img;
        lbImg.alt = wrap.dataset.caption;
        lbCap.textContent = wrap.dataset.caption;
        lightbox.classList.add("open");
        lightbox.setAttribute("aria-hidden", "false");
      });
    });

    const closeLb = () => {
      lightbox.classList.remove("open");
      lightbox.setAttribute("aria-hidden", "true");
    };
    document.getElementById("lightbox-close").addEventListener("click", closeLb);
    lightbox.querySelector(".lightbox-backdrop").addEventListener("click", closeLb);
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape") closeLb();
    });

    // Responsive canvas redraw
    let resizeTimer = null;
    window.addEventListener("resize", () => {
      clearTimeout(resizeTimer);
      resizeTimer = setTimeout(() => {
        if (lastRenderPayload) {
          renderCharts(lastRenderPayload.data, lastRenderPayload.kin);
        }
      }, 90);
    });
  }

  // --- Bootstrap ---
  async function init() {
    bindEvents();
    try {
      const resp = await fetch("data/model_bundle.json");
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      BUNDLE = await resp.json();
      populateStaticTabs();
      updateEngine();
    } catch (err) {
      document.getElementById("engine-mode-text").textContent = `Load error: ${err.message}`;
    }
  }

  init();
})();
