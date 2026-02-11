// ============================================================
// Fart Analyzer 3000 — Real-time audio capture & analysis
// Uses Web Audio API for genuine spectral/temporal analysis.
// Every score and description is derived from measured features.
// ============================================================

(function () {
  "use strict";

  // ---- DOM refs ----
  const btnStart = document.getElementById("btn-start");
  const btnStop = document.getElementById("btn-stop");
  const micStatus = document.getElementById("mic-status");
  const micLabel = document.getElementById("mic-label");
  const waveCanvas = document.getElementById("waveform");
  const specCanvas = document.getElementById("spectrum");
  const levelFill = document.getElementById("level-fill");
  const detectionIndicator = document.getElementById("detection-indicator");
  const resultsDiv = document.getElementById("results");

  const wCtx = waveCanvas.getContext("2d");
  const sCtx = specCanvas.getContext("2d");

  // ---- Audio state ----
  let audioCtx = null;
  let analyserTime = null;   // for waveform
  let analyserFreq = null;   // for spectrum (larger FFT)
  let micStream = null;
  let source = null;
  let rafId = null;
  let listening = false;

  // ---- Detection state ----
  const SILENCE_THRESHOLD = 0.02;      // RMS below this = silence
  const ONSET_THRESHOLD = 0.03;        // RMS above this = sound onset
  const TAIL_SILENCE_MS = 400;         // silence after sound before we finalize
  const MIN_DURATION_MS = 80;          // ignore clicks shorter than this

  let inEvent = false;
  let eventStart = 0;
  let lastAboveSilence = 0;

  // Buffers that accumulate during a sound event
  let eventRmsHistory = [];       // RMS per frame
  let eventSpectrumSnapshots = []; // frequency snapshots
  let eventPeakRms = 0;

  // Session history
  let history = [];

  // ---- Start / stop ----
  btnStart.addEventListener("click", startListening);
  btnStop.addEventListener("click", stopListening);

  async function startListening() {
    try {
      micStream = await navigator.mediaDevices.getUserMedia({ audio: true });
    } catch (e) {
      alert("Microphone access is required.\n\n" + e.message);
      return;
    }

    audioCtx = new (window.AudioContext || window.webkitAudioContext)();
    source = audioCtx.createMediaStreamSource(micStream);

    // Analyser for waveform (small FFT, fast)
    analyserTime = audioCtx.createAnalyser();
    analyserTime.fftSize = 2048;

    // Analyser for spectrum (larger FFT for frequency resolution)
    analyserFreq = audioCtx.createAnalyser();
    analyserFreq.fftSize = 8192;
    analyserFreq.smoothingTimeConstant = 0.3;

    source.connect(analyserTime);
    source.connect(analyserFreq);

    listening = true;
    btnStart.disabled = true;
    btnStop.disabled = false;
    micStatus.className = "status-dot online";
    micLabel.textContent = "Listening...";
    resultsDiv.classList.add("hidden");
    detectionIndicator.classList.add("hidden");

    resetEvent();
    tick();
  }

  function stopListening() {
    listening = false;
    cancelAnimationFrame(rafId);
    if (micStream) micStream.getTracks().forEach((t) => t.stop());
    if (audioCtx) audioCtx.close();
    audioCtx = null;
    btnStart.disabled = false;
    btnStop.disabled = true;
    micStatus.className = "status-dot offline";
    micLabel.textContent = "Microphone Off";

    // If we were mid-event, finalize it
    if (inEvent && eventRmsHistory.length > 0) finalizeEvent();
  }

  // ---- Main loop ----
  function tick() {
    if (!listening) return;
    rafId = requestAnimationFrame(tick);

    const timeBuf = new Float32Array(analyserTime.fftSize);
    analyserTime.getFloatTimeDomainData(timeBuf);

    const freqBuf = new Uint8Array(analyserFreq.frequencyBinCount);
    analyserFreq.getByteFrequencyData(freqBuf);

    const rms = calcRMS(timeBuf);

    // Update visuals
    drawWaveform(timeBuf);
    drawSpectrum(freqBuf);
    updateLevel(rms);

    // Event detection
    const now = performance.now();

    if (!inEvent) {
      if (rms >= ONSET_THRESHOLD) {
        // New sound event starts
        inEvent = true;
        eventStart = now;
        lastAboveSilence = now;
        detectionIndicator.classList.remove("hidden");
        resultsDiv.classList.add("hidden");
      }
    }

    if (inEvent) {
      eventRmsHistory.push(rms);
      if (rms > eventPeakRms) eventPeakRms = rms;

      // Snapshot the spectrum every ~3 frames for memory
      if (eventSpectrumSnapshots.length < 500 && eventRmsHistory.length % 3 === 0) {
        eventSpectrumSnapshots.push(new Uint8Array(freqBuf));
      }

      if (rms >= SILENCE_THRESHOLD) {
        lastAboveSilence = now;
      }

      // Check if tail silence exceeded
      if (now - lastAboveSilence > TAIL_SILENCE_MS) {
        const durationMs = lastAboveSilence - eventStart;
        if (durationMs >= MIN_DURATION_MS) {
          finalizeEvent();
        } else {
          // Too short, discard
          resetEvent();
          detectionIndicator.classList.add("hidden");
        }
      }
    }
  }

  // ---- Audio math helpers ----
  function calcRMS(buf) {
    let sum = 0;
    for (let i = 0; i < buf.length; i++) sum += buf[i] * buf[i];
    return Math.sqrt(sum / buf.length);
  }

  // ---- Feature extraction ----
  function extractFeatures() {
    const sampleRate = audioCtx ? audioCtx.sampleRate : 44100;
    const freqBinCount = analyserFreq ? analyserFreq.frequencyBinCount : 4096;
    const freqResolution = sampleRate / (freqBinCount * 2); // Hz per bin

    // Duration
    const framesPerSec = 60; // approximate RAF rate
    const durationSec = eventRmsHistory.length / framesPerSec;

    // Peak RMS -> dB (relative, not calibrated)
    const peakDb = 20 * Math.log10(Math.max(eventPeakRms, 1e-10));

    // Average RMS
    const avgRms = eventRmsHistory.reduce((a, b) => a + b, 0) / eventRmsHistory.length;

    // Temporal variance of RMS (how much the volume wobbles)
    const mean = avgRms;
    const variance = eventRmsHistory.reduce((s, v) => s + (v - mean) ** 2, 0) / eventRmsHistory.length;
    const rmsStdDev = Math.sqrt(variance);

    // Average spectrum across all snapshots
    const numBins = freqBinCount;
    const avgSpectrum = new Float64Array(numBins);
    for (const snap of eventSpectrumSnapshots) {
      for (let i = 0; i < snap.length; i++) avgSpectrum[i] += snap[i];
    }
    const snapCount = Math.max(eventSpectrumSnapshots.length, 1);
    for (let i = 0; i < numBins; i++) avgSpectrum[i] /= snapCount;

    // Dominant frequency (bin with max energy, ignoring DC)
    let maxBin = 1;
    let maxVal = 0;
    for (let i = 1; i < numBins; i++) {
      if (avgSpectrum[i] > maxVal) { maxVal = avgSpectrum[i]; maxBin = i; }
    }
    const dominantFreq = maxBin * freqResolution;

    // Spectral centroid
    let weightedSum = 0;
    let totalEnergy = 0;
    for (let i = 1; i < numBins; i++) {
      const freq = i * freqResolution;
      weightedSum += freq * avgSpectrum[i];
      totalEnergy += avgSpectrum[i];
    }
    const spectralCentroid = totalEnergy > 0 ? weightedSum / totalEnergy : 0;

    // Spectral spread (standard deviation around centroid)
    let spreadSum = 0;
    for (let i = 1; i < numBins; i++) {
      const freq = i * freqResolution;
      spreadSum += avgSpectrum[i] * (freq - spectralCentroid) ** 2;
    }
    const spectralSpread = totalEnergy > 0 ? Math.sqrt(spreadSum / totalEnergy) : 0;

    // Spectral entropy (measure of how "spread out" energy is across bins)
    // Higher entropy = more noise-like; lower = more tonal
    const norm = new Float64Array(numBins);
    let sum = 0;
    for (let i = 0; i < numBins; i++) { norm[i] = avgSpectrum[i] + 1e-12; sum += norm[i]; }
    let entropy = 0;
    for (let i = 0; i < numBins; i++) {
      const p = norm[i] / sum;
      entropy -= p * Math.log2(p);
    }
    const maxEntropy = Math.log2(numBins);
    const normalizedEntropy = entropy / maxEntropy; // 0-1

    // Spectral flux (variation across snapshots)
    let fluxSum = 0;
    for (let i = 1; i < eventSpectrumSnapshots.length; i++) {
      let diff = 0;
      for (let b = 0; b < eventSpectrumSnapshots[i].length; b++) {
        diff += (eventSpectrumSnapshots[i][b] - eventSpectrumSnapshots[i - 1][b]) ** 2;
      }
      fluxSum += Math.sqrt(diff);
    }
    const avgFlux = eventSpectrumSnapshots.length > 1 ? fluxSum / (eventSpectrumSnapshots.length - 1) : 0;

    // Low-frequency energy ratio (energy below 500 Hz vs total)
    const lowCutBin = Math.floor(500 / freqResolution);
    let lowEnergy = 0;
    for (let i = 0; i < lowCutBin && i < numBins; i++) lowEnergy += avgSpectrum[i];
    const lowRatio = totalEnergy > 0 ? lowEnergy / totalEnergy : 0;

    return {
      durationSec,
      peakDb,
      avgRms,
      eventPeakRms,
      rmsStdDev,
      dominantFreq,
      spectralCentroid,
      spectralSpread,
      normalizedEntropy,
      avgFlux,
      lowRatio,
      variance,
      numSnapshots: eventSpectrumSnapshots.length,
    };
  }

  // ---- Scoring ----
  function computeScores(f) {
    // Volume score: based on peak RMS mapped to 0-25
    // Typical mic RMS for nearby sounds: 0.01 (quiet) to 0.5+ (loud)
    const volRaw = Math.min(f.eventPeakRms / 0.35, 1);
    const volumeScore = Math.round(volRaw * 25);

    // Duration score: sweet spot around 1-3 seconds, taper off after
    let durNorm;
    if (f.durationSec < 0.2) durNorm = f.durationSec / 0.2 * 0.3;
    else if (f.durationSec < 0.5) durNorm = 0.3 + (f.durationSec - 0.2) / 0.3 * 0.3;
    else if (f.durationSec < 2.0) durNorm = 0.6 + (f.durationSec - 0.5) / 1.5 * 0.35;
    else if (f.durationSec < 5.0) durNorm = 0.95 + (f.durationSec - 2.0) / 3.0 * 0.05;
    else durNorm = 1.0;
    const durationScore = Math.round(Math.min(durNorm, 1) * 25);

    // Tonal quality: combination of low-frequency dominance and spectral centroid
    // Farts are characteristically low-frequency with interesting harmonics
    const centroidNorm = 1 - Math.min(f.spectralCentroid / 4000, 1); // lower centroid = more fart-like
    const lowBonus = f.lowRatio;  // more low energy = good
    const fluxNorm = Math.min(f.avgFlux / 300, 1); // some spectral movement is interesting
    const tonalRaw = centroidNorm * 0.4 + lowBonus * 0.35 + fluxNorm * 0.25;
    const tonalScore = Math.round(Math.min(tonalRaw, 1) * 25);

    // Uniqueness: entropy, temporal variance, spectral spread
    const entropyContrib = f.normalizedEntropy; // higher = more chaotic = more unique
    const varianceNorm = Math.min(f.rmsStdDev / 0.1, 1); // more volume wobble = unique
    const spreadNorm = Math.min(f.spectralSpread / 3000, 1);
    const uniqueRaw = entropyContrib * 0.4 + varianceNorm * 0.35 + spreadNorm * 0.25;
    const uniqueScore = Math.round(Math.min(uniqueRaw, 1) * 25);

    const total = volumeScore + durationScore + tonalScore + uniqueScore;

    return { volumeScore, durationScore, tonalScore, uniqueScore, total };
  }

  function gradeFromScore(total) {
    if (total >= 90) return "S";
    if (total >= 80) return "A+";
    if (total >= 70) return "A";
    if (total >= 60) return "B+";
    if (total >= 50) return "B";
    if (total >= 40) return "C";
    if (total >= 30) return "D";
    return "F";
  }

  // ---- Description generator ----
  // Builds a unique description from actual measured features.
  function generateDescription(f, scores) {
    const parts = [];

    // Opening based on duration
    if (f.durationSec < 0.2) {
      parts.push(pick(["A quick, snappy burst", "A brief, punchy pop", "A fleeting blip", "A sharp, staccato puff"]));
    } else if (f.durationSec < 0.6) {
      parts.push(pick(["A moderate-length emission", "A solid, respectable toot", "A well-proportioned blast", "A measured release"]));
    } else if (f.durationSec < 2.0) {
      parts.push(pick(["An extended performance", "A drawn-out, confident rumble", "A lengthy, sustained affair", "A lingering declaration"]));
    } else {
      parts.push(pick(["An epic, marathon-length expulsion", "A truly heroic, extended release", "An endurance-class emission of remarkable stamina", "A saga-length auditory journey"]));
    }

    // Volume description
    if (f.eventPeakRms < 0.03) {
      parts.push(pick(["so quiet it barely registered on our sensors", "whisper-quiet, almost apologetic", "at a volume best described as 'stealth mode'"]));
    } else if (f.eventPeakRms < 0.1) {
      parts.push(pick(["at a modest, conversational volume", "of moderate intensity", "with a polite but unmistakable presence"]));
    } else if (f.eventPeakRms < 0.25) {
      parts.push(pick(["with commanding volume", "loud enough to turn heads", "with a forceful, assertive amplitude"]));
    } else {
      parts.push(pick(["at absolutely thunderous volume", "with wall-shaking intensity", "at a decibel level that demands respect and possibly structural inspection"]));
    }

    // Frequency character
    if (f.dominantFreq < 150) {
      parts.push(pick(["Its tone was a deep, rumbling bass", "Dominated by subwoofer-worthy low frequencies", "Featuring an impressively deep fundamental tone"]));
    } else if (f.dominantFreq < 400) {
      parts.push(pick(["Its tonal character sat in the classic mid-low range", "With a warm, baritone quality", "Featuring the traditional resonant mid-bass timbre"]));
    } else if (f.dominantFreq < 1000) {
      parts.push(pick(["Its pitch landed in an unusually high mid-range", "With a surprisingly melodic, mid-frequency character", "Featuring a tenor-range tonality not often heard"]));
    } else {
      parts.push(pick(["Its dominant frequency was remarkably high-pitched", "With an almost whistling, treble-heavy quality", "Emitting a squeaky, high-frequency signature"]));
    }

    // Entropy / complexity
    if (f.normalizedEntropy < 0.5) {
      parts.push(pick(["and a relatively clean, tonal sound.", "producing a focused, pure note.", "with minimal spectral complexity."]));
    } else if (f.normalizedEntropy < 0.75) {
      parts.push(pick(["with moderate harmonic richness.", "showing a blend of tone and turbulence.", "carrying an interesting mix of harmonics."]));
    } else {
      parts.push(pick(["with chaotic, broadband spectral energy.", "presenting a gloriously complex wall of sound.", "displaying maximum acoustic entropy."]));
    }

    // Temporal variance flavor
    if (f.rmsStdDev > 0.05) {
      parts.push(pick([
        "Notable volume fluctuations gave it a dynamic, 'fluttering' character.",
        "The amplitude modulation suggested a multi-stage release mechanism.",
        "Impressive temporal dynamics revealed a complex internal process.",
      ]));
    }

    // Spectral centroid color
    const centroidHz = Math.round(f.spectralCentroid);
    parts.push(`Spectral centroid measured at ${centroidHz} Hz — ${
      centroidHz < 300 ? pick(["warm and dark", "bassy and full-bodied", "rich and cavernous"]) :
      centroidHz < 800 ? pick(["balanced and natural", "well-centered", "classically resonant"]) :
      pick(["bright and airy", "unexpectedly sparkly", "crisp and cutting"])
    }.`);

    return parts.join(", ").replace(/, (\.)/, "$1").replace(/,\s*$/, ".");
  }

  function pick(arr) {
    return arr[Math.floor(Math.random() * arr.length)];
  }

  // ---- Finalize a detected event ----
  function finalizeEvent() {
    detectionIndicator.classList.add("hidden");

    const features = extractFeatures();
    const scores = computeScores(features);
    const grade = gradeFromScore(scores.total);
    const desc = generateDescription(features, scores);

    // Populate results
    animateNumber("total-score", scores.total);
    document.getElementById("grade-badge").textContent = grade;
    document.getElementById("grade-badge").className = "grade-" + grade.replace("+", "plus");

    setBar("volume", scores.volumeScore, 25);
    setBar("duration", scores.durationScore, 25);
    setBar("tonal", scores.tonalScore, 25);
    setBar("unique", scores.uniqueScore, 25);

    document.getElementById("description-text").textContent = desc;

    // Raw stats
    document.getElementById("stat-db").textContent = features.peakDb.toFixed(1) + " dB (rel)";
    document.getElementById("stat-duration").textContent = features.durationSec.toFixed(2) + " s";
    document.getElementById("stat-freq").textContent = Math.round(features.dominantFreq) + " Hz";
    document.getElementById("stat-centroid").textContent = Math.round(features.spectralCentroid) + " Hz";
    document.getElementById("stat-entropy").textContent = features.normalizedEntropy.toFixed(3);
    document.getElementById("stat-spread").textContent = Math.round(features.spectralSpread) + " Hz";
    document.getElementById("stat-variance").textContent = features.rmsStdDev.toFixed(4);

    resultsDiv.classList.remove("hidden");

    // Add to history
    history.push({
      time: new Date().toLocaleTimeString(),
      score: scores.total,
      grade: grade,
      duration: features.durationSec.toFixed(2),
      peakDb: features.peakDb.toFixed(1),
      dominantFreq: Math.round(features.dominantFreq),
    });
    renderHistory();

    resetEvent();
  }

  function resetEvent() {
    inEvent = false;
    eventStart = 0;
    lastAboveSilence = 0;
    eventRmsHistory = [];
    eventSpectrumSnapshots = [];
    eventPeakRms = 0;
  }

  // ---- UI helpers ----
  function setBar(name, val, max) {
    const pct = (val / max) * 100;
    document.getElementById("bar-" + name).style.width = pct + "%";
    document.getElementById("val-" + name).textContent = val + "/" + max;
  }

  function animateNumber(id, target) {
    const el = document.getElementById(id);
    let current = 0;
    const step = Math.max(1, Math.floor(target / 30));
    const iv = setInterval(() => {
      current += step;
      if (current >= target) { current = target; clearInterval(iv); }
      el.textContent = current;
    }, 20);
  }

  function renderHistory() {
    const container = document.getElementById("history-list");
    container.innerHTML = "";
    for (let i = history.length - 1; i >= 0; i--) {
      const h = history[i];
      const div = document.createElement("div");
      div.className = "history-item";
      div.innerHTML = `<span class="hist-time">${h.time}</span>
        <span class="hist-score">${h.score}/100 (${h.grade})</span>
        <span class="hist-detail">${h.duration}s | ${h.peakDb} dB | ${h.dominantFreq} Hz</span>`;
      container.appendChild(div);
    }
  }

  // ---- Visualization ----
  function drawWaveform(buf) {
    const w = waveCanvas.width;
    const h = waveCanvas.height;
    wCtx.fillStyle = "#1a1a2e";
    wCtx.fillRect(0, 0, w, h);

    wCtx.lineWidth = 1.5;
    wCtx.strokeStyle = "#00d4ff";
    wCtx.beginPath();

    const sliceWidth = w / buf.length;
    let x = 0;
    for (let i = 0; i < buf.length; i++) {
      const y = (0.5 + buf[i] * 0.5) * h;
      if (i === 0) wCtx.moveTo(x, y);
      else wCtx.lineTo(x, y);
      x += sliceWidth;
    }
    wCtx.stroke();
  }

  function drawSpectrum(buf) {
    const w = specCanvas.width;
    const h = specCanvas.height;
    sCtx.fillStyle = "#1a1a2e";
    sCtx.fillRect(0, 0, w, h);

    // Only draw first ~600 bins (lower frequencies, more relevant)
    const binsToShow = Math.min(buf.length, 600);
    const barWidth = w / binsToShow;

    for (let i = 0; i < binsToShow; i++) {
      const val = buf[i] / 255;
      const barH = val * h;

      // Color gradient: blue -> cyan -> green -> yellow -> red
      const hue = (1 - val) * 240; // 240 blue -> 0 red
      sCtx.fillStyle = `hsl(${hue}, 100%, ${40 + val * 30}%)`;
      sCtx.fillRect(i * barWidth, h - barH, barWidth + 0.5, barH);
    }
  }

  function updateLevel(rms) {
    const pct = Math.min(rms / 0.3 * 100, 100);
    levelFill.style.width = pct + "%";

    if (pct < 20) levelFill.style.background = "#22c55e";
    else if (pct < 50) levelFill.style.background = "#eab308";
    else if (pct < 75) levelFill.style.background = "#f97316";
    else levelFill.style.background = "#ef4444";
  }
})();
