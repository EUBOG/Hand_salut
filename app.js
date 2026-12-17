(() => {
  "use strict";

  const VISION_MODULE_URL = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/vision_bundle.mjs";
  const WASM_URL = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm";
  const MODEL_URL = "https://storage.googleapis.com/mediapipe-models/gesture_recognizer/gesture_recognizer/float16/1/gesture_recognizer.task";

  // Пороги и настройки эффектов. Задержка перед снегопадом — palmStillDelayMs.
  const SETTINGS = {
    recognitionIntervalMs: 50,
    palmStillDistance: 0.055,   // нормализованные координаты
    palmStillDelayMs: 500,      // <-- здесь менять задержку покоя ладони
    snowflakesPerSecond: 26,
    maxSnowflakes: 180,
    burstScore: 0.5,
    burstCooldownMs: 700,
    waveWindowMs: 600,        // окно истории точки 9 — увеличили, чтобы взмах реже пропускался
    waveGapMs: 350,           // разрыв между измерениями
    waveMinSamples: 3,        // минимум последовательных измерений
    waveDistanceRatio: 0.15,  // доля ширины кадра по X — порог снижен
    waveCooldownMs: 900,      // пауза перед следующим взмахом
    volleySparkCount: 160,
    volleyLifeMinMs: 1300,
    volleyLifeMaxMs: 2300,
    goldFadeMs: 2000,         // затухание участков золотого штриха
    goldGapMs: 200,           // разрыв, завершающий штрих
    victoryAbsenceMs: 200,    // потеря руки, после которой флаг Victory снимается
    victoryDurationMs: 3000,  // время жизни конфетти
    victoryPieceCount: 72,
    thumbEffectMs: 1500,      // «факел» и «дождь»
    thumbPieceCount: 90,
    heartEffectMs: 2200,      // три растущих подряд сердца ILoveYou
    heartPieceCount: 54,
    heartCount: 3,            // сколько сердец подряд
    heartDelayMs: 320,        // задержка между сердцами
    heartGrowMs: 800,         // рост от маленького до крупного
    heartFadeMs: 500,         // затухание каждого сердца
  };

  const CONFETTI_COLORS = ["#ff5d8f", "#ffd166", "#4cc9f0", "#9b5de5", "#06d6a0", "#ff9f1c", "#f72585"];

  const GESTURE_NAMES = {
    None: "Не определён",
    Open_Palm: "Открытая ладонь",
    Closed_Fist: "Сжатый кулак",
    Pointing_Up: "Указательный вверх",
    Thumb_Down: "Большой палец вниз",
    Thumb_Up: "Большой палец вверх",
    Victory: "Знак победы",
    ILoveYou: "Я тебя люблю",
  };

  const HAND_CONNECTIONS = [
    [0, 1], [1, 2], [2, 3], [3, 4],
    [0, 5], [5, 6], [6, 7], [7, 8],
    [5, 9], [9, 10], [10, 11], [11, 12],
    [9, 13], [13, 14], [14, 15], [15, 16],
    [13, 17], [17, 18], [18, 19], [19, 20], [0, 17],
  ];

  const video = document.getElementById("video");
  const canvas = document.getElementById("effects");
  const stage = document.getElementById("stage");
  const viewport = document.getElementById("viewport");
  const placeholder = document.getElementById("placeholder");
  const startButton = document.getElementById("startButton");
  const stopButton = document.getElementById("stopButton");
  const showLandmarks = document.getElementById("showLandmarks");
  const helpButton = document.getElementById("helpButton");
  const helpPanel = document.getElementById("gestureHelp");
  const helpClose = document.getElementById("helpClose");
  const statusText = document.getElementById("statusText");
  const loadText = document.getElementById("loadText");
  const gestureName = document.getElementById("gestureName");
  const gestureScore = document.getElementById("gestureScore");
  const snowText = document.getElementById("snowText");
  const volleyCountText = document.getElementById("volleyCount");
  const errorText = document.getElementById("errorText");
  const burstCountText = document.getElementById("burstCount");

  const ctx = canvas.getContext("2d");

  const state = {
    stream: null,
    recognizer: null,
    running: false,
    rafId: 0,
    ratio: 16 / 9,
    landmarks: null,
    lastVideoTime: -1,
    lastRecognizeTime: 0,
    lastTrigger: 0,
    lastTime: 0,
    bursts: [],
    snowflakes: [],
    snowSpawnBudget: 0,
    waveHistory: [],
    wavePauseUntil: 0,
    volleys: [],
    volleyCount: 0,
    goldSegments: [],
    goldSparks: [],
    goldLast: null,
    confetti: [],
    torchSparks: [],
    rainSparks: [],
    heartSparks: [],
    victory: {
      latched: false,
      lastHandAt: 0,
    },
    oneShot: {
      name: null,
      active: false,
      lastHandAt: 0,
    },
    palm: {
      tracking: false,
      snowing: false,
      startedAt: 0,
      originX: 0,
      originY: 0,
    },
    burstCount: 0,
  };

  class LoadError extends Error {
    constructor(what, cause) {
      super(`Не удалось загрузить ${what}`);
      this.name = "LoadError";
      this.what = what;
      this.cause = cause;
    }
  }

  function setStatus(text) {
    statusText.textContent = text;
  }

  function setLoading(text) {
    loadText.textContent = text;
  }

  function showError(message) {
    errorText.textContent = message;
    errorText.hidden = false;
  }

  function hideError() {
    errorText.textContent = "";
    errorText.hidden = true;
  }

  function resetGestureLabels() {
    gestureName.textContent = "—";
    gestureName.title = "";
    gestureScore.textContent = "—";
  }

  function clearCanvas() {
    if (!ctx) return;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
  }

  function isFinitePoint(point) {
    return Boolean(point) && Number.isFinite(point.x) && Number.isFinite(point.y);
  }

  function setSnowStatus(text) {
    if (snowText.textContent !== text) snowText.textContent = text;
  }

  function resetPalm() {
    state.palm.tracking = false;
    state.palm.snowing = false;
    state.palm.startedAt = 0;
    state.palm.originX = 0;
    state.palm.originY = 0;
    state.snowSpawnBudget = 0;
  }

  function clearWaveHistory() {
    state.waveHistory.length = 0;
  }

  function clearEffects() {
    state.bursts.length = 0;
    state.volleys.length = 0;
    state.snowflakes.length = 0;
    state.goldSegments.length = 0;
    state.goldSparks.length = 0;
    state.confetti.length = 0;
    state.torchSparks.length = 0;
    state.rainSparks.length = 0;
    state.heartSparks.length = 0;
    state.snowSpawnBudget = 0;
    state.goldLast = null;
    state.victory.latched = false;
    state.oneShot.name = null;
    state.oneShot.active = false;
    resetPalm();
    clearWaveHistory();
  }

  // Отдельная проверка движения: текущая точка сравнивается с первой в окне waveWindowMs.
  function isFastHorizontalWave(samples) {
    if (!Array.isArray(samples) || samples.length < SETTINGS.waveMinSamples) return false;
    const first = samples[0];
    const last = samples[samples.length - 1];
    const elapsed = Math.max(0, last.t - first.t);
    if (elapsed > SETTINGS.waveWindowMs) return false;

    const dx = Math.abs(last.x - first.x);
    const dy = Math.abs(last.y - first.y);
    // Сдвинули порог вниз и разрешили диагональные взмахи — стало срабатывать надёжнее.
    return dx >= SETTINGS.waveDistanceRatio && dx >= dy * 0.6;
  }

  function finishGoldStroke() {
    state.goldLast = null;
  }

  function addGoldPoint(landmark, now) {
    const point = toCanvas(landmark);
    if (!point) {
      finishGoldStroke();
      return;
    }

    if (state.goldLast && now - state.goldLast.t > SETTINGS.goldGapMs) {
      finishGoldStroke();
    }

    state.goldSparks.push({ x: point.x, y: point.y, born: now });
    if (state.goldLast) {
      state.goldSegments.push({
        x1: state.goldLast.x,
        y1: state.goldLast.y,
        x2: point.x,
        y2: point.y,
        born: now,
      });
    }
    state.goldLast = { x: point.x, y: point.y, t: now };
  }

  function updateGold(now) {
    const cutoff = now - SETTINGS.goldFadeMs;
    while (state.goldSegments.length && state.goldSegments[0].born < cutoff) {
      state.goldSegments.shift();
    }
    while (state.goldSparks.length && state.goldSparks[0].born < cutoff) {
      state.goldSparks.shift();
    }
  }

  function drawGold(now) {
    if (!state.goldSegments.length && !state.goldSparks.length) return;

    const base = Math.min(canvas.width, canvas.height);
    const coreWidth = Math.max(1.2, base * 0.0025);
    const sparkRadius = Math.max(2, base * 0.005);

    ctx.save();
    ctx.globalCompositeOperation = "lighter";
    ctx.lineCap = "round";
    ctx.lineJoin = "round";

    for (const segment of state.goldSegments) {
      const alpha = Math.max(0, 1 - (now - segment.born) / SETTINGS.goldFadeMs);
      if (alpha <= 0) continue;

      ctx.beginPath();
      ctx.moveTo(segment.x1, segment.y1);
      ctx.lineTo(segment.x2, segment.y2);
      ctx.strokeStyle = `rgba(255, 190, 70, ${alpha * 0.22})`;
      ctx.lineWidth = coreWidth * 4.5;
      ctx.stroke();
      ctx.strokeStyle = `rgba(255, 245, 190, ${alpha * 0.95})`;
      ctx.lineWidth = coreWidth;
      ctx.stroke();
    }

    for (const spark of state.goldSparks) {
      const alpha = Math.max(0, 1 - (now - spark.born) / SETTINGS.goldFadeMs);
      if (alpha <= 0) continue;

      const gradient = ctx.createRadialGradient(spark.x, spark.y, 0, spark.x, spark.y, sparkRadius);
      gradient.addColorStop(0, `rgba(255, 255, 225, ${alpha})`);
      gradient.addColorStop(0.35, `rgba(255, 215, 110, ${alpha * 0.75})`);
      gradient.addColorStop(1, "rgba(255, 170, 50, 0)");
      ctx.beginPath();
      ctx.arc(spark.x, spark.y, sparkRadius, 0, Math.PI * 2);
      ctx.fillStyle = gradient;
      ctx.fill();
    }

    ctx.restore();
  }

  // Единственная функция перевода точек в координаты холста.
  function toCanvas(landmark) {
    if (!landmark || !Number.isFinite(landmark.x) || !Number.isFinite(landmark.y)) return null;
    return {
      x: (1 - landmark.x) * canvas.width,
      y: landmark.y * canvas.height,
    };
  }

  // Оба слоя получили одинаковый CSS-размер; пропорции задаёт видеопоток.
  function sizeStage() {
    const availableWidth = viewport.clientWidth;
    const availableHeight = viewport.clientHeight;
    if (!availableWidth || !availableHeight) return;

    const width = Math.max(1, Math.min(availableWidth, availableHeight * state.ratio));
    const height = width / state.ratio;
    stage.style.width = `${width}px`;
    stage.style.height = `${height}px`;
  }

  function releaseModel() {
    if (state.recognizer && typeof state.recognizer.close === "function") {
      try {
        state.recognizer.close();
      } catch (error) {
        // Освобождение уже закрытой модели не должно ломать остановку.
      }
    }
    state.recognizer = null;
  }

  function resetState() {
    state.landmarks = null;
    state.lastVideoTime = -1;
    state.lastRecognizeTime = 0;
    state.lastTrigger = 0;
    state.wavePauseUntil = 0;
    state.victory.lastHandAt = 0;
    state.oneShot.lastHandAt = 0;
    clearEffects();
    setSnowStatus("Нет");
    burstCountText.textContent = "0";
    state.burstCount = 0;
    volleyCountText.textContent = "0";
    state.volleyCount = 0;
  }

  function describeError(error) {
    return (error && error.message) || String(error || "неизвестная ошибка");
  }

  async function loadRecognizer() {
    setLoading("Загрузка библиотеки MediaPipe…");
    let vision;
    try {
      vision = await import(VISION_MODULE_URL);
    } catch (error) {
      throw new LoadError("библиотеку MediaPipe (vision_bundle.mjs)", error);
    }

    const { FilesetResolver, GestureRecognizer } = vision || {};
    if (typeof FilesetResolver !== "function" || typeof GestureRecognizer !== "function") {
      throw new LoadError("модули FilesetResolver и GestureRecognizer из vision_bundle.mjs", new Error("Экспорты не найдены"));
    }

    setLoading("Загрузка WASM-файлов MediaPipe…");
    let fileset;
    try {
      fileset = await FilesetResolver.forVisionTasks(WASM_URL);
    } catch (error) {
      throw new LoadError("WASM-файлы MediaPipe", error);
    }

    setLoading("Загрузка модели Gesture Recognizer…");
    try {
      state.recognizer = await GestureRecognizer.createFromOptions(fileset, {
        baseOptions: { modelAssetPath: MODEL_URL },
        runningMode: "VIDEO",
        numHands: 1,
      });
    } catch (error) {
      throw new LoadError("модель Gesture Recognizer (gesture_recognizer.task)", error);
    }

    setLoading("Готова");
  }

  function noteHandAbsence(now) {
    if (now - state.victory.lastHandAt >= SETTINGS.victoryAbsenceMs) {
      state.victory.latched = false;
    }
  }

  function updateVictoryLatch(rawName, landmarks) {
    if (rawName !== "Victory") {
      state.victory.latched = false;
      return false;
    }
    if (state.victory.latched) return false;
    state.victory.latched = true;
    spawnConfetti(landmarks);
    return true;
  }

  function noteHandAbsenceOneShot(now) {
    if (now - state.oneShot.lastHandAt >= SETTINGS.victoryAbsenceMs) {
      state.oneShot.name = null;
      state.oneShot.active = false;
    }
  }

  function syncOneShot(rawName) {
    if (state.oneShot.name && state.oneShot.name !== rawName) {
      state.oneShot.name = null;
      state.oneShot.active = false;
    }
  }

  function fireOnceForGesture(name, rawName, spawner, landmarks) {
    if (rawName !== name) return false;
    if (state.oneShot.active && state.oneShot.name === name) return false;
    state.oneShot.name = name;
    state.oneShot.active = true;
    spawner(landmarks);
    return true;
  }

  function spawnConfetti(landmarks) {
    if (!Array.isArray(landmarks)) return;

    const indexTip = toCanvas(landmarks[8]);
    const middleTip = toCanvas(landmarks[12]);
    if (!indexTip || !middleTip) return;

    const base = Math.min(canvas.width, canvas.height);
    const originX = (indexTip.x + middleTip.x) / 2;
    const originY = Math.min(indexTip.y, middleTip.y) - base * 0.02;
    const duration = SETTINGS.victoryDurationMs / 1000;

    for (let i = 0; i < SETTINGS.victoryPieceCount; i += 1) {
      const angle = -Math.PI * (0.15 + Math.random() * 0.7);
      const speed = base * (0.2 + Math.random() * 0.18);
      const width = base * (0.006 + Math.random() * 0.006);
      const height = width * (0.5 + Math.random() * 0.8);
      state.confetti.push({
        x: originX,
        y: originY,
        vx: Math.cos(angle) * speed,
        vy: Math.sin(angle) * speed,
        width,
        height,
        color: CONFETTI_COLORS[i % CONFETTI_COLORS.length],
        angle: Math.random() * Math.PI,
        spin: (Math.random() - 0.5) * 9,
        life: duration,
        maxLife: duration,
      });
    }
  }

  function updateConfetti(dt) {
    const base = Math.min(canvas.width, canvas.height);
    for (let i = state.confetti.length - 1; i >= 0; i -= 1) {
      const piece = state.confetti[i];
      piece.vy += base * 0.3 * dt;
      piece.x += piece.vx * dt;
      piece.y += piece.vy * dt;
      piece.angle += piece.spin * dt;
      piece.life -= dt;
      if (piece.life <= 0 || piece.y - piece.height > canvas.height) {
        state.confetti.splice(i, 1);
      }
    }
  }

  function drawConfetti() {
    if (!state.confetti.length) return;

    ctx.save();
    for (const piece of state.confetti) {
      const alpha = Math.min(1, piece.life / 0.4);
      ctx.save();
      ctx.translate(piece.x, piece.y);
      ctx.rotate(piece.angle);
      ctx.globalAlpha = alpha;
      ctx.fillStyle = piece.color;
      ctx.fillRect(-piece.width / 2, -piece.height / 2, piece.width, piece.height);
      ctx.restore();
    }
    ctx.restore();
  }

  function spawnTorch(landmarks) {
    const thumb = toCanvas(landmarks[4]);
    if (!thumb) return;

    const base = Math.min(canvas.width, canvas.height);
    const duration = SETTINGS.thumbEffectMs / 1000;
    // Скорость считаем от текущей позиции до верха, чтобы искры точно долетали.
    const rise = Math.max(base * 0.08, thumb.y + base * 0.08);

    for (let i = 0; i < SETTINGS.thumbPieceCount; i += 1) {
      const travelTime = duration * (0.55 + Math.random() * 0.25);
      const x = thumb.x + (Math.random() - 0.5) * base * 0.03;
      state.torchSparks.push({
        x,
        y: thumb.y,
        prevX: x,
        prevY: thumb.y,
        vx: (Math.random() - 0.5) * base * 0.45,
        vy: -rise / Math.max(0.1, travelTime),
        life: duration,
        maxLife: duration,
        size: base * (0.003 + Math.random() * 0.004),
        hue: 18 + Math.random() * 32,
        seed: Math.random() * Math.PI * 2,
        age: 0,
      });
    }
  }

  function updateTorch(dt) {
    const base = Math.min(canvas.width, canvas.height);
    for (let i = state.torchSparks.length - 1; i >= 0; i -= 1) {
      const spark = state.torchSparks[i];
      spark.prevX = spark.x;
      spark.prevY = spark.y;
      spark.age += dt;
      spark.vx += Math.sin(spark.age * 6 + spark.seed) * base * 0.05 * dt;
      spark.vy += base * 0.02 * dt;
      spark.x += spark.vx * dt;
      spark.y += spark.vy * dt;
      spark.life -= dt;
      if (spark.life <= 0) state.torchSparks.splice(i, 1);
    }
  }

  function drawTorch() {
    if (!state.torchSparks.length) return;

    ctx.save();
    ctx.globalCompositeOperation = "lighter";
    ctx.lineCap = "round";
    for (const spark of state.torchSparks) {
      const alpha = Math.max(0, spark.life / spark.maxLife);
      if (alpha <= 0) continue;

      ctx.beginPath();
      ctx.moveTo(spark.prevX, spark.prevY);
      ctx.lineTo(spark.x, spark.y);
      ctx.strokeStyle = `hsla(${spark.hue}, 100%, 55%, ${alpha * 0.28})`;
      ctx.lineWidth = spark.size * 3.5;
      ctx.stroke();

      ctx.beginPath();
      ctx.moveTo(spark.prevX, spark.prevY);
      ctx.lineTo(spark.x, spark.y);
      ctx.strokeStyle = `hsla(${spark.hue + 12}, 100%, 72%, ${alpha * 0.95})`;
      ctx.lineWidth = Math.max(1, spark.size * (0.6 + alpha * 0.6));
      ctx.stroke();
    }
    ctx.restore();
  }

  function spawnRain(landmarks) {
    const thumb = toCanvas(landmarks[4]);
    if (!thumb) return;

    const base = Math.min(canvas.width, canvas.height);
    const duration = SETTINGS.thumbEffectMs / 1000;
    const colors = ["#4cc9f0", "#4361ee", "#72efdd", "#48bfe3", "#5e60ce"];
    // Скорость считаем до низа кадра, чтобы струи доходили до самого края.
    const fall = Math.max(base * 0.08, canvas.height - thumb.y + base * 0.08);

    for (let i = 0; i < SETTINGS.thumbPieceCount; i += 1) {
      const travelTime = duration * (0.55 + Math.random() * 0.25);
      const x = thumb.x + (Math.random() - 0.5) * base * 0.05;
      state.rainSparks.push({
        x,
        y: thumb.y,
        vx: (Math.random() - 0.5) * base * 0.35,
        vy: fall / Math.max(0.1, travelTime),
        life: duration,
        maxLife: duration,
        length: base * (0.02 + Math.random() * 0.025),
        color: colors[i % colors.length],
      });
    }
  }

  function updateRain(dt) {
    const base = Math.min(canvas.width, canvas.height);
    for (let i = state.rainSparks.length - 1; i >= 0; i -= 1) {
      const spark = state.rainSparks[i];
      spark.vy += base * 0.02 * dt;
      spark.x += spark.vx * dt;
      spark.y += spark.vy * dt;
      spark.life -= dt;
      if (spark.life <= 0 || spark.y > canvas.height + spark.length) {
        state.rainSparks.splice(i, 1);
      }
    }
  }

  function drawRain() {
    if (!state.rainSparks.length) return;

    const base = Math.min(canvas.width, canvas.height);
    ctx.save();
    ctx.globalCompositeOperation = "lighter";
    ctx.lineCap = "round";
    for (const spark of state.rainSparks) {
      const alpha = Math.max(0, spark.life / spark.maxLife) * 0.9;
      if (alpha <= 0) continue;

      ctx.beginPath();
      ctx.moveTo(spark.x - spark.vx * 0.03, spark.y - spark.length);
      ctx.lineTo(spark.x, spark.y);
      ctx.strokeStyle = spark.color;
      ctx.globalAlpha = alpha * 0.25;
      ctx.lineWidth = Math.max(1, base * 0.006);
      ctx.stroke();

      ctx.globalAlpha = alpha;
      ctx.lineWidth = Math.max(1, base * 0.002);
      ctx.stroke();
    }
    ctx.restore();
  }

  function clamp(value, min, max) {
    return Math.max(min, Math.min(max, value));
  }

  function spawnHearts(landmarks) {
    const point = toCanvas(landmarks[9] || landmarks[0]);
    if (!point) return;

    const base = Math.min(canvas.width, canvas.height);
    const margin = base * 0.04;
    // Сердце вписывается в кадр: 32 и 30 — примерные размеры контура в безразмерных единицах.
    const targetScale = Math.max(
      base * 0.006,
      Math.min((canvas.width - margin * 2) / 32, (canvas.height - margin * 2) / 30)
    );
    const startScale = base * 0.004;
    const halfWidth = 16 * targetScale;
    const halfHeight = 17 * targetScale;
    const centerX = clamp(
      point.x,
      Math.min(halfWidth, canvas.width / 2),
      Math.max(canvas.width - halfWidth, canvas.width / 2)
    );
    const centerY = clamp(
      point.y,
      Math.min(halfHeight, canvas.height / 2),
      Math.max(canvas.height - halfHeight, canvas.height / 2)
    );
    const count = SETTINGS.heartPieceCount;
    const grow = SETTINGS.heartGrowMs / 1000;
    const fade = SETTINGS.heartFadeMs / 1000;

    for (let heart = 0; heart < SETTINGS.heartCount; heart += 1) {
      const delay = (heart * SETTINGS.heartDelayMs) / 1000;

      for (let i = 0; i < count; i += 1) {
        const t = (Math.PI * 2 * i) / count;
        state.heartSparks.push({
          cx: centerX,
          cy: centerY,
          hx: 16 * Math.pow(Math.sin(t), 3),
          hy: 13 * Math.cos(t) - 5 * Math.cos(2 * t) - 2 * Math.cos(3 * t) - Math.cos(4 * t),
          x: centerX,
          y: centerY,
          age: -delay,
          startScale,
          targetScale,
          grow,
          fade,
          radius: base * (0.006 + Math.random() * 0.006),
          hue: 320 + Math.random() * 22,
          driftX: (Math.random() - 0.5) * base * 0.01,
          driftY: -base * (0.01 + Math.random() * 0.02),
        });
      }
    }
  }

  function updateHearts(dt) {
    for (let i = state.heartSparks.length - 1; i >= 0; i -= 1) {
      const spark = state.heartSparks[i];
      spark.age += dt;
      if (spark.age < 0) continue;

      const progress = Math.min(1, spark.age / spark.grow);
      const eased = 1 - Math.pow(1 - progress, 3);
      const scale = spark.startScale + (spark.targetScale - spark.startScale) * eased;
      const afterGrow = Math.max(0, spark.age - spark.grow);
      spark.x = spark.cx + spark.hx * scale + spark.driftX * afterGrow;
      spark.y = spark.cy - spark.hy * scale + spark.driftY * afterGrow;

      if (spark.age > spark.grow + spark.fade) {
        state.heartSparks.splice(i, 1);
      }
    }
  }

  function drawHearts() {
    if (!state.heartSparks.length) return;

    ctx.save();
    ctx.globalCompositeOperation = "lighter";
    for (const spark of state.heartSparks) {
      if (spark.age < 0) continue;
      const fadeIn = Math.min(1, spark.age / 0.12);
      const fadeOut = Math.min(1, Math.max(0, (spark.grow + spark.fade - spark.age) / spark.fade));
      const alpha = Math.min(fadeIn, fadeOut);
      if (alpha <= 0) continue;

      const glowRadius = spark.radius * 2.6;
      const gradient = ctx.createRadialGradient(spark.x, spark.y, 0, spark.x, spark.y, glowRadius);
      gradient.addColorStop(0, `hsla(${spark.hue}, 100%, 94%, ${alpha})`);
      gradient.addColorStop(0.35, `hsla(${spark.hue}, 100%, 70%, ${alpha * 0.75})`);
      gradient.addColorStop(1, `hsla(${spark.hue}, 100%, 60%, 0)`);
      ctx.beginPath();
      ctx.arc(spark.x, spark.y, glowRadius, 0, Math.PI * 2);
      ctx.fillStyle = gradient;
      ctx.fill();
    }
    ctx.restore();
  }

  function formatScore(score) {
    const clamped = Math.max(0, Math.min(1, score));
    return clamped.toFixed(2).replace(".", ",");
  }

  function spawnBurst(landmark) {
    const point = toCanvas(landmark);
    if (!point) return;

    const base = Math.min(canvas.width, canvas.height);
    const hue = Math.floor(Math.random() * 360);
    const particles = [];

    for (let i = 0; i < 46; i += 1) {
      const angle = (Math.PI * 2 * i) / 46 + (Math.random() - 0.5) * 0.2;
      const speed = base * (0.005 + Math.random() * 0.009);
      particles.push({
        x: point.x,
        y: point.y,
        vx: Math.cos(angle) * speed,
        vy: Math.sin(angle) * speed,
        life: 42 + Math.random() * 30,
        maxLife: 72,
        size: base * (0.0018 + Math.random() * 0.0022),
        hue: (hue + Math.random() * 45) % 360,
      });
    }

    state.bursts.push({ particles, ring: 0, x: point.x, y: point.y, hue });
    state.burstCount += 1;
    burstCountText.textContent = String(state.burstCount);
  }

  function spawnGoldenVolley(landmark) {
    const point = toCanvas(landmark);
    if (!point) return;

    const base = Math.min(canvas.width, canvas.height);
    const particles = [];
    const count = SETTINGS.volleySparkCount;
    const lifeRange = SETTINGS.volleyLifeMaxMs - SETTINGS.volleyLifeMinMs;

    for (let i = 0; i < count; i += 1) {
      const angle = (Math.PI * 2 * i) / count + (Math.random() - 0.5) * 0.28;
      const speed = base * (0.75 + Math.random() * 0.95);
      const maxLife = (SETTINGS.volleyLifeMinMs + Math.random() * lifeRange) / 1000;
      particles.push({
        x: point.x,
        y: point.y,
        prevX: point.x,
        prevY: point.y,
        vx: Math.cos(angle) * speed,
        vy: Math.sin(angle) * speed,
        life: maxLife,
        maxLife,
        size: Math.max(1.5, base * (0.003 + Math.random() * 0.0035)),
        brightness: 58 + Math.random() * 20,
        trail: base * (0.01 + Math.random() * 0.025),
      });
    }

    state.volleys.push({ particles, x: point.x, y: point.y, flash: 0.28 });
    state.volleyCount += 1;
    volleyCountText.textContent = String(state.volleyCount);
  }

  function handleResult(result, now) {
    const landmarks = result && Array.isArray(result.landmarks) ? result.landmarks[0] : null;
    const categories = result && Array.isArray(result.gestures) ? result.gestures[0] : null;
    const best = Array.isArray(categories) && categories.length ? categories[0] : null;
    const nameCandidate = best && (
      typeof best.categoryName === "string" ? best.categoryName :
      typeof best.displayName === "string" ? best.displayName : null
    );
    const rawName = typeof nameCandidate === "string" && nameCandidate.trim() ? nameCandidate.trim() : null;
    const score = best && Number.isFinite(best.score) ? best.score : null;

    if (!Array.isArray(landmarks) || landmarks.length === 0) {
      state.landmarks = null;
      noteHandAbsence(now);
      noteHandAbsenceOneShot(now);
      resetPalm();
      clearWaveHistory();
      finishGoldStroke();
      gestureName.textContent = "Руки не видно";
      gestureName.title = "";
      gestureScore.textContent = "—";
      setStatus("Руки не видно");
      return;
    }

    state.landmarks = landmarks;
    state.victory.lastHandAt = now;
    state.oneShot.lastHandAt = now;

    const isNone = !rawName || rawName.toLowerCase() === "none";
    if (isNone || score === null) {
      resetPalm();
      clearWaveHistory();
      finishGoldStroke();
      gestureName.textContent = "Жест не определён";
      gestureName.title = rawName || "";
      gestureScore.textContent = "—";
      setStatus("Жест не определён");
      return;
    }

    const label = GESTURE_NAMES[rawName] || rawName;
    gestureName.textContent = label;
    gestureName.title = rawName;
    gestureScore.textContent = formatScore(score);
    setStatus(`Жест: ${label}`);

    if (rawName !== "Open_Palm") {
      resetPalm();
      clearWaveHistory();
    }
    if (rawName !== "Pointing_Up") {
      finishGoldStroke();
    }

    syncOneShot(rawName);
    updateVictoryLatch(rawName, landmarks);

    if (rawName === "Victory") {
      // Конфетти уже запущено updateVictoryLatch — общий салют здесь не нужен.
      return;
    }

    if (rawName === "Closed_Fist") {
      clearEffects();
      state.lastTrigger = 0;
      return;
    }

    if (rawName === "Thumb_Up") {
      fireOnceForGesture("Thumb_Up", rawName, spawnTorch, landmarks);
      return;
    }

    if (rawName === "Thumb_Down") {
      fireOnceForGesture("Thumb_Down", rawName, spawnRain, landmarks);
      return;
    }

    if (rawName === "ILoveYou") {
      fireOnceForGesture("ILoveYou", rawName, spawnHearts, landmarks);
      return;
    }

    if (rawName === "Pointing_Up") {
      // Кончик указательного пальца; координаты берём той же функцией, что и для салюта.
      const point = landmarks[8];
      if (!isFinitePoint(point)) {
        finishGoldStroke();
        return;
      }
      addGoldPoint(point, now);
      return;
    }

    if (rawName === "Open_Palm") {
      finishGoldStroke();
      // Точка 9 — основание среднего пальца; читаем её из каждого нового результата.
      const point = landmarks[9];
      if (!isFinitePoint(point)) {
        resetPalm();
        clearWaveHistory();
        return;
      }

      if (now < state.wavePauseUntil) {
        // Во время паузы не собираем ни историю взмаха, ни покой для снега.
        resetPalm();
        clearWaveHistory();
        return;
      }

      const lastSample = state.waveHistory[state.waveHistory.length - 1];
      if (lastSample && now - lastSample.t > SETTINGS.waveGapMs) {
        clearWaveHistory();
      }

      state.waveHistory.push({ x: point.x, y: point.y, t: now });
      const cutoff = now - SETTINGS.waveWindowMs;
      while (state.waveHistory.length && state.waveHistory[0].t < cutoff) {
        state.waveHistory.shift();
      }

      if (isFastHorizontalWave(state.waveHistory)) {
        state.wavePauseUntil = now + SETTINGS.waveCooldownMs;
        spawnGoldenVolley(point);
        clearWaveHistory();
        resetPalm();
        return;
      }

      if (!state.palm.tracking) {
        state.palm.tracking = true;
        state.palm.snowing = false;
        state.palm.startedAt = now;
        state.palm.originX = point.x;
        state.palm.originY = point.y;
        return;
      }

      const distance = Math.hypot(point.x - state.palm.originX, point.y - state.palm.originY);
      if (distance > SETTINGS.palmStillDistance) {
        state.palm.startedAt = now;
        state.palm.originX = point.x;
        state.palm.originY = point.y;
        state.palm.snowing = false;
        state.snowSpawnBudget = 0;
      } else if (now - state.palm.startedAt >= SETTINGS.palmStillDelayMs) {
        state.palm.snowing = true;
      }
      return;
    }

    resetPalm();
    clearWaveHistory();
    finishGoldStroke();
    if (score >= SETTINGS.burstScore && now - state.lastTrigger > SETTINGS.burstCooldownMs) {
      state.lastTrigger = now;
      spawnBurst(landmarks[9] || landmarks[0]);
    }
  }

  function drawEffects(delta) {
    if (!state.bursts.length) return;

    ctx.save();
    ctx.globalCompositeOperation = "lighter";

    for (let b = state.bursts.length - 1; b >= 0; b -= 1) {
      const burst = state.bursts[b];
      burst.ring += delta;

      if (burst.ring < 26) {
        const progress = burst.ring / 26;
        ctx.beginPath();
        ctx.arc(burst.x, burst.y, Math.min(canvas.width, canvas.height) * 0.01 + progress * 55, 0, Math.PI * 2);
        ctx.strokeStyle = `hsla(${burst.hue}, 100%, 72%, ${(1 - progress) * 0.45})`;
        ctx.lineWidth = 2;
        ctx.stroke();
      }

      for (let i = burst.particles.length - 1; i >= 0; i -= 1) {
        const p = burst.particles[i];
        const previousX = p.x;
        const previousY = p.y;
        p.x += p.vx * delta;
        p.y += p.vy * delta;
        p.vy += Math.min(canvas.width, canvas.height) * 0.00016 * delta;
        p.life -= delta;

        if (p.life <= 0) {
          burst.particles.splice(i, 1);
          continue;
        }

        const alpha = Math.min(1, p.life / (p.maxLife * 0.55));
        ctx.beginPath();
        ctx.moveTo(previousX, previousY);
        ctx.lineTo(p.x, p.y);
        ctx.strokeStyle = `hsla(${p.hue}, 100%, 68%, ${alpha * 0.9})`;
        ctx.lineWidth = Math.max(1, p.size);
        ctx.lineCap = "round";
        ctx.stroke();
      }

      if (!burst.particles.length && burst.ring >= 26) {
        state.bursts.splice(b, 1);
      }
    }

    ctx.restore();
  }

  function updateSnow(dt) {
    if (state.palm.snowing) {
      state.snowSpawnBudget = Math.min(
        state.snowSpawnBudget + dt * SETTINGS.snowflakesPerSecond,
        SETTINGS.maxSnowflakes
      );
      while (state.snowSpawnBudget >= 1 && state.snowflakes.length < SETTINGS.maxSnowflakes) {
        state.snowSpawnBudget -= 1;
        const base = Math.min(canvas.width, canvas.height);
        const radius = base * (0.0016 + Math.random() * 0.0034);
        state.snowflakes.push({
          x: Math.random() * canvas.width,
          y: -radius * 2,
          radius,
          speed: base * (0.07 + Math.random() * 0.14),
          sway: base * (0.004 + Math.random() * 0.012),
          frequency: 0.7 + Math.random() * 1.6,
          phase: Math.random() * Math.PI * 2,
          alpha: 0.45 + Math.random() * 0.5,
        });
      }
    } else {
      state.snowSpawnBudget = 0;
    }

    for (let i = state.snowflakes.length - 1; i >= 0; i -= 1) {
      const flake = state.snowflakes[i];
      flake.y += flake.speed * dt;
      flake.phase += flake.frequency * dt;
      if (flake.y - flake.radius > canvas.height) {
        state.snowflakes.splice(i, 1);
      }
    }

    setSnowStatus(state.palm.snowing ? "Идёт" : state.snowflakes.length ? "Долетают" : "Нет");
  }

  function drawSnow() {
    if (!state.snowflakes.length) return;

    ctx.save();
    ctx.fillStyle = "#f6fbff";
    for (const flake of state.snowflakes) {
      const x = flake.x + Math.sin(flake.phase) * flake.sway;
      if (x < -flake.radius || x > canvas.width + flake.radius) continue;
      ctx.globalAlpha = flake.alpha;
      ctx.beginPath();
      ctx.arc(x, flake.y, flake.radius, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.restore();
  }

  function updateVolleys(dt) {
    const base = Math.min(canvas.width, canvas.height);
    const damping = Math.pow(0.985, dt * 60);

    for (let i = state.volleys.length - 1; i >= 0; i -= 1) {
      const volley = state.volleys[i];
      volley.flash = Math.max(0, volley.flash - dt);

      for (let j = volley.particles.length - 1; j >= 0; j -= 1) {
        const spark = volley.particles[j];
        spark.prevX = spark.x;
        spark.prevY = spark.y;
        spark.vx *= damping;
        spark.vy *= damping;
        spark.vy += base * 0.18 * dt;
        spark.x += spark.vx * dt;
        spark.y += spark.vy * dt;
        spark.life -= dt;
        if (spark.life <= 0) volley.particles.splice(j, 1);
      }

      if (!volley.particles.length && volley.flash <= 0) {
        state.volleys.splice(i, 1);
      }
    }
  }

  function drawVolleys() {
    if (!state.volleys.length) return;

    const base = Math.min(canvas.width, canvas.height);
    ctx.save();
    ctx.globalCompositeOperation = "lighter";
    ctx.lineCap = "round";

    for (const volley of state.volleys) {
      if (volley.flash > 0) {
        const alpha = volley.flash / 0.28;
        ctx.beginPath();
        ctx.arc(volley.x, volley.y, base * 0.06 * (1.4 - alpha), 0, Math.PI * 2);
        ctx.fillStyle = `rgba(255, 210, 105, ${alpha * 0.32})`;
        ctx.fill();
        ctx.beginPath();
        ctx.arc(volley.x, volley.y, base * 0.05 * (1.4 - alpha), 0, Math.PI * 2);
        ctx.strokeStyle = `rgba(255, 245, 190, ${alpha * 0.55})`;
        ctx.lineWidth = Math.max(1, base * 0.003);
        ctx.stroke();
      }

      for (const spark of volley.particles) {
        const alpha = Math.max(0, spark.life / spark.maxLife);
        if (alpha <= 0) continue;

        const speed = Math.hypot(spark.vx, spark.vy) || 1;
        const tailX = spark.x - (spark.vx / speed) * spark.trail;
        const tailY = spark.y - (spark.vy / speed) * spark.trail;

        ctx.beginPath();
        ctx.moveTo(tailX, tailY);
        ctx.lineTo(spark.x, spark.y);
        ctx.strokeStyle = `rgba(255, 160, 45, ${alpha * 0.28})`;
        ctx.lineWidth = spark.size * 3.2;
        ctx.stroke();

        ctx.beginPath();
        ctx.moveTo(tailX, tailY);
        ctx.lineTo(spark.x, spark.y);
        ctx.strokeStyle = `rgba(255, ${Math.round(160 + spark.brightness * 0.5)}, 120, ${alpha * 0.95})`;
        ctx.lineWidth = Math.max(1, spark.size * (0.4 + alpha * 0.7));
        ctx.stroke();
      }
    }

    ctx.restore();
  }

  function drawLandmarks() {
    const landmarks = state.landmarks;
    if (!showLandmarks.checked || !Array.isArray(landmarks) || landmarks.length === 0) return;

    const radius = Math.max(2, Math.min(canvas.width, canvas.height) * 0.006);
    ctx.save();

    ctx.strokeStyle = "rgba(255, 182, 72, 0.8)";
    ctx.lineWidth = Math.max(1, radius * 0.55);
    ctx.lineCap = "round";
    for (const [from, to] of HAND_CONNECTIONS) {
      const a = toCanvas(landmarks[from]);
      const b = toCanvas(landmarks[to]);
      if (!a || !b) continue;
      ctx.beginPath();
      ctx.moveTo(a.x, a.y);
      ctx.lineTo(b.x, b.y);
      ctx.stroke();
    }

    ctx.fillStyle = "#7df9ff";
    ctx.strokeStyle = "rgba(5, 7, 12, 0.85)";
    ctx.lineWidth = Math.max(1, radius * 0.3);
    for (const landmark of landmarks) {
      const point = toCanvas(landmark);
      if (!point) continue;
      ctx.beginPath();
      ctx.arc(point.x, point.y, radius, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
    }

    ctx.restore();
  }

  // Единственный цикл requestAnimationFrame.
  function tick(now) {
    if (!state.running || !state.recognizer) return;

    const elapsedMs = now - state.lastTime;
    const delta = Math.min(2.5, Math.max(0.2, elapsedMs / 16.67));
    const dt = Math.min(0.1, Math.max(0, elapsedMs / 1000));
    state.lastTime = now;

    if (video.readyState >= 2 && video.currentTime !== state.lastVideoTime && now - state.lastRecognizeTime >= SETTINGS.recognitionIntervalMs) {
      state.lastRecognizeTime = now;
      state.lastVideoTime = video.currentTime;

      let result;
      try {
        result = state.recognizer.recognizeForVideo(video, now);
      } catch (error) {
        stopCamera("Камера выключена");
        showError(`Ошибка распознавания жеста: ${describeError(error)}.`);
        return;
      }
      handleResult(result, now);
    }

    updateSnow(dt);
    updateVolleys(dt);
    updateGold(now);
    updateConfetti(dt);
    updateTorch(dt);
    updateRain(dt);
    updateHearts(dt);
    clearCanvas();
    drawEffects(delta);
    drawSnow();
    drawVolleys();
    drawGold(now);
    drawConfetti();
    drawTorch();
    drawRain();
    drawHearts();
    drawLandmarks();
    state.rafId = requestAnimationFrame(tick);
  }

  function cameraErrorText(error) {
    switch (error && error.name) {
      case "NotAllowedError":
      case "PermissionDeniedError":
        return "Доступ к камере запрещён. Разрешите доступ в адресной строке браузера и нажмите «Включить камеру» снова.";
      case "NotFoundError":
      case "DevicesNotFoundError":
      case "OverconstrainedError":
        return "Камера не найдена или не поддерживает запрошенный формат. Подключите камеру и попробуйте снова.";
      case "NotReadableError":
      case "TrackStartError":
        return "Не удалось прочитать кадры с камеры. Возможно, её использует другая программа. Закройте её и попробуйте снова.";
      case "SecurityError":
        return "Браузер заблокировал доступ к камере. Откройте страницу по адресу 127.0.0.1 или localhost и проверьте настройки безопасности.";
      case "AbortError":
        return "Запрос к камере был прерван. Попробуйте снова.";
      default:
        return `Не удалось включить камеру: ${describeError(error)}.`;
    }
  }

  function stopCamera(message) {
    state.running = false;
    if (state.rafId) cancelAnimationFrame(state.rafId);
    state.rafId = 0;

    if (state.stream) {
      state.stream.getTracks().forEach((track) => track.stop());
      state.stream = null;
    }

    releaseModel();
    video.pause();
    video.srcObject = null;
    clearCanvas();
    resetState();
    resetGestureLabels();

    placeholder.hidden = false;
    startButton.disabled = false;
    stopButton.disabled = true;
    setLoading("Не загружена");
    setStatus(message || "Камера выключена");
    if (!message) hideError();
  }

  async function startCamera() {
    // На случай любого повторного входа гарантированно нет второго цикла.
    if (state.rafId) cancelAnimationFrame(state.rafId);
    state.rafId = 0;

    hideError();
    resetGestureLabels();

    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      setLoading("Недоступно");
      showError("Этот браузер не поддерживает доступ к камере. Откройте страницу по адресу 127.0.0.1 или localhost в актуальном браузере.");
      setStatus("Камера выключена");
      return;
    }

    startButton.disabled = true;
    stopButton.disabled = true;

    try {
      await loadRecognizer();

      setStatus("Запрашиваем доступ к камере…");
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: "user" },
        audio: false,
      });
      state.stream = stream;

      const metadataPromise = new Promise((resolve, reject) => {
        const cleanup = () => {
          video.removeEventListener("loadedmetadata", onLoaded);
          video.removeEventListener("error", onError);
        };
        const onLoaded = () => {
          cleanup();
          resolve();
        };
        const onError = () => {
          cleanup();
          reject(new Error("Не удалось прочитать видеопоток."));
        };
        video.addEventListener("loadedmetadata", onLoaded);
        video.addEventListener("error", onError);
      });

      video.srcObject = stream;
      await metadataPromise;

      if (!video.videoWidth || !video.videoHeight) {
        throw new Error("Камера не передала размер кадра.");
      }

      canvas.width = video.videoWidth;
      canvas.height = video.videoHeight;
      clearCanvas();
      state.ratio = video.videoWidth / video.videoHeight;
      stage.style.aspectRatio = `${video.videoWidth} / ${video.videoHeight}`;
      sizeStage();

      await video.play();

      stream.getVideoTracks().forEach((track) => {
        track.addEventListener("ended", () => {
          if (!state.running) return;
          stopCamera("Камера выключена");
          showError("Камера отключилась или потеряла соединение. Подключите её и нажмите «Включить камеру».");
        });
      });

      resetState();
      state.lastTime = performance.now();
      state.running = true;
      placeholder.hidden = true;
      stopButton.disabled = false;
      setStatus("Камера включена — покажите жест");
      state.rafId = requestAnimationFrame(tick);
    } catch (error) {
      if (error instanceof LoadError) {
        stopCamera("Камера выключена");
        setLoading("Ошибка");
        showError(`${error.message}: ${describeError(error.cause)}. Проверьте подключение к интернету и попробуйте снова.`);
      } else {
        stopCamera("Камера выключена");
        showError(cameraErrorText(error));
      }
    }
  }

  function closeHelp() {
    helpPanel.hidden = true;
    helpButton.setAttribute("aria-expanded", "false");
  }

  function toggleHelp() {
    const willOpen = helpPanel.hidden;
    helpPanel.hidden = !willOpen;
    helpButton.setAttribute("aria-expanded", String(willOpen));
  }

  function applyOverlayMode() {
    const cleanView = !showLandmarks.checked;
    document.body.classList.toggle("clean-view", cleanView);
    if (cleanView) closeHelp();
  }

  startButton.addEventListener("click", startCamera);
  stopButton.addEventListener("click", () => stopCamera("Камера остановлена"));
  showLandmarks.addEventListener("change", applyOverlayMode);
  helpButton.addEventListener("click", toggleHelp);
  helpClose.addEventListener("click", closeHelp);
  document.addEventListener("click", (event) => {
    if (helpPanel.hidden) return;
    if (helpPanel.contains(event.target) || helpButton.contains(event.target)) return;
    closeHelp();
  });
  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && !helpPanel.hidden) closeHelp();
  });
  applyOverlayMode();
  window.addEventListener("pagehide", () => stopCamera());
  window.addEventListener("resize", sizeStage);
  if (typeof ResizeObserver !== "undefined") {
    new ResizeObserver(sizeStage).observe(viewport);
  }

  sizeStage();
})();
