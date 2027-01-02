// Webcam body controls: ride Rimefall the way a snowboarder actually moves.
//
// Stand sideways to the camera in a snowboard stance, far enough back that
// your whole body is in frame. Pose tracking (MediaPipe Pose Landmarker,
// loaded from CDN on first use; video never leaves the machine) turns body
// motion into the same input sample keyboard/gamepad produce:
//
//   Carve      Shift your weight / incline toward the toe or heel side and
//              rotate your shoulders into the turn, like pressuring an edge.
//   Tuck       Fold forward over the nose (chest toward knees).
//   Brake      Sit back toward the tail, chest up, hips back.
//   Crouch/pop Bend your knees to load the board (charges the pop exactly
//              like holding Space); extend or hop to release it.
//   Spin       Twist your shoulders against your hips in the air.
//   Flip       Throw your chest forward (front flip) or arch back (backflip).
//   Grabs      Reach a hand down to the board: lead hand = Mute, trailing
//              hand = Indy, trailing hand behind you = Tail, both hands
//              down = Japan.
//   Pause/menu Both hands overhead: tap to confirm in menus, hold to pause.
//   Claps      Double clap retries the nearby feature (after a crash);
//              triple clap starts a free ride from the top.
//
// The mapper below is pure (landmarks in, input out) so it is unit-tested
// with synthetic poses in tests/body-controls.mjs. The browser shell around
// it handles the camera, the model, calibration and the preview panel.

const clamp = (n, lo = -1, hi = 1) => Math.max(lo, Math.min(hi, n));
const dead = (n, zone) => Math.abs(n) <= zone ? 0 : Math.sign(n) * (Math.abs(n) - zone) / (1 - zone);

// MediaPipe pose landmark indices.
const NOSE = 0, L_SHO = 11, R_SHO = 12, L_ELB = 13, R_ELB = 14, L_WRI = 15, R_WRI = 16,
  L_HIP = 23, R_HIP = 24, L_KNEE = 25, R_KNEE = 26, L_ANK = 27, R_ANK = 28;

const mid = (a, b) => ({ x: (a.x + b.x) / 2, y: (a.y + b.y) / 2, z: (a.z + b.z) / 2 });
const dist2d = (a, b) => Math.hypot(a.x - b.x, a.y - b.y);

function angleAt(a, joint, b) {
  const v1 = { x: a.x - joint.x, y: a.y - joint.y };
  const v2 = { x: b.x - joint.x, y: b.y - joint.y };
  const dot = (v1.x * v2.x + v1.y * v2.y) / (Math.hypot(v1.x, v1.y) * Math.hypot(v2.x, v2.y) || 1);
  return Math.acos(clamp(dot));
}

// Extract the body signals the mapper needs from one pose. Coordinates are
// mirrored (x flipped) so "lean to your left" reads as negative steer,
// matching the mirrored preview and the rider on screen.
export function poseSignals(lm) {
  if (!lm || lm.length < 33) return null;
  const p = i => ({ x: 1 - lm[i].x, y: lm[i].y, z: lm[i].z || 0, v: lm[i].visibility ?? 1 });
  const hip = mid(p(L_HIP), p(R_HIP)), sho = mid(p(L_SHO), p(R_SHO));
  const ank = mid(p(L_ANK), p(R_ANK));
  const torso = Math.max(.05, dist2d(hip, sho));
  const kneeBend = 1 - (angleAt(p(L_HIP), p(L_KNEE), p(L_ANK)) +
    angleAt(p(R_HIP), p(R_KNEE), p(R_ANK))) / 2 / Math.PI; // 0 straight, ~.5 deep crouch
  return {
    hip, sho, ank, torso,
    shoulderWidth: Math.max(.04, dist2d(p(L_SHO), p(R_SHO))),
    legDrop: ank.y - hip.y,                 // vertical hip height above feet
    torsoRise: hip.y - sho.y,               // vertical torso extent
    kneeBend,
    // Shoulder rotation: positive when the left shoulder is farther from
    // the camera than the right (shoulders wound toward a left turn).
    yaw: (p(L_SHO).z - p(R_SHO).z),
    // Chest toward camera relative to hips: positive when folding forward.
    foldZ: hip.z - sho.z,
    wrists: { left: p(L_WRI), right: p(R_WRI) },
    arms: {
      left: { sho: p(L_SHO), elb: p(L_ELB), wri: p(L_WRI) },
      right: { sho: p(R_SHO), elb: p(R_ELB), wri: p(R_WRI) },
    },
    ankles: { left: p(L_ANK), right: p(R_ANK) },
    knees: { left: p(L_KNEE), right: p(R_KNEE) },
    noseY: p(NOSE).y,
    visible: Math.min(p(L_HIP).v, p(R_HIP).v, p(L_SHO).v, p(R_SHO).v),
  };
}

const NEUTRAL = Object.freeze({ steer: 0, lean: 0, brake: 0, jump: false, spin: 0, flip: 0, grab: '' });

export function createBodyMapper(options = {}) {
  let stance = options.stance === 'goofy' ? 'goofy' : 'regular';
  let cal = null;              // calibration baseline (averaged signals)
  let smooth = null;           // EMA of the analog outputs
  let jumpHeld = false;
  let prevHipY = null, prevT = null;
  let handsUpSince = null, handsUpFired = false;
  let clapArmed = false, clapCount = 0, lastClapAt = -Infinity, clapCooldownUntil = 0;
  let crouchSince = null, jumpArmedAt = 0;
  let navArmed = true, navCooldownUntil = -Infinity, prevYaw = null, yawRateSmooth = 0;
  let airborneSince = null;
  let oneHand = null, crossedSince = null, crossedFired = false;

  function calibrate(samples) {
    const good = samples.filter(Boolean);
    if (!good.length) return false;
    const avg = key => good.reduce((sum, s) => sum + (typeof key === 'function' ? key(s) : s[key]), 0) / good.length;
    cal = {
      hipX: avg(s => s.hip.x), hipY: avg(s => s.hip.y), ankY: avg(s => s.ank.y),
      centerX: avg(s => (s.hip.x + s.sho.x) / 2),
      incline: avg(s => s.sho.x - s.hip.x),
      torso: avg('torso'), legDrop: avg('legDrop'), torsoRise: avg('torsoRise'),
      kneeBend: avg('kneeBend'), yaw: avg('yaw'), foldZ: avg('foldZ'),
      shoulderWidth: avg('shoulderWidth'),
    };
    smooth = null; jumpHeld = false; prevHipY = null;
    return true;
  }

  // landmarks: MediaPipe pose landmarks (33). t: milliseconds.
  // Returns the standard input sample plus {handsUp} edge events via onEvent.
  function update(lm, t = 0, onEvent, context = {}) {
    const s = poseSignals(lm);
    if (!s || s.visible < .35) return { ...NEUTRAL, tracking: false };
    if (!cal) calibrate([s]); // rough baseline until the user calibrates properly
    const dt = prevT == null ? 1 / 30 : clamp((t - prevT) / 1000, .001, .1);
    prevT = t;
    const hipVelY = prevHipY == null ? 0 : (s.hip.y - prevHipY) / dt; // + = sinking
    prevHipY = s.hip.y;

    // --- Carve: weight shift + shoulder rotation into the turn ----------
    // Every term is measured against the calibrated stance: standing
    // sideways, shoulders naturally sit offset from hips, and using the
    // raw offset would bias the carve toward one side at rest.
    const shift = ((s.hip.x + s.sho.x) / 2 - cal.centerX) / cal.torso;
    const incline = ((s.sho.x - s.hip.x) - cal.incline) / cal.torso;
    const yaw = (s.yaw - cal.yaw) / cal.shoulderWidth;       // + = wound left
    const steer = clamp(dead(shift * 1.85 + incline * .55, .14));

    // --- Crouch and pop --------------------------------------------------
    // Loading the board takes a deliberate crouch: hips drop AND knees
    // bend, sustained briefly. Either signal alone is pose noise (leaning,
    // shifting weight, tracking jitter) and must never charge a jump.
    const drop = clamp((cal.legDrop - s.legDrop) / (cal.legDrop * .55), 0, 1);
    const bend = clamp((s.kneeBend - cal.kneeBend) / .34, 0, 1);
    const crouch = clamp(Math.min(drop, bend) * 1.15, 0, 1);
    if (context.airborne) {
      // Already flying (ramp, cliff): body motion is for spin/flip/grabs,
      // never for charging another jump mid-air.
      jumpHeld = false; crouchSince = null;
    } else if (!jumpHeld) {
      if (crouch > .5) {
        crouchSince ??= t;
        if (t - crouchSince > 130) { jumpHeld = true; jumpArmedAt = t; }
      } else crouchSince = null;
    }
    // Release only on a real extension: hips driving up, feet leaving the
    // ground, or standing fully back up after holding the crouch.
    const hop = (cal.ankY - s.ank.y) > cal.torso * .35 && (cal.hipY - s.hip.y) > cal.torso * .2;
    if (jumpHeld && (hop || hipVelY < -cal.torso * 1.8 && crouch < .45 ||
      crouch < .14 && t - jumpArmedAt > 350)) {
      jumpHeld = false;
      onEvent?.('pop'); // crouch-and-extend: drop in at the gate
    }

    // --- Tuck / brake / flip: chest fold vs arch -------------------------
    const fold = clamp(((cal.torsoRise - s.torsoRise) / cal.torsoRise) * 1.7 +
      (s.foldZ - cal.foldZ) * 2.2 - crouch * .35);
    const lean = clamp(dead(fold, .1) * 1.25);
    const brake = clamp((-lean - .42) * 1.9, 0, 1);
    // Only a committed throw flips; an ordinary tuck must not.
    const flip = clamp(dead(-fold, .55) * 2.2);

    // --- Spin: shoulder twist *rate*, not twist position ----------------
    // A snowboard stance holds the shoulders rotated all the time, so a
    // held twist must not spin the rider the moment they leave the snow.
    // Only actively winding/unwinding the shoulders in the air spins.
    const yawRate = prevYaw == null ? 0 : (yaw - prevYaw) / dt;
    prevYaw = yaw;
    yawRateSmooth += (yawRate - yawRateSmooth) * (1 - Math.exp(-dt * 10));
    // Brief air off a bump is not a jump: the rider's body jolts, and that
    // jolt must not read as a spin command. Spin only counts in real air
    // (airborne a beat) with a committed, sustained twist.
    if (context.airborne) airborneSince ??= t; else airborneSince = null;
    const realAir = airborneSince != null && t - airborneSince > 300;
    const spin = realAir ? clamp(dead(-yawRateSmooth * .45, .35)) : 0;

    // --- Grabs: a hand reaching down to the board ------------------------
    const lead = stance === 'regular' ? 'left' : 'right';
    const trail = lead === 'left' ? 'right' : 'left';
    const reach = (wrist, target) => wrist.y > s.hip.y + cal.torso * .1 &&
      dist2d(wrist, target) < cal.torso * .95;
    let grab = '';
    const trailWrist = s.wrists[trail], leadWrist = s.wrists[lead];
    const behind = stance === 'regular'
      ? trailWrist.x > s.ankles[trail].x + cal.torso * .25
      : trailWrist.x < s.ankles[trail].x - cal.torso * .25;
    if (reach(trailWrist, s.ankles[trail]) && behind) grab = 'tail';
    else if (reach(leadWrist, s.knees[lead]) || reach(leadWrist, s.ankles[lead])) grab = 'mute';
    else if (reach(trailWrist, s.knees[trail]) || reach(trailWrist, s.ankles[trail])) grab = 'safety'; // Indy on a board
    else if (leadWrist.y > s.hip.y + cal.torso * .25 && trailWrist.y > s.hip.y + cal.torso * .25 &&
      Math.abs(leadWrist.x - trailWrist.x) > cal.torso * 1.5) grab = 'japan';

    // --- Both hands overhead: confirm (tap) / pause (hold) ---------------
    const handsUp = s.wrists.left.y < s.noseY && s.wrists.right.y < s.noseY;
    if (handsUp) {
      if (handsUpSince == null) { handsUpSince = t; handsUpFired = false; }
      else if (!handsUpFired && t - handsUpSince > 850) { handsUpFired = true; onEvent?.('handsUpHold'); }
    } else {
      if (handsUpSince != null && !handsUpFired && t - handsUpSince > 120) onEvent?.('handsUpTap');
      handsUpSince = null; handsUpFired = false;
    }

    // --- Menu navigation: hand pointing only (never body/lean/crouch) ---
    // Extend an arm sideways to point left/right, overhead to point up,
    // or down beside your body to point down. One step per point; return
    // hands to neutral to point again.
    if (context.menu && context.view !== 'gate') {
      const point = side => {
        const { sho, elb, wri } = s.arms[side];
        const straight = angleAt(sho, elb, wri) > 2.6; // elbow nearly locked
        if (!straight) return null;
        const dx = (wri.x - sho.x) / cal.torso, dy = (wri.y - sho.y) / cal.torso;
        if (Math.abs(dx) > 1.15 && Math.abs(dy) < .55) return dx < 0 ? 'navLeft' : 'navRight';
        if (dy < -1.25 && Math.abs(dx) < .6) return 'navUp';
        if (dy > 1.45 && Math.abs(dx) < .6) return 'navDown';
        return null;
      };
      const gesture = point('left') || point('right');
      if (!gesture) navArmed = true;
      else if (navArmed && t > navCooldownUntil) {
        navArmed = false; navCooldownUntil = t + 450;
        onEvent?.(gesture);
      }
    }

    // --- One hand up (tap): camera (right) / guide (left) ----------------
    const raised = side => s.wrists[side].y < s.noseY;
    const oneUp = raised('left') !== raised('right') ? (raised('left') ? 'left' : 'right') : null;
    if (oneUp && !oneHand) oneHand = { side: oneUp, since: t };
    else if (!oneUp && oneHand) {
      if (t - oneHand.since > 120 && t - oneHand.since < 900)
        onEvent?.(oneHand.side === 'right' ? 'rightHandUp' : 'leftHandUp');
      oneHand = null;
    }

    // --- Arms crossed over chest (hold): rewind --------------------------
    const crossed = s.wrists.left.x > s.wrists.right.x &&
      [s.wrists.left, s.wrists.right].every(w => w.y > s.sho.y && w.y < s.hip.y + cal.torso * .2) &&
      Math.abs(s.wrists.left.y - s.wrists.right.y) < cal.torso * .5;
    if (crossed) {
      crossedSince ??= t;
      if (!crossedFired && t - crossedSince > 700) { crossedFired = true; onEvent?.('armsCrossed'); }
    } else { crossedSince = null; crossedFired = false; }

    // --- Claps: hands come together at chest height, then apart ---------
    // Double clap = retry feature, triple clap = free ride from the top.
    // A double waits briefly so a third clap can still claim it.
    const wristGap = dist2d(s.wrists.left, s.wrists.right) / cal.torso;
    const chestHeight = [s.wrists.left, s.wrists.right]
      .every(w => w.y > s.sho.y - cal.torso * .3 && w.y < s.hip.y + cal.torso * .35);
    if (wristGap > .8) clapArmed = true;
    if (clapArmed && chestHeight && wristGap < .38 && t > clapCooldownUntil) {
      clapArmed = false;
      clapCount = t - lastClapAt < 900 ? clapCount + 1 : 1;
      lastClapAt = t;
      if (clapCount >= 3) {
        clapCount = 0;
        clapCooldownUntil = t + 1200;
        onEvent?.('tripleClap');
      }
    }
    if (clapCount === 2 && t - lastClapAt > 650) {
      clapCount = 0;
      clapCooldownUntil = t + 1200;
      onEvent?.('doubleClap');
    } else if (clapCount === 1 && t - lastClapAt > 900) clapCount = 0;

    // Smooth the analog axes; jump/grab stay crisp.
    const raw = { steer, lean, brake, spin, flip };
    if (!smooth) smooth = { ...raw };
    const a = 1 - Math.exp(-dt * 9);
    for (const key in raw) smooth[key] += (raw[key] - smooth[key]) * a;
    return {
      steer: clamp(smooth.steer), lean: clamp(smooth.lean),
      brake: clamp(smooth.brake, 0, 1), jump: jumpHeld,
      spin: clamp(smooth.spin), flip: clamp(smooth.flip), grab,
      crouch, tracking: true,
    };
  }

  return {
    calibrate, update,
    get calibrated() { return !!cal; },
    get stance() { return stance; },
    setStance(next) { stance = next === 'goofy' ? 'goofy' : 'regular'; },
    reset() { cal = null; smooth = null; jumpHeld = false; prevHipY = prevT = null; },
  };
}

// ---------------------------------------------------------------------------
// Browser shell: camera + MediaPipe + preview panel. Everything is created
// lazily on first enable so the game itself stays self-contained offline;
// only the pose model and its WASM runtime come from CDN, and the video
// stream is processed locally and never uploaded.
// ---------------------------------------------------------------------------
const VISION_CDN = 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14';
const MODEL_URL = 'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task';
const BONES = [[11, 12], [11, 13], [13, 15], [12, 14], [14, 16], [11, 23], [12, 24],
  [23, 24], [23, 25], [25, 27], [24, 26], [26, 28], [27, 31], [28, 32]];

export function createBodyControls(host = globalThis, api = {}) {
  const { document, navigator } = host;
  const mapper = createBodyMapper();
  let sample = { ...NEUTRAL };
  let state = 'off'; // off | loading | calibrating | on | error
  let stream = null, landmarker = null, raf = 0, lastVideoTime = -1;
  let ui = null, calibSamples = [], calibUntil = 0;

  function buildUi() {
    if (ui) return ui;
    const root = document.createElement('div');
    root.id = 'body-controls';
    root.innerHTML = `
      <style>
        #body-controls{position:fixed;left:14px;top:14px;z-index:200;font:600 13px/1.45 system-ui;color:#eef6ff}
        #body-controls button{background:#0b2748e6;color:#eef6ff;border:1px solid #7fb2e5aa;border-radius:8px;
          padding:8px 12px;font:700 13px system-ui;cursor:pointer}
        #body-controls button:hover{background:#123a66}
        #body-dot{display:inline-block;width:9px;height:9px;border-radius:50%;background:#e5484d;
          margin-right:7px;vertical-align:1px}
        #body-dot.on{background:#46a758;box-shadow:0 0 6px #46a758}
        #body-dot.busy{background:#f5b301;box-shadow:0 0 6px #f5b301}
        #body-panel{display:none;margin-top:8px;width:248px;background:#071731e8;border:1px solid #7fb2e555;
          border-radius:12px;padding:10px;backdrop-filter:blur(6px)}
        #body-panel.open{display:block}
        #body-stage{position:relative;width:228px;height:171px;border-radius:8px;overflow:hidden;background:#000}
        #body-stage video,#body-stage canvas{position:absolute;inset:0;width:100%;height:100%;object-fit:cover;transform:scaleX(-1)}
        #body-status{margin:8px 0 4px;min-height:2.6em}
        #body-meters div{display:flex;align-items:center;gap:6px;margin:3px 0}
        #body-meters span{width:52px;opacity:.8;font-weight:600}
        #body-meters .bar{flex:1;height:7px;background:#ffffff22;border-radius:4px;position:relative;overflow:hidden}
        #body-meters .fill{position:absolute;top:0;bottom:0;background:#d6fa45;border-radius:4px}
        #body-row{display:flex;gap:6px;margin-top:8px;flex-wrap:wrap}
        #body-row button{padding:6px 9px;font-size:12px}
        #body-help{opacity:.75;font-weight:500;margin-top:8px;font-size:12px}
      </style>
      <button id="body-toggle" type="button" title="Body controls"><span id="body-dot"></span>🎥 Body controls</button>
      <div id="body-panel">
        <div id="body-stage"><video playsinline muted></video><canvas width="228" height="171"></canvas></div>
        <div id="body-status">Stand sideways like you're on a board, whole body in frame.</div>
        <div id="body-meters">
          <div><span>Carve</span><div class="bar"><div class="fill" id="m-steer"></div></div></div>
          <div><span>Crouch</span><div class="bar"><div class="fill" id="m-crouch"></div></div></div>
          <div><span>Tuck</span><div class="bar"><div class="fill" id="m-lean"></div></div></div>
        </div>
        <div id="body-row">
          <button id="body-calibrate" type="button">Calibrate</button>
          <button id="body-stance" type="button">Stance: Regular</button>
          <button id="body-stop" type="button">Turn off</button>
        </div>
        <div id="body-help">Ride: lean to carve · fold to tuck · sit back to brake ·
          crouch then extend to pop (also drops in at the gate) · twist to spin ·
          throw chest to flip · reach down to grab.<br>
          Menus (hands only): point arm left/right/up/down to navigate ·
          both hands up tap = confirm, hold = pause/back ·
          right hand up = camera · left hand up = guide · arms crossed hold = rewind ·
          double clap = retry feature · triple clap = free ride from top.
          Video is processed on this device only.</div>
      </div>`;
    document.body.appendChild(root);
    ui = {
      root, panel: root.querySelector('#body-panel'),
      video: root.querySelector('video'), canvas: root.querySelector('canvas'),
      status: root.querySelector('#body-status'),
      toggle: root.querySelector('#body-toggle'),
      dot: root.querySelector('#body-dot'),
      stance: root.querySelector('#body-stance'),
      meters: {
        steer: root.querySelector('#m-steer'), crouch: root.querySelector('#m-crouch'),
        lean: root.querySelector('#m-lean'),
      },
    };
    // The toggle starts body controls when off, and minimizes/restores the
    // panel (without turning tracking off) when on. "Turn off" in the
    // panel is the explicit stop.
    ui.toggle.addEventListener('click', () => {
      if (state === 'off' || state === 'error') start();
      else ui.panel.classList.toggle('open');
    });
    root.querySelector('#body-stop').addEventListener('click', stop);
    root.querySelector('#body-calibrate').addEventListener('click', () => beginCalibration());
    ui.stance.addEventListener('click', () => {
      mapper.setStance(mapper.stance === 'regular' ? 'goofy' : 'regular');
      ui.stance.textContent = `Stance: ${mapper.stance === 'regular' ? 'Regular' : 'Goofy'}`;
    });
    return ui;
  }

  function setStatus(text) { if (ui) ui.status.textContent = text; }

  // Green = tracking, amber = starting/calibrating, red = off or error.
  function setDot() {
    if (!ui) return;
    ui.dot.className = state === 'on' ? 'on' : state === 'loading' || state === 'calibrating' ? 'busy' : '';
    ui.dot.id = 'body-dot';
  }

  function beginCalibration() {
    if (state !== 'on' && state !== 'calibrating') return;
    state = 'calibrating';
    setDot();
    calibSamples = [];
    calibUntil = performance.now() + 3000;
    setStatus('Calibrating… stand in your riding stance, knees soft, arms relaxed. Hold still.');
  }

  async function start() {
    buildUi();
    ui.panel.classList.add('open');
    if (!host.isSecureContext || !navigator.mediaDevices?.getUserMedia) {
      state = 'error';
    setDot();
      setStatus('Webcam needs a secure page: open the game via https or http://127.0.0.1 (npm run serve), not as a file.');
      return;
    }
    state = 'loading';
    setDot();
    setStatus('Starting camera and loading pose tracking…');
    try {
      stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: 'user' }, audio: false,
      });
      ui.video.srcObject = stream;
      await ui.video.play();
      if (!landmarker) {
        const vision = await import(/* @vite-ignore */ `${VISION_CDN}/vision_bundle.mjs`);
        const fileset = await vision.FilesetResolver.forVisionTasks(`${VISION_CDN}/wasm`);
        const make = delegate => vision.PoseLandmarker.createFromOptions(fileset, {
          baseOptions: { modelAssetPath: MODEL_URL, delegate },
          runningMode: 'VIDEO', numPoses: 1,
          minPoseDetectionConfidence: .5, minPosePresenceConfidence: .5, minTrackingConfidence: .5,
        });
        landmarker = await make('GPU').catch(() => make('CPU'));
      }
      state = 'on';
    setDot();
      beginCalibration();
      loop();
    } catch (error) {
      console.error(error);
      state = 'error';
    setDot();
      setStatus(error?.name === 'NotAllowedError'
        ? 'Camera permission was denied. Allow camera access for this page, then try again.'
        : `Could not start body controls (${error?.message || error}). Keyboard and gamepad still work.`);
      stopStream();
    }
  }

  function stopStream() {
    stream?.getTracks().forEach(track => track.stop());
    stream = null;
    if (ui) ui.video.srcObject = null;
  }

  function stop() {
    state = 'off';
    setDot();
    sample = { ...NEUTRAL };
    cancelAnimationFrame(raf);
    stopStream();
    if (ui) {
      ui.panel.classList.remove('open');
    }
  }

  function onGesture(kind) {
    if (kind === 'handsUpHold') api.command?.('Escape');       // pause / back
    else if (kind === 'handsUpTap' && !api.playing?.()) api.command?.('Enter');
    else if (kind === 'doubleClap') { setStatus('👏👏 Retry feature'); api.command?.('KeyR'); }
    else if (kind === 'tripleClap') { setStatus('👏👏👏 Free ride from the top'); api.command?.('BodyFreeRide'); }
    else if (kind === 'navLeft') api.command?.('ArrowLeft');
    else if (kind === 'navRight') api.command?.('ArrowRight');
    else if (kind === 'navDown') api.command?.('ArrowDown');
    else if (kind === 'navUp') api.command?.('ArrowUp');
    else if (kind === 'rightHandUp') { setStatus('✋ Camera'); api.command?.('KeyC'); }
    else if (kind === 'leftHandUp') { setStatus('🤚 Guide'); api.command?.('KeyG'); }
    else if (kind === 'armsCrossed') { setStatus('🙅 Rewind'); api.command?.('KeyY'); }
    else if (kind === 'pop' && api.view?.() === 'gate') { setStatus('🏂 Dropping in!'); api.command?.('KeyW'); }
  }

  function drawSkeleton(lm) {
    const ctx = ui.canvas.getContext('2d');
    const { width: w, height: h } = ui.canvas;
    ctx.clearRect(0, 0, w, h);
    if (!lm) return;
    ctx.strokeStyle = '#d6fa45'; ctx.fillStyle = '#fff'; ctx.lineWidth = 2;
    for (const [a, b] of BONES) {
      ctx.beginPath();
      ctx.moveTo(lm[a].x * w, lm[a].y * h);
      ctx.lineTo(lm[b].x * w, lm[b].y * h);
      ctx.stroke();
    }
    for (const i of [0, 11, 12, 15, 16, 23, 24, 25, 26, 27, 28]) {
      ctx.beginPath(); ctx.arc(lm[i].x * w, lm[i].y * h, 2.5, 0, 7); ctx.fill();
    }
  }

  function meter(el, value, bipolar) {
    if (!el) return;
    if (bipolar) {
      const half = Math.abs(value) * 50;
      el.style.left = value < 0 ? `${50 - half}%` : '50%';
      el.style.width = `${half}%`;
    } else {
      el.style.left = '0';
      el.style.width = `${clamp(value, 0, 1) * 100}%`;
    }
  }

  function loop() {
    if (state !== 'on' && state !== 'calibrating') return;
    raf = requestAnimationFrame(loop);
    const video = ui.video;
    if (video.readyState < 2 || video.currentTime === lastVideoTime) return;
    lastVideoTime = video.currentTime;
    const now = performance.now();
    let lm = null;
    try { lm = landmarker.detectForVideo(video, now).landmarks?.[0] || null; }
    catch (error) { console.error(error); }
    drawSkeleton(lm);
    if (state === 'calibrating') {
      const signals = poseSignals(lm);
      if (signals && signals.visible > .5) calibSamples.push(signals);
      const left = Math.ceil((calibUntil - now) / 1000);
      if (now < calibUntil) { setStatus(`Calibrating… hold your stance (${left})`); return; }
      if (mapper.calibrate(calibSamples)) {
        state = 'on';
    setDot();
        setStatus('Calibrated. Lean to carve — crouch and extend to pop. Drop in!');
      } else {
        calibUntil = now + 3000; calibSamples = [];
        setStatus('I could not see your whole body. Step back so head and feet are in frame…');
      }
      return;
    }
    sample = mapper.update(lm, now, onGesture, {
      airborne: !!api.airborne?.(),
      menu: !api.playing?.(),
      view: api.view?.(),
    });
    if (!sample.tracking) setStatus('Lost you — step back into frame, whole body visible.');
    else if (sample.grab) setStatus(`Grab: ${sample.grab === 'safety' ? 'Indy' : sample.grab}`);
    else if (sample.jump) setStatus('Loaded… extend to pop!');
    else setStatus('Riding. Lean to carve, crouch to load, twist in the air.');
    meter(ui.meters.steer, sample.steer, true);
    meter(ui.meters.crouch, sample.crouch || 0, false);
    meter(ui.meters.lean, sample.lean, true);
  }

  // The toggle button exists from page load; the camera/model load on demand.
  if (document?.body) buildUi();
  else document?.addEventListener?.('DOMContentLoaded', buildUi);

  return {
    read: () => (state === 'on' ? sample : NEUTRAL),
    active: () => state === 'on',
    start, stop,
  };
}
