// Body-control mapper checks with synthetic poses (no camera or model).
import assert from 'node:assert/strict';
import {createBodyMapper, poseSignals} from '../src/body-controls.js';

// A relaxed snowboard stance facing the camera, in MediaPipe landmark order.
// Raw image coordinates: the player's left side is at larger x.
function pose(overrides = {}) {
  const lm = Array.from({length: 33}, () => ({x: .5, y: .5, z: 0, visibility: 1}));
  const set = (i, x, y, z = 0) => { lm[i] = {x, y, z, visibility: 1}; };
  set(0, .50, .22);            // nose
  set(11, .56, .32); set(12, .44, .32);   // shoulders L/R
  set(13, .60, .44); set(14, .40, .44);   // elbows
  set(15, .62, .54); set(16, .38, .54);   // wrists
  set(23, .54, .55); set(24, .46, .55);   // hips
  set(25, .55, .74); set(26, .45, .74);   // knees
  set(27, .55, .92); set(28, .45, .92);   // ankles
  set(31, .57, .94); set(32, .43, .94);   // feet
  for (const [i, [x, y, z = 0]] of Object.entries(overrides)) set(+i, x, y, z);
  return lm;
}
const shiftX = (lm, dx) => lm.map(p => ({...p, x: p.x + dx}));

function calibrated() {
  const mapper = createBodyMapper();
  const samples = Array.from({length: 5}, () => poseSignals(pose()));
  assert.equal(mapper.calibrate(samples), true);
  return mapper;
}
const settle = (mapper, lm, t0 = 0) => {
  let out;
  for (let i = 0; i < 12; i++) out = mapper.update(lm, t0 + i * 50);
  return out;
};

// Neutral stance rides straight.
{
  const out = settle(calibrated(), pose());
  assert.ok(Math.abs(out.steer) < .05, `neutral steer ${out.steer}`);
  assert.equal(out.jump, false);
  assert.equal(out.grab, '');
}

// A sideways stance with shoulders offset from hips must still ride
// straight at rest (regression: raw incline biased the carve right).
{
  const sideways = pose({11: [.50, .32], 12: [.40, .32], 23: [.58, .55], 24: [.50, .55]});
  const mapper = createBodyMapper();
  mapper.calibrate(Array.from({length: 5}, () => poseSignals(sideways)));
  const out = settle(mapper, sideways);
  assert.ok(Math.abs(out.steer) < .05, `sideways neutral steer ${out.steer}`);
}

// Leaning to the player's left carves left; right carves right.
{
  const left = settle(calibrated(), shiftX(pose(), .07));
  assert.ok(left.steer < -.4, `lean left steer ${left.steer}`);
  const right = settle(calibrated(), shiftX(pose(), -.07));
  assert.ok(right.steer > .4, `lean right steer ${right.steer}`);
}

// Rotating the shoulders into a left turn also steers and spins left.
{
  // A held shoulder twist (normal snowboard stance) must not steer or spin;
  // only actively twisting while airborne spins.
  const wound = pose({11: [.56, .32, .09], 12: [.44, .32, -.09]});
  const mapper = calibrated();
  let out;
  for (let i = 0; i < 12; i++) out = mapper.update(wound, i * 50, null, {airborne: true});
  assert.ok(Math.abs(out.steer) < .05, `held twist steer ${out.steer}`);
  assert.ok(Math.abs(out.spin) < .05, `held twist spin ${out.spin}`);
  const twisting = calibrated();
  for (let i = 0; i <= 10; i++) {
    const z = i * .018;
    out = twisting.update(pose({11: [.56, .32, z], 12: [.44, .32, -z]}), i * 50, null, {airborne: true});
  }
  assert.ok(out.spin < -.2, `active twist spin ${out.spin}`);
  // A jolt in brief bump-air must not spin the rider.
  const bump = calibrated();
  for (let i = 0; i <= 4; i++) {
    const z = i * .03;
    out = bump.update(pose({11: [.56, .32, z], 12: [.44, .32, -z]}), i * 50, null, {airborne: true});
  }
  assert.equal(out.spin, 0, 'bump jolt does not spin');
}

// Crouching loads the pop (jump held); extending releases it.
{
  const mapper = calibrated();
  const crouch = pose({
    11: [.56, .46], 12: [.44, .46], 23: [.54, .68], 24: [.46, .68],
    25: [.62, .80], 26: [.38, .80], 15: [.64, .66], 16: [.36, .66],
  });
  let out = settle(mapper, crouch);
  assert.ok(out.crouch > .5, `crouch depth ${out.crouch}`);
  assert.equal(out.jump, true, 'crouch holds the pop charge');
  out = settle(mapper, pose(), 1000);
  assert.equal(out.jump, false, 'extending releases the pop');
}

// Shifting weight / a shallow dip must never charge a jump, and neither
// must crouching while already airborne off a ramp.
{
  const dip = pose({11: [.56, .37], 12: [.44, .37], 23: [.54, .60], 24: [.46, .60],
    25: [.58, .76], 26: [.42, .76]});
  assert.equal(settle(calibrated(), dip).jump, false, 'shallow dip does not jump');
  const deep = pose({11: [.56, .46], 12: [.44, .46], 23: [.54, .68], 24: [.46, .68],
    25: [.62, .80], 26: [.38, .80]});
  const mapper = calibrated();
  let out;
  for (let i = 0; i < 12; i++) out = mapper.update(deep, i * 50, null, {airborne: true});
  assert.equal(out.jump, false, 'no jump charge while airborne');
}

// Folding the chest forward tucks; sitting back brakes and throws a backflip.
{
  const tuck = settle(calibrated(), pose({11: [.56, .44, -.14], 12: [.44, .44, -.14]}));
  assert.ok(tuck.lean > .4, `tuck lean ${tuck.lean}`);
  const back = settle(calibrated(), pose({11: [.56, .27, .16], 12: [.44, .27, .16]}));
  assert.ok(back.lean < -.4, `sit-back lean ${back.lean}`);
  assert.ok(back.brake > .2, `sit-back brake ${back.brake}`);
  assert.ok(back.flip > .3, `arch backflip ${back.flip}`);
}

// Reaching the lead hand down to the lead knee is a Mute grab (regular).
{
  const out = settle(calibrated(), pose({15: [.56, .76]}));
  assert.equal(out.grab, 'mute');
}

// Both hands overhead: a tap confirms, a hold pauses.
{
  const mapper = calibrated();
  const events = [];
  const up = pose({15: [.60, .10], 16: [.40, .10]});
  mapper.update(up, 0, e => events.push(e));
  mapper.update(pose(), 300, e => events.push(e));
  assert.deepEqual(events, ['handsUpTap']);
  mapper.update(up, 1000, e => events.push(e));
  mapper.update(up, 2000, e => events.push(e));
  mapper.update(pose(), 2200, e => events.push(e));
  assert.deepEqual(events, ['handsUpTap', 'handsUpHold']);
}

// Claps: double retries, triple starts a free ride, single does nothing.
{
  const apart = pose();
  const together = pose({15: [.52, .45], 16: [.48, .45]});
  const run = claps => {
    const mapper = calibrated(), events = [];
    let t = 0;
    const feed = lm => mapper.update(lm, t += 120, e => events.push(e));
    feed(apart);
    for (let i = 0; i < claps; i++) { feed(together); feed(apart); }
    for (let i = 0; i < 10; i++) feed(apart); // let the decision window pass
    return events;
  };
  assert.deepEqual(run(1), []);
  assert.deepEqual(run(2), ['doubleClap']);
  assert.deepEqual(run(3), ['tripleClap']);
}

// Menu gestures: lean navigates, one hand up taps, crossed arms rewind,
// and the pop gesture fires on crouch-and-extend (drop in at the gate).
{
  const menu = {menu: true, view: 'title'};
  // Pointing with an extended arm navigates; leaning/crouching do not.
  const pointMapper = calibrated(), nav = [];
  const pointLeft = pose({13: [.72, .32], 15: [.88, .32]});   // left arm out to player's left
  const pointRight = pose({14: [.28, .32], 16: [.12, .32]});  // right arm out to player's right
  pointMapper.update(pointLeft, 0, e => nav.push(e), menu);
  pointMapper.update(pose(), 600, e => nav.push(e), menu);
  pointMapper.update(pointRight, 1200, e => nav.push(e), menu);
  pointMapper.update(shiftX(pose(), .12), 1800, e => nav.push(e), menu);
  assert.deepEqual(nav, ['navLeft', 'navRight']);

  const handMapper = calibrated(), hands = [];
  const rightUp = pose({16: [.38, .10]});
  handMapper.update(rightUp, 0, e => hands.push(e), menu);
  handMapper.update(pose(), 300, e => hands.push(e), menu);
  assert.deepEqual(hands, ['rightHandUp']);

  const crossMapper = calibrated(), crossed = [];
  const xPose = pose({15: [.40, .42], 16: [.60, .46]});
  crossMapper.update(xPose, 0, e => crossed.push(e), menu);
  crossMapper.update(xPose, 800, e => crossed.push(e), menu);
  assert.deepEqual(crossed, ['armsCrossed']);

  const popMapper = calibrated(), pops = [];
  const deep = pose({11: [.56, .46], 12: [.44, .46], 23: [.54, .68], 24: [.46, .68],
    25: [.62, .80], 26: [.38, .80]});
  for (let i = 0; i < 8; i++) popMapper.update(deep, i * 60, e => pops.push(e), {menu: true, view: 'gate'});
  for (let i = 0; i < 8; i++) popMapper.update(pose(), 600 + i * 60, e => pops.push(e), {menu: true, view: 'gate'});
  assert.deepEqual(pops, ['pop']);
}

// Losing the pose returns neutral input, never a stuck control.
{
  const out = calibrated().update(null, 0);
  assert.equal(out.tracking, false);
  assert.equal(out.steer, 0);
  assert.equal(out.jump, false);
}

console.log('body-controls: ok');
