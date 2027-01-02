import assert from 'node:assert/strict';
import {PerspectiveCamera} from 'three';
import {frameCamera,cameraTick} from '../src/cameras.js';
import {autopilot} from '../src/autopilot.js';
import {createState,step,STEP} from '../src/physics.js';
import {FINISH} from '../src/terrain.js';
import {lines} from '../src/course.js';
import {newProfile,saveProfile,loadProfile} from '../src/profile.js';

const p=newProfile();
assert.equal(p.settings.trickCam,'rotate','helmet view rotates with the head through tricks by default');
// A profile saved under an older default migrates to rotate once, then an
// explicit player choice sticks.
{
  const legacy=newProfile();
  legacy.settings.trickCam=true;delete legacy.settings.rotateTrickCam;
  const legacyStore={setItem(k,v){this[k]=v;},getItem(k){return this[k];}};
  saveProfile(legacy,legacyStore);
  assert.equal(loadProfile(legacyStore).settings.trickCam,'rotate');
}
const store={setItem(k,v){this[k]=v;},getItem(k){return this[k];}};
for(const mode of [false,'rotate',true]){
  p.settings.trickCam=mode;saveProfile(p,store);
  assert.equal(loadProfile(store).settings.trickCam,mode);
}
const opts={motion:1,distortion:.8,pitch:0,yaw:0,trickCam:'rotate'};
const steady={...opts,trickCam:false};
const lens=()=>new PerspectiveCamera(95,16/9,.1,35000);
const head=lens(),base=lens();
let peak=0,rotating=0;
for(const board of [false,true])for(const line of lines){
  const s=createState(0,0,0,0,board);
  let tick=0,prev;
  while(s.d<FINISH&&s.t<135&&!s.crashed){
    step(s,autopilot(s,line),STEP);
    cameraTick(s,STEP);
    if(++tick%2)continue;
    const {spin,flip}=s;
    assert.equal(frameCamera(head,s,'helmet',opts),'helmet');
    assert.equal(spin,s.spin);
    assert.equal(flip,s.flip);
    assert.ok(head.matrixWorld.elements.every(Number.isFinite));
    if(s.grounded){
      frameCamera(base,s,'helmet',steady);
      assert.ok(base.matrixWorld.equals(head.matrixWorld));
      assert.equal(head.userData.mount,null);
    }else if(head.userData.mount)rotating++;
    if(prev)peak=Math.max(peak,prev.angleTo(head.quaternion)*180/Math.PI);
    (prev??=head.quaternion.clone()).copy(head.quaternion);
  }
  assert.ok(s.d>=FINISH);
}
assert.ok(rotating>300);
assert.ok(peak<9,'Head turns too fast on landing');
console.log('Helmet rotation across six runs, peak at 60 Hz',peak.toFixed(2),'degrees');
