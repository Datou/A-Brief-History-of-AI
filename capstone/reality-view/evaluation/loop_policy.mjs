import {createInterface} from 'node:readline';
import {BevBaselinePolicy} from '../../drive-harness/src/policy-bev-baseline.js';
import {validateAction} from '../../drive-harness/src/action.js';
import {TrajectoryController} from '../../drive-harness/src/controller.js';
import {BEV_N} from '../../drive-harness/src/frames.js';

// Remember a closer obstacle through up to two missing 5 Hz scans. Never
// delay entry. Propagate last range with measured ego travel during dropouts.
class Stable extends BevBaselinePolicy {
 firstOccupied(...args){
   const hit=super.firstOccupied(...args);
   this.observed=hit;
   const predicted=Math.max(0,(this.saved??0)-this.travel);
   if(hit!==null&&(this.saved==null||hit<=predicted+1.75||this.now-this.lastSeen>=.59)){
     this.saved=hit;this.lastSeen=this.now;
   } else if(this.saved!=null){
     if(this.now-this.lastSeen>=.59)this.saved=null;
     else this.saved=predicted;
   }
   return this.saved??null;
 }
}
let policy,ctrl,last;
for await(const line of createInterface({input:process.stdin})){
 const {grid,speed,time,classes,age}=JSON.parse(line);
 const bytes=Buffer.from(grid,'base64'), n=BEV_N**2;
 if(bytes.length!==2*n||![speed,time,age].every(Number.isFinite))throw Error('Invalid packet');
 const dt=last?time-last.time:.2;
 if(!last||dt<=0||dt>.31||age>.5){
   policy=new Stable({laneSmoothing:.25,accel:2,brake:3});
   ctrl=new TrajectoryController();last=null;
 }
 // Reset only the straight reference to the current body axis; no navigation.
 policy.commandPlan=null;policy.commandPrevious=null;
 policy.now=time;policy.travel=last?.speed!=null?(last.speed+speed)*.5*dt:0;
 policy.observed=null;
 const bev={semantic:bytes.subarray(0,n),occupancy:bytes.subarray(n),classes,age_s:age};
 const nav={command:'straight',next_control:null,distance_to_maneuver_m:100,remaining_m:100,speed_limit_mps:5};
 const obs={ego:{speed_mps:speed,footprint_m:[1.9,4.7]},nav,sensors:{lidar_bev:bev},sim_time_s:time};
 const raw=policy.act(obs);
 const {action,status}=validateAction(raw);
 if(status!=='accepted')throw Error(status);
 const pose={x:0,z:0,heading:0};
 ctrl.setTrajectory(action,pose,time);
 // A zero-order hold applies the command over the upcoming 200 ms interval.
 const controls=ctrl.update(pose,speed,time+.1,.2);
 if(age>.5)Object.assign(controls,{throttle:0,brake:1,steer:0});
 last={speed,time};
 console.log(JSON.stringify({time,action,debug:{...raw.debug,observed:policy.observed},controls}));
}
