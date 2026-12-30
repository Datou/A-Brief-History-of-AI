// Stateless replay of the harness's local policy. No route, simulated state or future CAN.
import {createInterface} from 'node:readline';
import {BevBaselinePolicy} from '../../drive-harness/src/policy-bev-baseline.js';
import {validateAction} from '../../drive-harness/src/action.js';
import {TrajectoryController} from '../../drive-harness/src/controller.js';
import {BEV_N} from '../../drive-harness/src/frames.js';
for await(const line of createInterface({input:process.stdin})){
 const {grid,speed,time,classes,age}=JSON.parse(line);
 const bytes=Buffer.from(grid,'base64'), n=BEV_N**2;
 if(bytes.length!==2*n||!Number.isFinite(speed)) throw Error('Invalid drive packet');
 const bev={semantic:bytes.subarray(0,n),occupancy:bytes.subarray(n),classes,age_s:age};
 // Local lane-following preset, not navigation instructions from the recording.
 const nav={command:'straight',next_control:null,distance_to_maneuver_m:100,remaining_m:100,speed_limit_mps:10};
 const obs={ego:{speed_mps:speed,footprint_m:[1.9,4.7]},nav,sensors:{lidar_bev:bev},sim_time_s:time};
 const raw=new BevBaselinePolicy({laneSmoothing:1}).act(obs);
 const {action,status}=validateAction(raw);
 if(status!=='accepted')throw Error(status);
 const ctrl=new TrajectoryController(), origin={x:0,z:0,heading:0};
 ctrl.setTrajectory(action,origin,time);
 const controls=ctrl.update(origin,speed,time,.2);
 console.log(JSON.stringify({time,action,debug:raw.debug,controls}));
}
