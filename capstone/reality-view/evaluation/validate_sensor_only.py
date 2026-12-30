"""Sensor-only held-out checks without simulator truth images."""
import json
from pathlib import Path
from collections import Counter
import numpy as np

ROOT=Path('D:/brilliant/out/check/sensor-v3')


def main():
    rows=json.loads((ROOT/'blind/summary.json').read_text())['rows']
    out=[]
    for r in rows:
        name=f"{r['clip']}-f{r['frame']}"
        d=json.loads((ROOT/'cache'/r['clip']/f"det-{r['frame']}.json").read_text())
        det=Counter(x['cls'] for x in d)
        bike_pix=[]; person_pix=[]; measured=[]; inferred=[]
        for yaw in (-32,12,37):
            z=np.load(ROOT/'blind'/name/f'yaw{yaw}.npz'); owner=z['owner']
            bike_pix.append(int((owner==3).sum())); person_pix.append(int((owner==4).sum()))
            measured.append(int((owner==7).sum())); inferred.append(int((owner==8).sum()))
        out.append(dict(clip=r['clip'],frame=r['frame'],det_vehicle=det['vehicle'],
                        det_motorcycle=det['motorcycle'],det_pedestrian=det['pedestrian'],
                        rendered_bike_pixels=max(bike_pix),rendered_person_pixels=max(person_pix),
                        measured_surface_pixels=max(measured),inferred_building_pixels=max(inferred),
                        bodies=r['bodies'],people=r['people'],bikes=r['bikes'],roofs=r['roofs'],
                        build_ms=r['build_ms']))
    stats=dict(frames=len(out),clips=sorted({x['clip'] for x in out}),
               frames_with_motorcycles=sum(x['det_motorcycle']>0 for x in out),
               frames_with_pedestrians=sum(x['det_pedestrian']>0 for x in out),
               frames_with_rendered_bikes=sum(x['rendered_bike_pixels']>0 for x in out),
               frames_with_rendered_people=sum(x['rendered_person_pixels']>0 for x in out),
               frames_with_buildings=sum(x['measured_surface_pixels']+x['inferred_building_pixels']>0 for x in out),
               median_build_ms=float(np.median([x['build_ms'] for x in out])))
    (ROOT/'sensor_only_validation.json').write_text(json.dumps(dict(sensor_only=True,stats=stats,rows=out),indent=2))
    print(json.dumps(dict(stats=stats,rows=out),indent=2))


if __name__=='__main__':main()
