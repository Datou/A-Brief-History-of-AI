"""Score finished images in an independent pass. Keep all rejected queries out."""
from collections import Counter
import json
import numpy as np
from PIL import Image
from geometry640_sensors import WORK, CASES, LOGS

VARIANTS = ('baseline', 'open', 'observed', 'reconstructed', 'without_depth_prior')


def read(path):
    image = np.array(Image.open(path).convert('RGB'))
    assert image.shape == (360, 640, 3), path
    return image


def counts(img, target, kind, depth, pred=None):
    diff = np.abs(img.astype(np.float32)-target)/255
    body = np.isin(kind, [2, 3])
    wall = kind == 7
    result = Counter(pixels=kind.size, l1=float(diff.mean(2).sum(dtype=float)))
    for label, mask in [('body', body), ('building', wall)]:
        result[label] = int(mask.sum())
        result[label+'_error'] = float(diff.mean(2)[mask].sum(dtype=float))
    if pred is not None:
        z, owner = pred['depth'], pred['owner']
        hit = abs(z-depth) <= (.10 + depth*.02)
        cover = np.isin(owner, [2, 3])
        finite = (depth > .25) & (depth < 100)
        result.update(tp=int((body & cover).sum()), predicted=int(cover.sum()),
                      valid=int(finite.sum()), correct=int((finite & hit).sum()),
                      body_correct=int((hit & body & cover).sum()),
                      building_correct=int((hit & wall).sum()),
                      inferred_building=int((owner == 8).sum()),
                      on_building=int(((owner == 8) & wall).sum()))
    return result


def scores(c):
    def ratio(a, b):
        return a/b if b else None
    row = dict(rgb=ratio(c['l1'], c['pixels']), body_rgb=ratio(c['body_error'], c['body']),
               building_rgb=ratio(c['building_error'], c['building']))
    if c['valid']:
        row.update(recall=ratio(c['tp'], c['body']), precision=ratio(c['tp'], c['predicted']),
                   iou=ratio(c['tp'], c['body']+c['predicted']-c['tp']),
                   depth=ratio(c['correct'], c['valid']),
                   body_depth=ratio(c['body_correct'], c['body']),
                   building_depth=ratio(c['building_correct'], c['building']),
                   building_precision=ratio(c['on_building'], c['inferred_building']))
    return row


def main(work=WORK):
    ref = work/'reference'
    checks = json.loads((ref/'visibility.json').read_text())
    expected = {(name, t, yaw) for name, frames in CASES.items() for t in frames
                for yaw in (0, -45, 120)}
    assert len(checks) == len(expected) and expected == {
        (r['clip'], int(r['frame']), r['yaw']) for r in checks}
    totals = {label: Counter() for label in VARIANTS}
    records, mismatch = [], []
    for r in checks:
        name, stem, yaw = r['clip'], r['frame'], r['yaw']
        d = ref/name/str(yaw)
        if yaw == 0:
            for cam in range(6):
                a = np.array(Image.open(d/f'source-{stem}-c{cam}.jpg'), float)
                b = np.array(Image.open(LOGS/name/'images'/f'{stem}_c{cam}.jpg'), float)
                mismatch.append(np.abs(a-b).mean()/255.)
        if not r['clear'] or not r['full'] or r['occluded'] > .01:
            continue
        folder = work/'results'/f'{name}-f{int(stem)}-yaw{yaw}'
        target = read(d/f'truth-{stem}.png')
        kind = read(d/f'visible-{stem}.png')[:, :, 0]
        packed = read(d/f'depth-{stem}.png')
        depth = packed[:, :, 0]*2.56+packed[:, :, 1]*.01
        metrics = {}
        for label in VARIANTS:
            img = read(folder/(label+'.png'))
            values = None
            if label != 'baseline':
                with np.load(folder/(label+'.npz')) as data:
                    values = dict(data)
            cnt = counts(img, target, kind, depth, values)
            metrics[label] = scores(cnt)
            totals[label].update(cnt)
        records.append(dict(**r, path=folder.name, metrics=metrics))
    summary = {label: scores(c) for label, c in totals.items()}
    wins = {label: sum(r['metrics']['reconstructed']['rgb'] < r['metrics'][label]['rgb']
                       for r in records) for label in VARIANTS if label != 'reconstructed'}
    out = dict(n=len(records), rejected=len(checks)-len(records), source_rgb=float(np.mean(mismatch)),
               worst_source_rgb=float(max(mismatch)), summary=summary, wins=wins,
               body_pixels=totals['reconstructed']['body'])
    print(json.dumps(out, indent=2))
    (work/'metrics.json').write_text(json.dumps(dict(**out, records=records), indent=2))


if __name__ == '__main__':
    main()
