"""Build a local, offline inspection page using the locked images."""
import json
from shared_eval import OUT, LOCK, HERE, digest, verify, dump, TEST
from shared_score import sheet

def load(path):
    return json.loads((OUT/path).read_text(encoding='utf-8'))

def report():
    dirs,_=verify()
    score=load('score.json')
    ui=load('ui.json')
    sweep=load('sweep.json')
    assert score['frozen']==ui['frozen']==sweep['frozen']==digest(LOCK)
    assert ui['display']==sweep['display']==digest(HERE/'shared_display.py')
    assert len(score['rows'])==72 and len(sweep['rows'])==288
    demo=OUT/'display/318503-night-f18'
    sheet(OUT/'lamp.png',[
        (('01  /  Cutaway off     +37 deg',demo/'before37.png'),
         ('02  /  Cutaway on     +37 deg',demo/'after37.png')),
        (('03  /  Rotated     +24 deg',demo/'after24.png'),
         ('04  /  Reference     +37 deg   (daylight for visibility)',
          OUT/'evaluation/blind-318503-town/day/37/truth-with-ego-00018.png'))])
    results={}
    results['sweep']=dict(views=len(sweep['rows']),active=sum(bool(r['changed']) for r in sweep['rows']))
    rows=[r for r in load('cut-audit.json') if r['seed'] in TEST and r['before'].startswith('sweep/')]
    assert len(rows)==results['sweep']['active']
    results['sweep'].update(changed_users=sum(sum(r['overlap'].values()) for r in rows),
                            visible_users=sum(r['actor_pixels'] for r in rows))
    pages=['<!doctype html><meta charset="utf-8"><title>RV · 自车消隐复核</title>',
        '<style>body{background:#101922;color:#e5eff8;font:17px system-ui;margin:auto;max-width:1280px;padding:18px} a{color:#83ceff} img{width:100%;display:block}section{display:grid;grid-template-columns:1fr 1fr;margin:10px 0}h2{margin-top:40px}small{color:#9ab0c3}</style>',
        '<h1>自车遮挡消隐 · 640 × 360</h1><p>共用同一帧传感器输入。白车为固定显示模型。图像先补近地盲区，再比较消隐开关。</p>',
        '<p><a href="index.html">72 张原始输出与仿真真值</a>　<a href="#ped-check">行人回归</a>　<a href="#ped-extra">新增场景</a>　<a href="#sweep">环视复测</a></p>',
        '<img src="lamp.png">']
    def pair(title,a,b):
        pages.append(f'<h3>{title}</h3><section><a href="{a}"><img loading="lazy" src="{a}"></a><a href="{b}"><img loading="lazy" src="{b}"></a></section>')
    for name,title in [('ped-check','原场景行人回归'),('ped-extra','新场景行人复测')]:
        stats=load(name+'/audit.json')
        lock=load(name+'/lock.json')
        assert lock['display']==ui['display'] and lock['frozen']==ui['frozen']
        active=[r for r in stats if r['changed']]
        result=dict(views=len(stats),active=len(active),ped=sum(r['ped'] for r in stats),
                    active_ped=sum(r['ped'] for r in active),dynamic_overlap=sum(r['dyn_hit'] for r in stats),
                    changed_users=sum(r['traffic_changed'] for r in stats))
        assert result['views']==32 and result['active_ped']>0
        results[name]=result
        pages.append(f'<h2 id="{name}">{title}</h2><p>左侧关闭，右侧开启。受控场景放置 4 名行人。</p>')
        for r in stats:
            t,a=r['t'],r['yaw']
            pair(f'f{t}　{a:+}°　<small>可见行人 {r["ped"]} 像素　改动 {r["ped_changed"]} 像素　<a href="{name}/{a}/truth-with-ego-{t:05}.png">仿真真值</a></small>',
                 *[r['files'][k][0] for k in ('before','after')])
    pages.append('<h2 id="sweep">环视复测中触发消隐的画面</h2><p>左侧关闭，右侧开启。</p>')
    for r in rows:
        pair(f"{r['seed']}　f{r['t']}　{r['yaw']:+}°",r['before'],r['after'])
    if any(res['changed_users'] for res in results.values()): raise ValueError('Unresolved overlaps')
    dump(OUT/'display-summary.json',results)
    print(results)
    (OUT/'display.html').write_text('\n'.join(pages),encoding='utf-8')

if __name__=='__main__': report()
