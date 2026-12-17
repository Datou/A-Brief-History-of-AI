"""Point count, footprint and opacity controls, with frozen color samples."""
import torch
from check_static import DEST, CLIPS, load_frozen, device, prepare, replace_context, static_surfels, report, chase


def build(model,stream,f,k):
    data=device(prepare(stream,f,k)[0])
    original,_=model(data)
    dense,_=static_surfels(stream,data,f)
    # Same retained rays and colors at every density-matched comparison.
    sparse={key:value[::4] for key,value in dense.items()}
    scenes=dict(original=original)
    for tag,layer in [('quarter',sparse),('full',dense)]:
        fixed=torch.full_like(layer['scales'],.08)
        old_alpha=torch.full_like(layer['opacities'],.8)
        iso=layer['scales'][:,:2].prod(1,keepdim=True).sqrt().expand_as(fixed)
        for mode,change in [
            ('fixed_old_alpha',dict(scales=fixed,opacities=old_alpha)),
            ('fixed',dict(scales=fixed)),
            ('isotropic',dict(scales=iso)),
            ('tangent',{})]:
            scenes[tag+'_'+mode]=replace_context(original,data,dict(layer,**change))
    return data,scenes


if __name__=='__main__':
    model=load_frozen()
    d=DEST/'controls'
    for clip in CLIPS:
        report(chase(model,clip,build,d),clip,d)
