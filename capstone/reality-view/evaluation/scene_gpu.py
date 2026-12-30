"""Upload an ego-centric scene once. Subsequent queries change only camera uniforms."""
import sys
import cv2
import numpy as np
from scene_packet import OUT, W, H, STEP, Z, Sections, draw_poles
from geometry640_scene import transform, local
from geometry640_sensors import orbit_camera
from geometry640_roofs import roof_mesh
from geometry640_facades import draw_envelopes
from geometry640_texture import transfer
from sensor_selfsup import fuse_surface_priority


def person_triangles(b):
    """Low-poly human proxy, coloured from current RGB returns."""
    l,w,h=np.asarray(b['size'],float); c=np.asarray(b['color'],float)
    out=[]; cols=[]
    def box(x0,x1,y0,y1,z0,z1,color):
        q=np.array([[x0,y0,z0],[x1,y0,z0],[x1,y1,z0],[x0,y1,z0],
                    [x0,y0,z1],[x1,y0,z1],[x1,y1,z1],[x0,y1,z1]],'f')
        for a,b1,d,e in ((0,1,2,3),(4,7,6,5),(0,4,5,1),(1,5,6,2),
                         (2,6,7,3),(3,7,4,0)):
            out.extend([[q[a],q[b1],q[d]],[q[a],q[d],q[e]]]); cols.extend([[color]*3,[color]*3])
    box(-.22*l,.22*l,-.35*w,.35*w,.38*h,.80*h,c)
    box(-.14*l,.14*l,-.22*w,.22*w,.80*h,.94*h,c*.92)
    box(-.12*l,.0,-.18*w,.18*w,.04*h,.40*h,c*.72)
    box(0,.12*l,-.18*w,.18*w,.04*h,.40*h,c*.72)
    box(-.50*l,-.22*l,-.14*w,.14*w,.43*h,.72*h,c*.78)
    box(.22*l,.50*l,-.14*w,.14*w,.43*h,.72*h,c*.78)
    return np.asarray(out,'f'),np.asarray(cols,'f')
sys.path.append(str(OUT/'deps'))
import moderngl as gl

VERTEX = """#version 330
uniform mat4 camera;
uniform vec2 f;
in vec3 pos;
in vec3 rgb;
in vec3 uv;
in float tag;
out vec3 color;
out vec3 world;
out vec3 st;
flat out int owner;
void main() {
    vec3 p=(camera*vec4(pos,1)).xyz;
    gl_Position=vec4(f*p.xy,1.002002*p.z-.5005005,p.z);
    if(tag==0.) gl_Position=vec4(pos.xy,.99999,1.);
    world=pos;
    owner=int(tag);
    color=rgb/255.;
    st=uv;
}"""

FRAGMENT = """#version 330
in vec3 world;
in vec3 color;
in vec3 st;
flat in int owner;
uniform sampler2D road;
uniform sampler3D cars;
uniform sampler2D ring;
uniform mat4 camera;
uniform vec2 f;
uniform vec3 sensor;
uniform vec4 boxes[32];
uniform int count;
uniform vec3 eye;
layout(location=0) out vec4 frag;
layout(location=1) out float depth;
void main(){
    if(owner==7 || owner==8){
        for(int i=0;i<count;i++){
            vec4 b=boxes[i];
            if(all(greaterThan(eye.xy,b.xy)) && all(lessThan(eye.xy,b.zw))
              && all(greaterThan(world.xy,b.xy-.9)) && all(lessThan(world.xy,b.zw+.9))) discard;
        }
    }
    vec3 c=color;
    if(owner==1 || owner==0){
        vec3 ray=transpose(mat3(camera))*vec3((gl_FragCoord.xy/vec2(320.,180.)-1.)/f,1.);
        float t=owner==0?10000.:1./gl_FragCoord.w;
        vec3 v=eye-sensor+ray*min(t,100.);
        vec2 uv=vec2(atan(v.x,v.y)/6.2831853+.5/2048.,
                     atan(v.z,length(v.xy))*1.27323954*(254./255.)+.5);
        vec4 far=texture(ring,uv);
        if(owner==1){
            vec2 q=world.xy/vec2(51.2,-76.8);
            c=texture(road,q+.5).rgb;
            float a=smoothstep(.46,.5,max(abs(q.x),abs(q.y)));
            if(far.a>.75 && abs(ray.z)<.2) c=mix(c,far.rgb,a);
        }else if(abs(ray.z)<.08 && far.a>.75) c=far.rgb;
    }
    if(owner==2 || owner==3){
        vec4 tex=texture(cars,st);
        c=mix(c,tex.rgb,tex.a);
    }
    frag=vec4(c,float(owner)/255.);
    depth=owner==0?10000.:1./gl_FragCoord.w;
}"""


class Mesh:
    def __init__(self):
        self.origin=np.full(3,1e5)
        self.z=self.owner=self.image=np.zeros(1)
        self.vertices=[]
        self.indices=[]
        self.n=0

    def mesh(self,points,colors,tag,uv=None,idx=None):
        p=points.reshape(-1,3)
        v=np.zeros((len(p),10),'f')
        v[:,:3]=p
        v[:,3:6]=np.asarray(colors).reshape(-1,3)
        if uv is not None:
            v[:,6:9]=uv.reshape(-1,3)
        v[:,9]=tag
        self.vertices.append(v)
        if idx is None:
            idx=np.arange(len(p),dtype='i')
        self.indices.append(idx.ravel()+self.n)
        self.n+=len(v)

    def surface(self,s,pose,stride):
        keep=np.s_[::stride,::stride]
        mask=s.surface[keep]
        h,w=mask.shape
        idx=np.flatnonzero(mask.ravel())
        lookup=np.full(mask.size,-1,'i')
        lookup[idx]=np.arange(len(idx))
        a=idx[idx<(h-1)*w]
        b=np.where(a%w==w-1,a-w+1,a+1)
        tri=np.vstack((np.stack([a,b,a+w],1),np.stack([b+w,b,a+w],1)))
        tri=lookup[tri]
        tri=tri[(tri>=0).all(1)]
        distance=s.range[keep][mask]
        d=distance[tri]
        tri=tri[np.ptp(d,1)<.22+.035*d[:,0]]
        xyz=s.unit[keep][mask]*distance[:,None]+s.origin
        self.mesh(transform(xyz,pose),s.color[keep][mask],7,idx=tri)


def car_texture(b,atlas):
    z,y,x=np.mgrid[:24,:24,:48].astype('f')
    q=(np.stack([x,y,z],-1).reshape(-1,3)/[47,23,23]-[.5,.5,0])*b['size']
    vox=np.zeros((len(q),4),'uint8')
    if atlas:
        rgb,d=transfer(q,atlas)
        w=np.clip(1-d/.16,0,.94)
        w[q[:,2]>.92*b['size'][2]]*=.12
        vox[:,:3]=rgb
        vox[:,3]=w*255
    return vox.reshape(24,24,48,4)


class Renderer:
    def __init__(self,ctx,scene):
        self.ctx=ctx
        self.resources=[]
        keep=self.resources.append
        mesh=Mesh()
        road=scene['road'].copy()
        self.sky=np.median(scene['scans'][-1].color[-30:-15].reshape(-1,3),axis=0)/255
        now=scene['scans'][-1]
        horizon=np.dstack((now.color,((now.range==0)|(now.range>35)).astype('uint8')*255))
        ring=ctx.texture((horizon.shape[1],horizon.shape[0]),4,horizon.tobytes())
        keep(ring)
        mesh.mesh(np.array([[-1,-1,0],[3,-1,0],[-1,3,0]]),np.tile(self.sky*255,(3,1)),0)
        xy=np.array([[-240,-240,Z],[240,-240,Z],[240,240,Z],[-240,240,Z]],'f')
        mesh.mesh(xy,np.zeros_like(xy),1,idx=np.array([0,1,2,2,3,0],'i'))
        for i,(s,pose) in enumerate(zip(scene['scans'],scene['poses'])):
            mesh.surface(s,pose,1 if i==len(scene['scans'])-1 else 2)
        draw_envelopes(mesh,scene['blocks'])
        roof_mesh(mesh,scene['roofs'])
        draw_poles(mesh,scene['poles'])
        boxes=np.zeros((32,4),'f')
        for i,(lo,hi,*_) in enumerate(scene['blocks'][:32]):
            boxes[i]=np.r_[lo,hi]
        textures=[]
        shadow=np.zeros((H,W),'uint8')
        for i,(b,atlas) in enumerate(zip(scene['bodies'],scene['atlas'])):
            if b.get('person'):
                pts, cols = person_triangles(b)
                mesh.mesh(transform(pts,b['T']),np.clip(cols,0,255),4)
                textures.append(np.zeros((24,24,48,4),dtype='uint8'))
            else:
                obj=Sections()
                obj.build(b)
                pts=np.array(obj.triangles,'f')
                uv=np.clip(pts/b['size']+[.5,.5,0],0,1)
                uv=(uv*[47,23,23]+.5)/[48,24,24]
                uv[:,:,2]=(uv[:,:,2]+i)/len(scene['bodies'])
                mesh.mesh(transform(pts,b['T']),np.clip(obj.colors,0,255),3 if b['bike'] else 2,uv)
                textures.append(car_texture(b,atlas))
            base=np.array([[-.54,-.6,0],[.49,-.6,0],[.49,.53,0],[-.54,.53,0]])*b['size']
            corners=transform(base,b['T'])[:,:2]/[STEP,-STEP]+[W/2,H/2]
            cv2.fillConvexPoly(shadow,corners.round().astype('i'),115)
        road=(road*(1-cv2.GaussianBlur(shadow,(11,11),2.5)[:,:,None]/255.)).astype('uint8')
        tex=ctx.texture((W,H),3,road.tobytes())
        tex.repeat_x=tex.repeat_y=False
        tex.build_mipmaps()
        tex.anisotropy=8
        keep(tex)
        vox=np.concatenate(textures) if textures else np.zeros((24,24,48,4),'uint8')
        cars=ctx.texture3d((48,24,len(vox)),4,vox.tobytes())
        keep(cars)
        self.textures=(tex,cars,ring)
        self.program=p=ctx.program(vertex_shader=VERTEX,fragment_shader=FRAGMENT)
        keep(p)
        p['road']=0
        p['cars']=1
        p['ring']=2
        p['sensor'].value=tuple(now.origin)
        p['count']=min(32,len(scene['blocks']))
        p['boxes'].write(boxes.tobytes())
        vertices=ctx.buffer(np.concatenate(mesh.vertices).tobytes())
        index=ctx.buffer(np.concatenate(mesh.indices).astype('i').tobytes())
        keep(vertices)
        keep(index)
        self.vao=ctx.vertex_array(p,[(vertices,'3f 3f 3f 1f','pos','rgb','uv','tag')],index)
        keep(self.vao)
        color=ctx.texture((640,360),4)
        depth=ctx.texture((640,360),1,dtype='f4')
        z=ctx.depth_renderbuffer((640,360))
        self.fbo=ctx.framebuffer([color,depth],z)
        self.resources.extend([color,depth,z,self.fbo])
        self.observed_points = np.asarray(scene.get('observed_points', np.zeros((0,3))), np.float32)
        self.observed_colors = np.asarray(scene.get('observed_colors', np.zeros((0,3))), np.uint8)
        self.observed_support = np.asarray(scene.get('observed_support', np.zeros(0)), np.uint16)

    def _surface_priority(self, im, z, owner, pose, K, override_m=.45):
        """Project repeated sensor returns over low-confidence inferred walls.

        This is intentionally a conservative post-pass.  Ground and dynamic
        actors are never replaced.  An observed return can replace only an
        inferred building pixel and only when it is close to the current depth
        or has repeated support.  This prevents a single noisy LiDAR return
        from appearing in front of a car.
        """
        if len(self.observed_points) == 0:
            return im, z, owner
        q = (self.observed_points - pose[:3, 3]) @ pose[:3, :3]
        good = q[:, 2] > .15
        q, col = q[good], self.observed_colors[good]
        sup = self.observed_support[good]
        u = np.rint(K[0, 0] * q[:, 0] / q[:, 2] + K[0, 2]).astype(np.int32)
        v = np.rint(K[1, 1] * q[:, 1] / q[:, 2] + K[1, 2]).astype(np.int32)
        good = (u >= 0) & (u < 640) & (v >= 0) & (v < 360)
        u, v, q, col, sup = u[good], v[good], q[good], col[good], sup[good]
        # Keep the closest observation per output pixel.
        order = np.argsort(q[:, 2])
        seen = set()
        for i in order:
            key = (int(u[i]), int(v[i]))
            if key in seen:
                continue
            seen.add(key)
            x, y = key
            if owner[y, x] not in (7, 8):
                continue
            if owner[y, x] == 8 and sup[i] < 2 and q[i, 2] > z[y, x] + override_m:
                continue
            if owner[y, x] == 8 and q[i, 2] > z[y, x] + override_m:
                continue
            im[y, x] = col[i]
            if x + 1 < 640 and owner[y, x + 1] == 8:
                im[y, x + 1] = col[i]
            z[y, x] = q[i, 2]
            owner[y, x] = 7
        return im, z, owner

    def render(self,yaw,*,layers=True,surface_priority=True,**kwargs):
        pose,K,_=orbit_camera(yaw,**kwargs)
        self.fbo.use()
        self.ctx.enable_only(gl.DEPTH_TEST)
        self.fbo.clear(*self.sky,0.)
        for i,t in enumerate(self.textures):
            t.use(i)
        p=self.program
        p['camera'].write(np.linalg.inv(pose).T.astype('f').tobytes())
        p['f'].value=(float(K[0,0]/320),float(K[1,1]/180))
        p['eye'].value=tuple(pose[:3,3])
        self.vao.render()
        # FBO row 0 corresponds to the top of the sensor view (positive y down).
        im=np.frombuffer(self.fbo.read(components=4),np.uint8).reshape(360,640,4)
        if not layers:
            return im[:,:,:3].copy()
        z=np.frombuffer(self.fbo.read(attachment=1,components=1,dtype='f4'),np.float32).reshape(360,640)
        rgb, depth, owner = im[:,:,:3].copy(), np.where(im[:,:,3]==0,1e4,z), im[:,:,3].copy()
        if surface_priority:
            rgb, depth, owner = self._surface_priority(rgb, depth, owner, pose, K)
        return rgb, depth, owner

    def close(self):
        for obj in reversed(self.resources):
            obj.release()
