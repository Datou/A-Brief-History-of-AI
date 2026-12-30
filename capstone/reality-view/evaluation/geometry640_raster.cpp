// CPU triangle z-buffer for measured panoramic depth grids and fitted actor meshes.
#include <algorithm>
#include <cmath>
#include <cstdint>
using namespace std;
struct V { float x,y,z,r,g,b; };
struct Canvas {
    int w,h;
    float *depth;
    uint8_t *rgb, *owner;
    int tag;
    void tri(const V &a,const V &b,const V &c, bool grid){
        if(min({a.z,b.z,c.z}) < .25f) return;
        if(grid && max({a.z,b.z,c.z})-min({a.z,b.z,c.z}) > .23f+.035f*a.z) return;
        int x0=max(0,(int)ceil(min({a.x,b.x,c.x}))), x1=min(w-1,(int)floor(max({a.x,b.x,c.x})));
        int y0=max(0,(int)ceil(min({a.y,b.y,c.y}))), y1=min(h-1,(int)floor(max({a.y,b.y,c.y})));
        if(x0>x1 || y0>y1 || (grid && (x1-x0>24 || y1-y0>24))) return;
        float ux=b.x-a.x,uy=b.y-a.y,vx=c.x-a.x,vy=c.y-a.y, det=ux*vy-uy*vx;
        if(abs(det)<1e-7f) return;
        float k=1.f/det;
        for(int y=y0;y<=y1;y++)for(int x=x0;x<=x1;x++){
            float u=((x-a.x)*vy-(y-a.y)*vx)*k, v=((y-a.y)*ux-(x-a.x)*uy)*k, t=1-u-v;
            if(min({u,v,t})<-.0001f)continue;
            int i=y*w+x;
            float s=1.f/(t/a.z+u/b.z+v/c.z);
            if(s>depth[i]+.001f)continue;
            depth[i]=s;owner[i]=(uint8_t)tag;
            t*=s/a.z; u*=s/b.z; v*=s/c.z;
            rgb[3*i]=(uint8_t)clamp(t*a.r+u*b.r+v*c.r+.5f,0.f,255.f);
            rgb[3*i+1]=(uint8_t)clamp(t*a.g+u*b.g+v*c.g+.5f,0.f,255.f);
            rgb[3*i+2]=(uint8_t)clamp(t*a.b+u*b.b+v*c.b+.5f,0.f,255.f);
        }
    }
};
extern "C" __declspec(dllexport) void raster(int w,int h,float *depth,uint8_t *rgb,
    uint8_t *owner,int tag,const V *p,int rows,int cols){
    Canvas canvas={w,h,depth,rgb,owner,tag};
    if(cols==0){
        for(int i=0;i<rows;i++,p+=3)canvas.tri(p[0],p[1],p[2],false);
    }else{
        for(int j=0;j<rows-1;j++)for(int i=0;i<cols;i++){
            int n=j*cols+i,m=j*cols+(i+1)%cols;
            canvas.tri(p[n],p[m],p[n+cols],true);
            canvas.tri(p[m+cols],p[m],p[n+cols],true);
        }
    }
}
