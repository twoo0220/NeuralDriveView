#include "gaussian_reference.h"
#include <algorithm>
#include <iostream>

namespace ndv {
std::vector<Gaussian> gaussianFixture() {
    return {
        {-.38f,.02f,.5f,.82f, 0,0,0,1, .31f,.57f,.38f,.91f, 1,.05f,0,1},
        {.42f,-.03f,.52f,.76f, 0,0,0,1, .47f,.46f,.41f,.88f, .03f,.01f,1,2},
        {1.5f,1.65f,1.2f,.95f, .5f,.5f,.5f,.5f, .68f,.13f,.24f,1, .12f,.96f,.2f,3},
        {-.7f,-1.8f,.12f,.94f, 0,0,.38268343f,.92387953f, .61f,.12f,.06f,.8f, 1,.52f,.01f,4},
        {0,0,.5f,1, 0,0,0,1, 1,1,1,0, 1,1,1,5},
        {0,0,900,1, 0,0,0,1, 1,1,1,1, 1,1,1,6},
        {0,0,-900,1, 0,0,0,1, 1,1,1,1, 1,1,1,7},
        // Nearly parallel to the camera plane, far outside the vertical FOV.
        {0,0,17,1, 0,0,0,1, .5f,.5f,.5f,1, 1,1,0,8}
    };
}

// Independent CPU oracle: differentiate projected principal axes numerically,
// then evaluate the inverse 2D covariance directly at the pixel centres.
void checkGaussianImage(const std::vector<Gaussian>& data, const Camera& cam, Extent2D size,
                        const std::array<uint8_t,4>* pixels, const float* depth, int yaw) {
    struct Ellipse {
        double u,v,z,xx,xy,yy;
        const Gaussian* gaussian;
    };
    std::vector<Ellipse> ellipses;
    for (const auto& g : data) {
        auto project = [&](double dx, double dy, double dz) {
            auto dot = [&](const Vec& axis) {
                return (g.x+dx-cam.eye[0])*axis[0]+(g.y+dy-cam.eye[1])*axis[1]+(g.z+dz-cam.eye[2])*axis[2];
            };
            const double z=dot(cam.forward);
            return std::array<double,3>{.5*size.width*(1+cam.projection[0]*dot(cam.right)/z),
                                        .5*size.height*(1+cam.projection[1]*dot(cam.down)/z),z};
        };
        const auto center=project(0,0,0);
        if (center[2]<=cam.projection[2] || center[2]>=cam.projection[3] || g.confidence*g.opacity==0) continue;
        if (std::abs(2*center[0]/size.width-1)>1.35 || std::abs(2*center[1]/size.height-1)>1.35) continue;
        const double x=g.qx,y=g.qy,z=g.qz,w=g.qw;
        const double axes[3][3] = {
            {1-2*(y*y+z*z),2*(x*y+z*w),2*(x*z-y*w)},
            {2*(x*y-z*w),1-2*(x*x+z*z),2*(y*z+x*w)},
            {2*(x*z+y*w),2*(y*z-x*w),1-2*(x*x+y*y)}};
        const double scale[]{g.sx,g.sy,g.sz};
        double xx=.25, xy=0, yy=.25;
        for (int i=0;i<3;++i) {
            const auto& a=axes[i];
            const double h=1e-4;
            const auto plus=project(h*a[0],h*a[1],h*a[2]);
            const auto minus=project(-h*a[0],-h*a[1],-h*a[2]);
            const double du=(plus[0]-minus[0])*scale[i]/(2*h);
            const double dv=(plus[1]-minus[1])*scale[i]/(2*h);
            xx+=du*du; xy+=du*dv; yy+=dv*dv;
        }
        const double det=xx*yy-xy*xy;
        ellipses.push_back({center[0],center[1],center[2],yy/det,-xy/det,xx/det,&g});
    }
    std::stable_sort(ellipses.begin(),ellipses.end(),[](const auto& a,const auto& b){return a.z>b.z;});
    size_t checked=0, overlap=0;
    int worst=0;
    for (uint32_t y=0;y<size.height;++y) for (uint32_t x=0;x<size.width;++x) {
        const size_t i=y*size.width+x;
        if (depth[i]!=1.f) throw std::runtime_error("Gaussian pass wrote depth");
        double rgba[4]{};
        int layers=0;
        bool edge=false;
        for (const auto& e : ellipses) {
            const double u=x+.5-e.u, v=y+.5-e.v;
            const double r2=e.xx*u*u+2*e.xy*u*v+e.yy*v*v;
            if (std::abs(r2-9.)<.002) edge=true;
            if (r2>9) continue;
            ++layers;
            const auto& g=*e.gaussian;
            const double a=g.opacity*g.confidence*std::exp(-.5*r2);
            const double src[4]{g.r,g.g,g.b,1};
            for (int k=0;k<4;++k) rgba[k]=src[k]*a+rgba[k]*(1-a);
        }
        if (edge) continue;
        if (layers>1) ++overlap;
        ++checked;
        for (int k=0;k<4;++k)
            worst=std::max(worst,std::abs(int(std::round(rgba[k]*255))-pixels[i][k]));
    }
    std::cout << "yaw=" << yaw << " checked=" << checked << " overlap=" << overlap
              << " max RGBA8 error=" << worst << '\n';
    if (worst>3 || !overlap || checked<size.width*size.height*.99)
        throw std::runtime_error("Gaussian projection or blending mismatch");
}
} // namespace ndv
