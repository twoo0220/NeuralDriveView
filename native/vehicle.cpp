#include "vehicle.h"
#include "raster.h"

#include <cmath>
#include <cstddef>
#include <cstring>
#include <vector>

namespace ndv {
namespace {
constexpr uint32_t vehicleVertex[] =
#include "vehicle.vert.inc"
;
constexpr uint32_t vehicleFragment[] =
#include "vehicle.frag.inc"
;
constexpr uint32_t vehicleLayer[] =
#include "vehicle.layer.inc"
;
constexpr float tau = 6.283185307f;
enum Surface : uint32_t { Paint, Glass, Trim, Tire, Alloy, Tail, Mirror, Cap };
struct Point { float x,y,z; };
struct Vertex { Point p, n; Surface surface; };
using Mesh = std::vector<Vertex>;

Point operator-(Point a, Point b) { return {a.x-b.x,a.y-b.y,a.z-b.z}; }
Point unit(Point n) {
    const float len = std::sqrt(n.x*n.x+n.y*n.y+n.z*n.z);
    if (!(len > 0)) throw std::runtime_error("Degenerate vehicle normal");
    return {n.x/len,n.y/len,n.z/len};
}
Point normal(Point u, Point v) {
    return unit({u.y*v.z-u.z*v.y, u.z*v.x-u.x*v.z, u.x*v.y-u.y*v.x});
}

void quad(Mesh& mesh, Point a, Point b, Point c, Point d, Surface surface) {
    const auto n = normal(b-a,c-a);
    for (auto p : {a,b,c,a,c,d}) mesh.push_back({p,n,surface});
}

struct Profile { float z, rear, front, halfWidth; Surface surface; };
// Longitudinal dimensions relative to the rear axle, in metres. Each
// material describes the band ending at this cross section.
constexpr Profile body[] = {
    {.18f,-.83f,3.50f,.82f,Trim}, {.24f,-.96f,3.63f,.89f,Trim},
    {.29f,-.98f,3.66f,.90f,Trim}, {.33f,-1.f,3.68f,.897f,Paint},
    {.40f,-1.01f,3.69f,.902f,Paint}, {.49f,-.99f,3.685f,.909f,Paint},
    {.59f,-.958f,3.68f,.916f,Paint}, {.70f,-.96f,3.65f,.925f,Paint},
    {.82f,-.971f,3.55f,.932f,Paint}, {.86f,-.96f,3.48f,.928f,Paint},
    {.91f,-.928f,3.28f,.912f,Paint}, {.95f,-.867f,2.99f,.891f,Paint},
    {.99f,-.77f,2.55f,.865f,Paint}, {1.02f,-.69f,2.48f,.85f,Trim},
    {1.16f,-.485f,2.28f,.815f,Glass}, {1.32f,-.23f,2.02f,.761f,Glass},
    {1.41f,-.055f,1.86f,.72f,Glass}, {1.46f,.08f,1.74f,.695f,Glass},
    {1.49f,.14f,1.69f,.66f,Paint}, {1.51f,.22f,1.61f,.59f,Paint},
    {1.52f,.36f,1.47f,.47f,Paint}
};

void shell(Mesh& mesh) {
    // Intersect radial rays with a rounded rectangle. Angular sampling
    // keeps vertices along the middle of each face as well as the corners.
    constexpr int segments = 160;
    constexpr int bands = int(std::size(body));
    using Ring = std::array<Point,segments>;
    std::array<Ring,bands> rows;
    for (int i=0; i<segments; ++i) {
        const float t=tau*i/segments;
        const float x=std::cos(t), y=std::sin(t);
        const float scale=1/std::sqrt(std::cbrt(x*x*x*x*x*x+y*y*y*y*y*y));
        for (int k=0; k<bands; ++k) {
            const auto& b=body[k];
            rows[k][i]={(b.front+b.rear+(b.front-b.rear)*x*scale)*.5f,
                        b.halfWidth*y*scale,b.z};
        }
    }
    for (int k=1; k<bands; ++k) {
        const auto mat=body[k].surface;
        // Share normals across curved panels, break them at material seams.
        auto vertex=[&](int row,int i) {
            const auto& ring=rows[row];
            const auto tangent=ring[(i+1)%segments]-ring[(i+segments-1)%segments];
            int lo=row, hi=row;
            if (row>0 && body[row].surface==mat) --lo;
            if (row+1<bands && body[row+1].surface==mat) ++hi;
            const Point n=normal(tangent,rows[hi][i]-rows[lo][i]);
            return Vertex{ring[i],n,mat};
        };
        for (int i=0; i<segments; ++i) {
            const int j=(i+1)%segments;
            const auto a=vertex(k-1,i), b=vertex(k-1,j), c=vertex(k,j), d=vertex(k,i);
            mesh.insert(mesh.end(),{a,b,c,a,c,d});
        }
    }
    for (int k : {0,bands-1}) {
        const auto& band=body[k];
        const Point center{(band.front+band.rear)*.5f,0,band.z};
        for (int i=0;i<segments;++i)
            for (auto p : {center,rows[k][i],rows[k][(i+1)%segments]})
                mesh.push_back({p,{0,0,k==0 ? -1.f : 1.f},band.surface});
    }
}

void wheel(Mesh& mesh, float x, float side) {
    auto at = [&](float r, float t, float y) -> Point {
        return {x+r*std::cos(t),side*y,.345f+r*std::sin(t)};
    };
    constexpr int segments=64;
    for (int i=0;i<segments;++i) {
        const float a=tau*i/segments, b=tau*((i+1)%segments)/segments;
        auto ring=[&](float r0,float y0,float r1,float y1,Surface mat) {
            quad(mesh,at(r0,a,y0),at(r0,b,y0),at(r1,b,y1),at(r1,a,y1),mat);
        };
        // Rounded shoulder, sidewall and a recessed alloy rim.
        ring(.345f,.69f,.345f,.905f,Tire);
        ring(.345f,.905f,.334f,.935f,Tire);
        ring(.334f,.935f,.31f,.95f,Tire);
        ring(.31f,.95f,.26f,.95f,Tire);
        ring(.26f,.95f,.243f,.946f,Tire);
        ring(.243f,.946f,.229f,.951f,Alloy);
        ring(.229f,.951f,.217f,.935f,Trim);
        auto disc=[&](float r,float y,Surface mat) {
            for (auto p : {at(0,0,y),at(r,a,y),at(r,b,y)})
                mesh.push_back({p,{0,side,0},mat});
        };
        disc(.345f,.69f,Tire);
        disc(.219f,.935f,Trim);
        disc(.063f,.957f,Alloy);
        disc(.035f,.959f,Trim);
    }
    for (int i=0;i<5;++i) {
        const float a=tau*i/5;
        for (float s : {-1.f,1.f})
            quad(mesh,at(.044f,a,.955f),at(.227f,a+s*.16f,.946f),
                 at(.227f,a+s*.30f,.946f),at(.044f,a+s*.49f,.955f),Alloy);
    }
}

// Rounded mirror housings with normals from the ellipsoid gradient.
void oval(Mesh& mesh,Point center,Point radii,Surface mat) {
    auto vertex=[&](int i,int j) {
        const float a=tau*(i%32)/32, b=tau*(j-6)/24;
        const float h=(j==0 || j==12) ? 0.f : std::cos(b);
        const Point p{std::cos(a)*h,std::sin(a)*h,std::sin(b)};
        return Vertex{{center.x+radii.x*p.x,center.y+radii.y*p.y,center.z+radii.z*p.z},
                      unit({p.x/radii.x,p.y/radii.y,p.z/radii.z}),mat};
    };
    for (int j=0;j<12;++j)
        for (int i=0;i<32;++i) {
            const auto a=vertex(i,j),b=vertex(i+1,j),c=vertex(i+1,j+1),d=vertex(i,j+1);
            if (j>0) mesh.insert(mesh.end(),{a,b,c});
            if (j<11) mesh.insert(mesh.end(),{a,c,d});
        }
}

void spoiler(Mesh& mesh) {
    // Follow the arc of the top of the rear window, taper at the ends.
    auto point=[](int i,float x,float z) -> Point {
        const float t=i/16.f;
        const float tip=t*t*t*t;
        return {x+.073f*tip,.64f*t,1.456f+z*(1-.55f*tip)-.015f*t*t};
    };
    for (int i=-16;i<16;++i) {
        auto strip=[&](float x1,float z1,float x2,float z2,Surface mat) {
            quad(mesh,point(i,x1,z1),point(i+1,x1,z1),point(i+1,x2,z2),point(i,x2,z2),mat);
        };
        strip(-.133f,.006f,.136f,.026f,Cap);
        strip(.136f,.026f,.136f,-.018f,Cap);
        strip(.136f,-.018f,-.133f,-.024f,Trim);
        strip(-.133f,-.024f,-.133f,.006f,i>=-8 && i<8 ? Tail : Trim);
    }
    for (int i : {-16,16})
        quad(mesh,point(i,-.133f,.006f),point(i,.136f,.026f),
             point(i,.136f,-.018f),point(i,-.133f,-.024f),Cap);
}

Mesh buildMesh() {
    Mesh mesh;
    mesh.reserve(48000);
    shell(mesh);
    spoiler(mesh);
    for (float s : {-1.f,1.f}) {
        oval(mesh,{2.066f,.89f*s,1.027f},{.064f,.112f,.034f},Trim);
        oval(mesh,{2.035f,.993f*s,1.076f},{.105f,.125f,.066f},Mirror);
        for (float x : {0.f,2*halfWheelbase}) wheel(mesh,x,s);
    }
    for (auto& v : mesh) v.p.x -= halfWheelbase;
    return mesh;
}
} // namespace

void Vehicle::create(vk::PhysicalDevice gpu, vk::Device device, vk::RenderPass pass,
                     vk::PipelineLayout layout, vk::Extent2D extent, bool layer) {
    using namespace vk;
    const auto mesh = buildMesh();
    count = static_cast<uint32_t>(mesh.size());
    const DeviceSize bytes = mesh.size()*sizeof(Vertex);
    buffer = device.createBufferUnique({{},bytes,BufferUsageFlagBits::eVertexBuffer});
    memory = allocate(gpu,device,device.getBufferMemoryRequirements(*buffer),
                      MemoryPropertyFlagBits::eHostVisible | MemoryPropertyFlagBits::eHostCoherent);
    device.bindBufferMemory(*buffer,*memory,0);
    std::memcpy(device.mapMemory(*memory,0,bytes),mesh.data(),bytes);
    device.unmapMemory(*memory);

    const VertexInputBindingDescription binding{0,sizeof(Vertex),VertexInputRate::eVertex};
    const std::array<VertexInputAttributeDescription,3> attributes{{
        {0,0,Format::eR32G32B32Sfloat,offsetof(Vertex,p)},
        {1,0,Format::eR32G32B32Sfloat,offsetof(Vertex,n)},
        {2,0,Format::eR32Uint,offsetof(Vertex,surface)}}};
    PipelineVertexInputStateCreateInfo input;
    input.setVertexBindingDescriptions(binding).setVertexAttributeDescriptions(attributes);
    if (layer)
        pipeline = makePipeline(device,pass,layout,extent,vehicleVertex,vehicleLayer,input,
                                PrimitiveTopology::eTriangleList,Compositing::Opaque,true);
    else
        pipeline = makePipeline(device,pass,layout,extent,vehicleVertex,vehicleFragment,input,PrimitiveTopology::eTriangleList);
}

void Vehicle::draw(vk::CommandBuffer cmd) const {
    const vk::DeviceSize offset = 0;
    cmd.bindPipeline(vk::PipelineBindPoint::eGraphics,*pipeline);
    cmd.bindVertexBuffers(0,*buffer,offset);
    cmd.draw(count,1,0,0);
}
} // namespace ndv
