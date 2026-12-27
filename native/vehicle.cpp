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
enum Surface : uint32_t { Paint, Glass, Trim, Tire, Alloy, Tail, Head, Plate };
struct Point { float x,y,z; };
struct Vertex { Point p, n; Surface surface; };
using Mesh = std::vector<Vertex>;

Point operator-(Point a, Point b) { return {a.x-b.x,a.y-b.y,a.z-b.z}; }
Point normal(Point a, Point b, Point c) {
    const auto u = b-a, v = c-a;
    Point n{u.y*v.z-u.z*v.y, u.z*v.x-u.x*v.z, u.x*v.y-u.y*v.x};
    const float len = std::sqrt(n.x*n.x+n.y*n.y+n.z*n.z);
    if (!(len > 0)) throw std::runtime_error("Degenerate vehicle triangle");
    return {n.x/len,n.y/len,n.z/len};
}

void quad(Mesh& mesh, Point a, Point b, Point c, Point d, Surface surface) {
    const auto n = normal(a,b,c);
    for (auto p : {a,b,c,a,c,d}) mesh.push_back({p,n,surface});
}

void box(Mesh& mesh, Point p, Point size, Surface surface) {
    const auto a = Point{size.x/2,size.y/2,size.z/2};
    const auto x = p.x, y = p.y, z = p.z;
    for (float s : {-1.f,1.f}) {
        const float i=x+s*a.x, j=y+s*a.y, k=z+s*a.z;
        quad(mesh,{i,y-a.y,z-a.z},{i,y+a.y,z-a.z},{i,y+a.y,z+a.z},{i,y-a.y,z+a.z},surface);
        quad(mesh,{x-a.x,j,z-a.z},{x+a.x,j,z-a.z},{x+a.x,j,z+a.z},{x-a.x,j,z+a.z},surface);
        quad(mesh,{x-a.x,y-a.y,k},{x+a.x,y-a.y,k},{x+a.x,y+a.y,k},{x-a.x,y+a.y,k},surface);
    }
}

struct Profile { float z, rear, front, halfWidth; Surface surface; };
// Same dimensions as neuraldrive.vehicle.car_mesh(), in metres relative to the rear axle.
constexpr Profile body[] = {
    {.18f,-.83f,3.50f,.82f,Trim}, {.29f,-.98f,3.66f,.88f,Trim},
    {.39f,-1.01f,3.69f,.89f,Paint}, {.57f,-.94f,3.68f,.905f,Paint},
    {.73f,-.97f,3.66f,.915f,Paint}, {.86f,-.96f,3.49f,.91f,Paint},
    {.94f,-.88f,3.02f,.885f,Paint}, {.99f,-.77f,2.55f,.865f,Paint},
    {1.02f,-.69f,2.48f,.85f,Trim}, {1.38f,-.10f,1.90f,.73f,Glass},
    {1.46f,.08f,1.74f,.695f,Glass}, {1.49f,.11f,1.71f,.675f,Paint},
    {1.51f,.17f,1.65f,.59f,Paint}, {1.52f,.25f,1.56f,.54f,Glass}
};

void shell(Mesh& mesh) {
    constexpr int segments = 96;
    using Ring = std::array<Point,segments>;
    Ring last{}, row{};
    for (const auto& band : body) {
        for (int i=0; i<segments; ++i) {
            const float t = tau*i/segments;
            const float x = std::cbrt(std::cos(t)), y = std::cbrt(std::sin(t));
            row[i] = {(band.front+band.rear + (band.front-band.rear)*x)*.5f,
                      band.halfWidth*y,band.z};
        }
        const bool bottom = &band == &body[0];
        // Interpolate around each band, keeping sharp creases between materials.
        Ring normals{};
        if (!bottom) {
            for (int i=0; i<segments; ++i) {
                const auto tangent = row[(i+1)%segments]-row[(i+segments-1)%segments];
                normals[i] = normal({},tangent,row[i]-last[i]);
            }
        }
        for (int i=0; i<segments; ++i) {
            const int j = (i+1)%segments;
            if (!bottom) {
                for (int k : {i,j}) mesh.push_back({last[k],normals[k],band.surface});
                mesh.push_back({row[j],normals[j],band.surface});
                mesh.push_back({last[i],normals[i],band.surface});
                for (int k : {j,i}) mesh.push_back({row[k],normals[k],band.surface});
            }
            if (bottom || &band == &body[std::size(body)-1]) {
                Point center{(band.front+band.rear)*.5f,0,band.z};
                for (Point p : {center,row[i],row[j]})
                    mesh.push_back({p,{0,0,1},band.surface});
            }
        }
        last = row;
    }
}

void wheel(Mesh& mesh, float x, float side) {
    auto at = [&](float r, float t, float y) -> Point {
        return {x+r*std::cos(t),side*y,.345f+r*std::sin(t)};
    };
    constexpr int segments = 48;
    for (int i=0; i<segments; ++i) {
        const float a = tau*i/segments, b = tau*((i+1)%segments)/segments;
        quad(mesh,at(.345f,a,.69f),at(.345f,b,.69f),at(.345f,b,.946f),at(.345f,a,.946f),Tire);
        auto disc = [&](float r, float y, Surface surface) {
            for (auto p : {at(0,0,y),at(r,a,y),at(r,b,y)})
                mesh.push_back({p,{0,side,0},surface});
        };
        disc(.345f,.69f,Tire);
        disc(.345f,.946f,Tire);
        disc(.248f,.949f,Alloy);
        disc(.216f,.951f,Trim);
        disc(.06f,.955f,Alloy);
    }
    for (int i=0; i<7; ++i) {
        const float a = tau*i/7;
        quad(mesh,at(.038f,a-.38f,.953f),at(.224f,a-.08f,.953f),
             at(.224f,a+.08f,.953f),at(.038f,a+.38f,.953f),Alloy);
    }
}

Mesh buildMesh() {
    Mesh mesh;
    shell(mesh);
    box(mesh,{.87f,0,1.521f},{.065f,1.12f,.012f},Trim);
    box(mesh,{-.115f,0,1.427f},{.14f,1.27f,.036f},Paint);
    box(mesh,{-.19f,0,1.413f},{.018f,.62f,.018f},Tail);
    box(mesh,{-.962f,0,.787f},{.036f,1.47f,.14f},Trim);
    box(mesh,{-.984f,0,.824f},{.012f,1.45f,.022f},Tail);
    box(mesh,{-.974f,0,.568f},{.048f,.54f,.154f},Trim);
    box(mesh,{-1.001f,0,.568f},{.015f,.45f,.103f},Plate);
    box(mesh,{-1.004f,0,.323f},{.04f,1.42f,.086f},Trim);
    box(mesh,{3.68f,0,.41f},{.035f,1.24f,.115f},Trim);
    for (float s : {-1.f,1.f}) {
        box(mesh,{-.985f,.599f*s,.776f},{.021f,.275f,.053f},Tail);
        box(mesh,{-1.016f,.615f*s,.409f},{.032f,.22f,.025f},Tail);
        box(mesh,{3.651f,.55f*s,.689f},{.046f,.34f,.055f},Head);
        box(mesh,{2.08f,.945f*s,1.027f},{.19f,.235f,.105f},Trim);
        for (float x : {-.07f,1.13f})
            box(mesh,{x,.913f*s,.825f},{.17f,.018f,.026f},Trim);
        box(mesh,{1.38f,.89f*s,.304f},{1.93f,.046f,.057f},Trim);
        quad(mesh,{.84f,.851f*s,1.02f},{.94f,.851f*s,1.02f},
             {.94f,.731f*s,1.38f},{.84f,.731f*s,1.38f},Trim);
        for (float x : {0.f,2*halfWheelbase}) wheel(mesh,x,s);
    }
    // The Orbit camera targets the midpoint of the axles.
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
