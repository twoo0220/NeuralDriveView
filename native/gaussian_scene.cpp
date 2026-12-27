#include "gaussian_renderer.h"
#include <array>
#include <cmath>
#include <fstream>
#include <random>

namespace ndv {
GaussianFile loadGaussians(const char* path) {
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    if (!input) throw std::runtime_error(std::string("Cannot open Gaussian scene: ")+path);
    const auto bytes = input.tellg();
    input.seekg(0);
    // Little-endian NDVG. Positions are already relative to the axle midpoint.
    uint32_t header[4]{};
    if (!input.read(reinterpret_cast<char*>(header), sizeof(header)) ||
        header[0] != 0x4756444eu || (header[1] != 1 && header[1] != 2) || header[2] != sizeof(Gaussian))
        throw std::runtime_error("Expected NDVG v1 or v2 with 64-byte Gaussian records");
    const uint32_t count = header[3];
    GaussianFile scene;
    if (header[1] == 2 && !input.read(reinterpret_cast<char*>(&scene.groundCount), sizeof(uint32_t)))
        throw std::runtime_error("Missing NDVG ground count");
    if (scene.groundCount >= count || count > (1u << 21) ||
        bytes - input.tellg() != std::streamoff(count*sizeof(Gaussian)))
        throw std::runtime_error("Invalid NDVG record count or payload size");
    scene.records.resize(count);
    if (!input.read(reinterpret_cast<char*>(scene.records.data()), count*sizeof(Gaussian)))
        throw std::runtime_error("Cannot read NDVG payload");
    return scene; // GaussianRenderer checks every record before upload.
}

// Fixed calibration boulevard. Every element, including the vehicle proxy, is a splat.
std::vector<Gaussian> gaussianScene() {
    using RGB = std::array<float,3>;
    constexpr RGB asphalt{.027f,.046f,.076f}, curb{.15f,.23f,.32f};
    constexpr RGB gold{1.f,.49f,.12f}, ice{.42f,.84f,1.f}, red{1.f,.015f,.005f};
    constexpr RGB dark{.006f,.012f,.025f}, pearl{.62f,.79f,.93f};
    std::vector<Gaussian> scene;
    std::mt19937 rng(103);
    auto random = [&] { return float(rng()>>8)/16777216.f; };
    auto add = [&](float x,float y,float z,float a,float b,float c,RGB color,
                   float opacity=.95f,float yaw=0.f) {
        scene.push_back({x,y,z,opacity,0,0,std::sin(yaw*.5f),std::cos(yaw*.5f),
                         a,b,c,1,color[0],color[1],color[2],0});
    };

    for (int i=-70; i<=70; ++i) {
        const float x=i*.48f;
        for (int j=-19; j<=19; ++j)
            add(x,j*.36f,-.04f,.42f,.29f,.022f,asphalt);
        for (float s : {-1.f,1.f}) {
            if ((i+70)%10 < 5) add(x,s*1.85f,.012f,.32f,.043f,.014f,ice);
            add(x,s*5.3f,.01f,.42f,.048f,.014f,gold);
            add(x,s*5.65f,.105f,.42f,.14f,.09f,curb);
            if (std::abs(i)%14==7) {
                for (int k=0;k<10;++k)
                    add(x,s*5.9f,k*.34f,.032f,.032f,.31f,curb);
                add(x,s*5.6f,3.42f,.09f,.37f,.06f,ice);
                add(x,s*5.32f,3.38f,.34f,.35f,.28f,ice,.35f);
                add(x,s*4.f,.03f,.62f,.35f,.015f,ice,.18f);
            }
        }
    }

    for (float s : {-1.f,1.f}) {
        for (int i=-6;i<=6;++i) {
            const float x=(i+.5f)*5.6f, y=s*(10.f+random()*1.8f);
            const int floors=4+int(random()*12);
            const float tone=.035f+random()*.06f;
            for (int level=0;level<floors;++level) {
                for (int j=-3;j<=3;++j) {
                    const float u=x+.78f*j, h=.55f+level*.96f;
                    add(u,y,h,.68f,.44f,.78f,{tone*.53f,tone,tone*1.65f});
                    if (random()<.54f)
                        add(u,y-s*.56f,h,.168f,.025f,.218f,random()<.45f?gold:ice,.3f+.55f*random());
                }
            }
            // Sunlit and shaded clusters on the same trunk.
            for (int k=0;k<7;++k)
                add(x,s*7.9f,.36f*k,.12f,.12f,.32f,dark);
            for (int k=0;k<170;++k) {
                const float t=6.28318f*random(), r=random(), dz=random()*1.8f;
                const RGB leaf = s>0 ? RGB{.04f,.14f+.1f*dz,.15f} : RGB{.52f+.22f*dz,.12f+.12f*dz,.045f};
                add(x+r*std::cos(t),s*7.9f+r*std::sin(t),2.15f+dz,
                    .21f,.11f,.14f,leaf,.78f,t);
            }
        }
    }

    // Sample the shell in narrow bands. No mesh or depth inference is used here.
    add(0,0,.025f,1.86f,.96f,.02f,dark);
    for (int i=-60;i<=60;++i) {
        const float x=i*.036f;
        const float w=.86f-.2f*std::pow(std::abs(x)/2.16f,6.f);
        const float roof=1.43f-.88f*std::pow(std::abs(x+.24f)/1.62f,2.6f);
        const float h=.87f-.14f*std::pow(std::abs(x)/2.16f,4.f);
        for (int j=-20;j<=20;++j) {
            const float t=j/20.f;
            const float y=w*t;
            add(x,y,h-.046f*t*t,.031f,.033f,.03f,pearl);
            if (roof>h) {
                const bool pillar=std::abs(x+.29f)<.055f && std::abs(j)>16;
                const RGB glass{.028f,.066f,.104f};
                add(x,y*.83f,roof-.06f*t*t,.033f,.032f,.034f,
                    std::abs(j)>=19?pearl:glass);
                if (std::abs(j)==20) {
                    for (float z=h;z<roof-.05f;z+=.04f) {
                        const float taper=(z-h)/(roof-h);
                        add(x,y*(.98f-.15f*taper),z,.034f,.026f,.044f,pillar?dark:glass);
                    }
                }
            }
            if (std::abs(j)==20 || std::abs(i)==60) {
                for (float z=.23f;z<h;z+=.042f) {
                    const float dx=std::abs(x)-1.38f;
                    if (dx*dx+(z-.34f)*(z-.34f)<.13f) continue;
                    add(x,y,z,.034f,.032f,.037f,z<.32f?dark:pearl);
                }
            }
        }
    }
    for (float s : {-1.f,1.f}) {
        for (float axle : {-1.38f,1.38f}) {
            for (int j=0;j<56;++j) {
                const float t=6.2831853f*j/56;
                for (int k=0;k<9;++k) {
                    const float r=.04f*k;
                    const bool spoke=k<2 || k==5 || (k<5 && j%8==0);
                    add(axle+r*std::cos(t),s*(spoke?.923f:.888f),.35f+r*std::sin(t),
                        .029f,spoke?.021f:.052f,.029f,spoke?pearl:dark);
                }
            }
        }
        add(.77f,s*.94f,.94f,.093f,.095f,.051f,dark);
        add(2.175f,s*.49f,.7f,.046f,.18f,.033f,ice);
        add(-2.17f,s*.51f,.62f,.046f,.18f,.043f,red);
        add(-2.23f,s*.52f,.63f,.11f,.25f,.115f,red,.29f);
    }
    for (int i=-14;i<=14;++i) add(-2.195f,i*.044f,.67f,.023f,.046f,.016f,red);
    return scene;
}
} // namespace ndv
