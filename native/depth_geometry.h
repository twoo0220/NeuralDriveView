#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

namespace ndv::depth {
using Positions = std::array<std::array<double,3>,6>;

// DA3 pose conditioning uses the first camera as reference, and the lower
// median distance to that camera as the translation unit (torch.median).
inline Positions encode(const float* ext, const float* k, float* pose) {
    Positions world{};
    double distances[6]{};
    for (int i=0; i<6; ++i) {
        auto e = ext + i*16;
        auto p = pose + i*9;
        double r[3][3]{};
        for (int j=0; j<3; ++j) {
            for (int a=0; a<3; ++a) {
                world[i][j] -= double(e[4*a+j])*e[4*a+3];
                for (int b=0; b<3; ++b)
                    r[j][b] += double(ext[4*j+a])*e[4*b+a];
            }
        }
        for (int j=0; j<3; ++j) {
            double t = 0;
            for (int a=0; a<3; ++a) t += ext[4*j+a]*(world[i][a]-world[0][a]);
            p[j] = static_cast<float>(t);
            distances[i] += t*t;
        }
        distances[i] = std::sqrt(distances[i]);
        const double trace = r[0][0]+r[1][1]+r[2][2];
        const double q2[] = {1+trace, 1+2*r[0][0]-trace, 1+2*r[1][1]-trace, 1+2*r[2][2]-trace};
        const int best = static_cast<int>(std::max_element(q2,q2+4)-q2);
        const double divisor = 2*std::sqrt(q2[best]);
        double q[4]{};
        if (!best) {
            q[3] = divisor/4;
            for (int a=0; a<3; ++a) {
                int b=(a+1)%3, c=(a+2)%3;
                q[a] = (r[c][b]-r[b][c])/divisor;
            }
        } else {
            int a=best-1, b=(a+1)%3, c=(a+2)%3;
            q[a] = divisor/4;
            q[b] = (r[b][a]+r[a][b])/divisor;
            q[c] = (r[c][a]+r[a][c])/divisor;
            q[3] = (r[c][b]-r[b][c])/divisor;
        }
        for (int j=0; j<4; ++j) p[3+j]=static_cast<float>(q[3]<0 ? -q[j] : q[j]);
        if (!(k[i*9]>0 && k[i*9+4]>0)) throw std::runtime_error("Invalid focal length");
        p[7] = 2*std::atan(98.f/k[i*9+4]);
        p[8] = 2*std::atan(168.f/k[i*9]);
    }
    std::sort(distances,distances+6);
    for (int i=0; i<6; ++i)
        for (int j=0; j<3; ++j) pose[i*9+j] /= static_cast<float>(std::max(.1,distances[2]));
    for (int i=0; i<54; ++i)
        if (!std::isfinite(pose[i])) throw std::runtime_error("Invalid DA3 pose");
    return world;
}

// Scale of the least-squares similarity from metric to estimated centers.
// Horn's quaternion matrix gives the optimal proper-rotation correlation
// as its largest eigenvalue. Only this scalar is needed, not the rotation.
inline float modelScale(const Positions& metric, const float* predicted) {
    double x[3]{}, y[3]{}, m[3][3]{}, energy=0;
    for (int i=0; i<6; ++i)
        for (int j=0; j<3; ++j) {
            if (!std::isfinite(predicted[i*3+j])) throw std::runtime_error("Invalid predicted camera");
            x[j]+=metric[i][j]/6;
            y[j]+=predicted[i*3+j]/6.;
        }
    for (int i=0; i<6; ++i)
        for (int j=0; j<3; ++j) {
            const double d = metric[i][j]-x[j];
            energy+=d*d;
            for (int k=0; k<3; ++k) m[j][k]+=d*(predicted[i*3+k]-y[k]);
        }
    double a[4][4]{};
    a[3][3] = m[0][0]+m[1][1]+m[2][2];
    for (int j=0; j<3; ++j) {
        int k=(j+1)%3, l=(j+2)%3;
        a[j][3] = a[3][j] = m[k][l]-m[l][k];
        for (int t=0; t<3; ++t) a[j][t]=m[j][t]+m[t][j]-(j==t ? a[3][3] : 0.);
    }
    // Jacobi rotations for a small symmetric matrix.
    for (int sweep=0; sweep<12; ++sweep)
        for (int i=0; i<3; ++i)
            for (int j=i+1; j<4; ++j) {
                if (std::abs(a[i][j])<1e-14) continue;
                double angle=.5*std::atan2(2*a[i][j],a[j][j]-a[i][i]);
                double c=std::cos(angle), s=std::sin(angle);
                auto rotate=[&](double& u,double& v) {
                    const double first=c*u-s*v;
                    v=s*u+c*v;
                    u=first;
                };
                for (int k=0; k<4; ++k) rotate(a[i][k],a[j][k]);
                for (int k=0; k<4; ++k) rotate(a[k][i],a[k][j]);
            }
    const float scale=static_cast<float>(std::max({a[0][0],a[1][1],a[2][2],a[3][3]})/energy);
    if (!std::isfinite(scale) || scale<=0) throw std::runtime_error("Invalid DA3 pose scale");
    return scale;
}
} // namespace ndv::depth
