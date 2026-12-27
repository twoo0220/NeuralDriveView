#include "nuscenes.h"
#include <winrt/Windows.Data.Json.h>
#include <winrt/Windows.Foundation.Collections.h>
#include <algorithm>
#include <cmath>
#include <fstream>
#include <stdexcept>
#include <unordered_map>

namespace ndv::recording {
Transform Transform::inverse() const {
    Transform out;
    for (int r=0; r<3; ++r) {
        for (int c=0; c<3; ++c) {
            out.m[4*r+c]=m[4*c+r];
            out.m[4*r+3]-=m[4*c+r]*m[4*c+3];
        }
    }
    return out;
}
Transform Transform::operator*(const Transform& other) const {
    Transform out;
    for (int r=0; r<3; ++r) {
        for (int c=0; c<4; ++c) {
            double v=c==3 ? m[4*r+3] : 0.;
            for (int j=0; j<3; ++j) v+=m[4*r+j]*other.m[4*j+c];
            out.m[4*r+c]=v;
        }
    }
    return out;
}

void Batch::calibration(float* ext, float* intrinsics, LiveCamera* live) const {
    for (size_t i=0; i<cameras.size(); ++i) {
        const auto& view=cameras[i];
        auto local=worldFromEgo.inverse()*view.worldFromCamera;
        auto inverse=local.inverse();
        for (int j=0; j<12; ++j) {
            ext[i*16+j]=static_cast<float>(inverse.m[j]);
            live[i].pose[j]=static_cast<float>(local.m[j]);
        }
        for (int j=12; j<16; ++j) ext[i*16+j]=j==15 ? 1.f : 0.f;
        std::copy(view.k.begin(),view.k.end(),intrinsics+i*9);
        live[i].fx=view.k[0]; live[i].fy=view.k[4];
        live[i].cx=view.k[2]; live[i].cy=view.k[5];
        live[i].seconds=static_cast<float>(view.stamp-origin)*1e-6f;
    }
}
void Batch::toPrevious(const Batch& previous, LiveInput& frame) const {
    const auto gap=stamp()-previous.stamp();
    if (index<=previous.index || gap<=0 || gap>300000) return;
    auto relative=previous.worldFromEgo.inverse()*worldFromEgo;
    for (int r=0; r<3; ++r) relative.m[r*4+3]+=1.38*relative.m[r*4];
    relative.m[3]-=1.38;
    frame.previousIndex=previous.index;
    for (int j=0; j<12; ++j) frame.toPrevious[j]=static_cast<float>(relative.m[j]);
}
void Batch::projectRoad(const Batch& current, RoadFrame& road) const {
    for (size_t i=0; i<cameras.size(); ++i) {
        const auto& view=cameras[i];
        auto cameraFromEgo=view.worldFromCamera.inverse()*current.worldFromEgo;
        auto& dest=road.cameras[i];
        for (int r=0; r<3; ++r) {
            for (int j=0; j<3; ++j) {
                double v=0;
                // A point on today's z=0 plane maps through columns x, y, translation.
                for (int t=0; t<3; ++t) v+=view.k[r*3+t]*cameraFromEgo.m[t*4+(j==2 ? 3 : j)];
                dest.h[r*3+j]=static_cast<float>(v);
            }
        }
        dest.seconds=static_cast<float>(view.stamp-origin)*1e-6f;
    }
}

namespace {
using namespace winrt::Windows::Data::Json;
using winrt::to_string;
constexpr std::array<const wchar_t*,6> channels{L"CAM_FRONT_LEFT",L"CAM_FRONT",L"CAM_FRONT_RIGHT",
                                              L"CAM_BACK_LEFT",L"CAM_BACK",L"CAM_BACK_RIGHT"};

template<class F> void rows(const fs::path& root, const char* name, F consume) {
    auto path=root/"v1.0-mini"/(std::string(name)+".json");
    std::ifstream input(path,std::ios::binary);
    if (!input) throw std::runtime_error("Missing "+path.u8string());
    std::string text(std::istreambuf_iterator<char>{input},{});
    try {
        auto array=JsonArray::Parse(winrt::to_hstring(text));
        const auto count=array.Size();
        for (uint32_t i=0; i<count; ++i) consume(array.GetObjectAt(i));
    } catch (const winrt::hresult_error& ex) {
        throw std::runtime_error(path.u8string()+": "+to_string(ex.message()));
    } catch (const std::out_of_range&) {
        throw std::runtime_error("Broken metadata reference in "+path.u8string());
    }
}
Transform transform(const JsonObject& row) {
    auto q=row.GetNamedArray(L"rotation"), t=row.GetNamedArray(L"translation");
    if (q.Size()!=4 || t.Size()!=3) throw std::runtime_error("Invalid pose dimensions");
    double w=q.GetNumberAt(0), x=q.GetNumberAt(1), y=q.GetNumberAt(2), z=q.GetNumberAt(3);
    double norm=w*w+x*x+y*y+z*z;
    if (!(std::abs(norm-1)<1e-4)) throw std::runtime_error("Invalid pose quaternion");
    double s=2/norm;
    return {{1-s*(y*y+z*z),s*(x*y-z*w),s*(x*z+y*w),t.GetNumberAt(0),
             s*(x*y+z*w),1-s*(x*x+z*z),s*(y*z-x*w),t.GetNumberAt(1),
             s*(x*z-y*w),s*(y*z+x*w),1-s*(x*x+y*y),t.GetNumberAt(2)}};
}
struct Pose { Stamp stamp; Transform world; };
struct Rig { size_t channel; Transform ego; std::array<float,9> k; };
struct Row {
    Capture camera;
    Transform worldFromEgo;
    std::string token, prev, next;
    bool key;
};
struct Scene {
    std::string name;
    size_t keys;
    std::array<std::vector<Row>,6> streams;
};

Recording timeline(Scene& scene) {
    Stamp origin=INT64_MAX;
    for (auto& stream : scene.streams) {
        std::sort(stream.begin(),stream.end(),[](const Row& a,const Row& b){return a.camera.stamp<b.camera.stamp;});
        size_t count=0;
        for (size_t i=0; i<stream.size(); ++i) {
            auto& row=stream[i];
            count+=row.key;
            if (i && (row.prev!=stream[i-1].token || stream[i-1].next!=row.token ||
                      row.camera.stamp<=stream[i-1].camera.stamp))
                throw std::runtime_error("Broken camera sequence in "+scene.name);
        }
        if (stream.size()<2 || count!=scene.keys)
            throw std::runtime_error("Incomplete camera stream in "+scene.name);
        origin=std::min(origin,stream.front().camera.stamp);
    }
    Recording result;
    std::array<size_t,6> cursor{};
    auto& references=scene.streams[front];
    for (size_t i=0; i<references.size(); ++i) {
        const Stamp now=references[i].camera.stamp;
        Batch batch{};
        batch.index=static_cast<unsigned>(i+1);
        batch.origin=origin;
        batch.earliest=now;
        batch.worldFromEgo=references[i].worldFromEgo;
        bool ready=true;
        for (size_t c=0; c<cursor.size(); ++c) {
            auto& stream=scene.streams[c];
            auto& n=cursor[c];
            while (n<stream.size() && stream[n].camera.stamp<=now) ++n;
            if (!n) { ready=false; break; }
            const auto& view=stream[n-1].camera;
            batch.earliest=std::min(batch.earliest,view.stamp);
            batch.cameras[c]=view;
        }
        if (ready && now-batch.earliest<=150000) result.push_back(std::move(batch));
    }
    if (result.empty()) throw std::runtime_error("No synchronized camera input in "+scene.name);
    return result;
}
}

std::vector<std::string> names(const fs::path& root) {
    std::vector<std::string> result;
    rows(root,"scene",[&](const JsonObject& row){result.push_back(to_string(row.GetNamedString(L"name")));});
    std::sort(result.begin(),result.end());
    return result;
}

Catalog load(const fs::path& root, const std::vector<std::string>& selected) {
    std::unordered_map<std::string,Scene> scenes;
    rows(root,"scene",[&](const JsonObject& row){
        auto name=to_string(row.GetNamedString(L"name"));
        if (std::find(selected.begin(),selected.end(),name)==selected.end()) return;
        auto& scene=scenes[to_string(row.GetNamedString(L"token"))];
        scene.name=name;
        scene.keys=static_cast<size_t>(row.GetNamedNumber(L"nbr_samples"));
    });
    std::unordered_map<std::string,Scene*> samples;
    rows(root,"sample",[&](const JsonObject& row){
        auto it=scenes.find(to_string(row.GetNamedString(L"scene_token")));
        if (it!=scenes.end()) samples.emplace(to_string(row.GetNamedString(L"token")),&it->second);
    });
    std::unordered_map<std::string,size_t> sensors;
    rows(root,"sensor",[&](const JsonObject& row){
        auto channel=row.GetNamedString(L"channel");
        auto it=std::find(channels.begin(),channels.end(),channel);
        if (it!=channels.end()) sensors.emplace(to_string(row.GetNamedString(L"token")),it-channels.begin());
    });
    std::unordered_map<std::string,Rig> rigs;
    rows(root,"calibrated_sensor",[&](const JsonObject& row){
        auto it=sensors.find(to_string(row.GetNamedString(L"sensor_token")));
        if (it==sensors.end()) return;
        Rig rig{it->second,transform(row),{}};
        auto k=row.GetNamedArray(L"camera_intrinsic");
        for (uint32_t r=0; r<3; ++r) {
            auto line=k.GetArrayAt(r);
            for (uint32_t j=0; j<3; ++j) {
                auto& v=rig.k[r*3+j];
                v=static_cast<float>(line.GetNumberAt(j));
                if (r<2) v*=336.f/1600.f;
                if (r==1) v*=196.f/189.f;
            }
        }
        if (!(rig.k[0]>0 && rig.k[4]>0 && rig.k[6]==0 && rig.k[7]==0 && rig.k[8]==1))
            throw std::runtime_error("Invalid camera intrinsics");
        rigs.emplace(to_string(row.GetNamedString(L"token")),rig);
    });
    std::unordered_map<std::string,Pose> poses;
    rows(root,"ego_pose",[&](const JsonObject& row){
        poses.emplace(to_string(row.GetNamedString(L"token")),
                      Pose{static_cast<Stamp>(row.GetNamedNumber(L"timestamp")),transform(row)});
    });
    rows(root,"sample_data",[&](const JsonObject& row){
        auto sample=samples.find(to_string(row.GetNamedString(L"sample_token")));
        if (sample==samples.end()) return;
        auto sensor=rigs.find(to_string(row.GetNamedString(L"calibrated_sensor_token")));
        if (sensor==rigs.end()) return;
        auto& rig=sensor->second;
        const auto& pose=poses.at(to_string(row.GetNamedString(L"ego_pose_token")));
        if (pose.stamp!=row.GetNamedNumber(L"timestamp") ||
            row.GetNamedNumber(L"width")!=1600 || row.GetNamedNumber(L"height")!=900)
            throw std::runtime_error("Unexpected nuScenes image dimensions or pose time");
        fs::path file(row.GetNamedString(L"filename").c_str());
        if (file.has_root_path() || std::find(file.begin(),file.end(),fs::path(".."))!=file.end())
            throw std::runtime_error("Expected a relative nuScenes image path");
        sample->second->streams[rig.channel].push_back({
            {pose.stamp,root/file,pose.world*rig.ego,rig.k},pose.world,
            to_string(row.GetNamedString(L"token")),to_string(row.GetNamedString(L"prev")),
            to_string(row.GetNamedString(L"next")),row.GetNamedBoolean(L"is_key_frame")});
    });
    Catalog result;
    for (auto& entry:scenes) result.emplace(entry.second.name,timeline(entry.second));
    return result;
}
} // namespace ndv::recording
