#include "nuscenes.h"
#include <windows.h>
#include <wincodec.h>
#include <wrl/client.h>
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace ndv::recording {
namespace {
using Microsoft::WRL::ComPtr;
constexpr int originalWidth=1600, originalHeight=900, intermediate=189;
constexpr int stride=width*3;

struct Apartment {
    HRESULT status=CoInitializeEx(nullptr,COINIT_MULTITHREADED);
    ~Apartment() { if (SUCCEEDED(status)) CoUninitialize(); }
};

// Both dimensions shrink by 21/100. Overlap lengths are exact integers
// in units of 1/21 source pixels. The separable sums fit in 32 bits.
struct Area {
    int begin, count;
    int weights[6]{};
    explicit Area(int output) {
        const int left=output*100, right=left+100;
        begin=left/21;
        count=(right+20)/21-begin;
        for (int i=0; i<count; ++i) {
            const int x=(begin+i)*21;
            weights[i]=std::min(right,x+21)-std::max(left,x);
        }
    }
};

void resize(const unsigned char* bgr,Image& rgb) {
    static const auto columns=[] {
        std::vector<Area> values;
        for (int x=0; x<width; ++x) values.emplace_back(x);
        return values;
    }();
    std::vector<unsigned char> reduced(intermediate*stride);
    int line[stride]{}, sums[stride];
    int last=-1;
    for (int y=0; y<intermediate; ++y) {
        Area rows(y);
        std::fill_n(sums,stride,0);
        for (int r=0; r<rows.count; ++r) {
            int row=rows.begin+r;
            if (row!=last) {
                last=row;
                auto src=bgr+row*originalWidth*3;
                for (int x=0; x<width; ++x) {
                    const auto& taps=columns[x];
                    int red=0, green=0, blue=0;
                    for (int i=0; i<taps.count; ++i) {
                        auto p=src+(taps.begin+i)*3;
                        auto w=taps.weights[i];
                        red+=w*p[2]; green+=w*p[1]; blue+=w*p[0];
                    }
                    line[3*x]=red; line[3*x+1]=green; line[3*x+2]=blue;
                }
            }
            for (int x=0; x<stride; ++x) sums[x]+=line[x]*rows.weights[r];
        }
        for (int x=0; x<stride; ++x)
            reduced[y*stride+x]=static_cast<unsigned char>((sums[x]+5000)/10000);
    }
    // Match the vertical cubic resize to a multiple of the 14-pixel patch size.
    for (int y=0; y<height; ++y) {
        double source=(y+.5)*intermediate/height-.5;
        int row=static_cast<int>(std::floor(source));
        double t=source-row, u=1-t;
        double weights[4]={-.75*t*u*u,1-t*t*(2.25-1.25*t),1-u*u*(2.25-1.25*u),-.75*u*t*t};
        const unsigned char* lines[4];
        int coeff[4];
        for (int j=0; j<4; ++j) {
            lines[j]=reduced.data()+std::clamp(row+j-1,0,intermediate-1)*stride;
            coeff[j]=static_cast<int>(std::lround(weights[j]*2048));
        }
        for (int x=0; x<stride; ++x) {
            int sum=1024;
            for (int j=0; j<4; ++j) sum+=coeff[j]*lines[j][x];
            rgb[y*stride+x]=static_cast<unsigned char>(std::clamp(sum>>11,0,255));
        }
    }
}
}

void readImage(const fs::path& path,Image& rgb) {
    auto check=[&](HRESULT status) {
        if (FAILED(status)) throw std::runtime_error("WIC cannot decode "+path.u8string()+
                                                     " (HRESULT "+std::to_string(status)+")");
    };
    Apartment apartment;
    check(apartment.status);
    ComPtr<IWICImagingFactory> factory;
    check(CoCreateInstance(CLSID_WICImagingFactory,nullptr,CLSCTX_INPROC_SERVER,IID_PPV_ARGS(&factory)));
    ComPtr<IWICBitmapDecoder> decoder;
    check(factory->CreateDecoderFromFilename(path.c_str(),nullptr,GENERIC_READ,WICDecodeMetadataCacheOnDemand,&decoder));
    ComPtr<IWICBitmapFrameDecode> frame;
    check(decoder->GetFrame(0,&frame));
    UINT w=0,h=0;
    check(frame->GetSize(&w,&h));
    if (w!=originalWidth || h!=originalHeight) throw std::runtime_error("Wrong image size: "+path.u8string());
    ComPtr<IWICBitmapSource> source;
    check(WICConvertBitmapSource(GUID_WICPixelFormat24bppBGR,frame.Get(),&source));
    std::vector<unsigned char> pixels(w*h*3);
    check(source->CopyPixels(nullptr,w*3,static_cast<UINT>(pixels.size()),pixels.data()));
    resize(pixels.data(),rgb);
}
} // namespace ndv::recording
