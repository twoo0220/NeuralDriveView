#pragma once
#include <cuda_runtime_api.h>

namespace ndv::depth {
// Stable DLL interface shared by the native player and the Python adapter.
#ifdef NDV_DEPTH_EXPORTS
#define NDV_DEPTH_API extern "C" __declspec(dllexport)
#else
#define NDV_DEPTH_API extern "C"
#endif
NDV_DEPTH_API int ndv_depth_open(const wchar_t*,int,void**,char*,unsigned) noexcept;
NDV_DEPTH_API int ndv_depth_run(void*,const unsigned char*,const float*,const float*,float*,
                                cudaStream_t,float*,char*,unsigned) noexcept;
NDV_DEPTH_API void ndv_depth_close(void*) noexcept;
#undef NDV_DEPTH_API
} // namespace ndv::depth
