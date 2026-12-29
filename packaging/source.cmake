# Run from the source root. Use an explicit list so an SDK, a local config
# or a private experiment cannot be picked up by recursive directory scans.
cmake_minimum_required(VERSION 3.20)
get_filename_component(root "${CMAKE_CURRENT_LIST_DIR}/.." ABSOLUTE)
if(NOT CMAKE_CURRENT_SOURCE_DIR STREQUAL root)
    message(FATAL_ERROR "Run cmake -P packaging/source.cmake from the NeuralDriveView source root")
endif()

set(files)
function(include_files directory)
    foreach(name IN LISTS ARGN)
        set(path "${directory}${name}")
        file(REAL_PATH "${path}" resolved)
        if(NOT EXISTS "${path}" OR IS_DIRECTORY "${path}" OR NOT resolved STREQUAL "${root}/${path}")
            message(FATAL_ERROR "Missing or redirected release file: ${path}")
        endif()
        list(APPEND files "${path}")
    endforeach()
    set(files "${files}" PARENT_SCOPE)
endfunction()

include_files(""
    .gitignore CMakeLists.txt LICENSE README.md)
include_files("examples/"
    __init__.py dense_view.py depth_metric.py inpaint.py)
include_files("native/"
    app.cpp app.h camera_image.cpp cloud.cpp cloud.frag cloud.h cloud.vert demo.cpp demo.h
    demo_options.cpp demo_paths.cpp demo_playback.cpp demo_python.cpp demo_session.cpp
    demo_session.h demo_trt.cpp depth_api.h depth_backend.h depth_entry.cu depth_geometry.h
    depth_torch.cpp depth_trt.cpp display.cpp display.h drive.cpp drive.h drive_pacer.h
    gaussian.frag gaussian.h gaussian.vert gaussian_renderer.cpp gaussian_renderer.h
    gaussian_scene.cpp interop.cpp interop.h live.cpp live.h live_background.cuh live_buffers.cuh
    live_cuda.cu live_cuda.h live_cuda_common.cuh live_entry.cpp live_exchange.cpp live_exchange.h
    live_gaussian.cuh live_generate.cu live_ground_fill.cuh live_handoff.cuh live_input.h
    live_motion.cuh live_order.cu live_overlap.cuh live_road.cuh live_stability.cuh
    live_surface.cuh live_temporal.cuh live_transition.h live_visibility.cuh main.cpp nuscenes.cpp
    nuscenes.h offscreen.cpp offscreen.frag offscreen.h offscreen.vert orbit.frag orbit.h
    orbit.vert raster.h scene_pass.cpp scene_pass.h snapshot.h transition.cpp transition.frag
    transition.h transition.vert upload.h vehicle.cpp vehicle.frag vehicle.h vehicle.vert
    vehicle_shadow.glsl window.cpp window.h)
include_files("native/tests/"
    demo_paths.cmake demo_pipeline.cmake demo_playback.cpp demo_session.cpp depth_geometry.cpp
    gaussian_layout.cpp gaussian_reference.cpp gaussian_reference.h interop_pattern.cu
    interop_test.cpp live_display.cpp live_geometry.cpp nuscenes.cpp)
include_files("neuraldrive/"
    __init__.py cuda.py dataset.py depth.py depth_input.py gaussian.py geometry.py ground.py
    live_ground.py live_source.py multiview.py native_depth.py pipeline.py reconstruction.py
    refinement.py renderer.py small.py stream.py temporal.py vehicle.py video.py)
include_files("packaging/"
    README.ko.md demo.cmake ndv.json source.cmake)
include_files("tests/"
    test_depth_input.py test_depth_stream.py test_drive.py test_gaussian.py test_ground.py
    test_live.py test_multiview.py test_refinement.py test_stream.py test_temporal.py)
include_files("tools/"
    __init__.py depth_input.py drive.py export_da3.py live.py)

set(out "build/release")
set(name "NeuralDriveView-source.zip")
file(MAKE_DIRECTORY "${out}")
file(ARCHIVE_CREATE OUTPUT "${out}/${name}" PATHS ${files} FORMAT zip)
file(SHA256 "${out}/${name}" digest)
file(WRITE "${out}/${name}.sha256" "${digest}  ${name}\n")
list(LENGTH files count)
message(STATUS "${out}/${name} (${count} files, SHA256 ${digest})")
