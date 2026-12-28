# The generated development defaults travel only with the build directory.
# A user-edited ndv.json beside the executable takes precedence.
set(demo_base "${CMAKE_CURRENT_BINARY_DIR}")
if(CMAKE_CONFIGURATION_TYPES)
    string(APPEND demo_base "/config")
endif()
file(RELATIVE_PATH demo_data "${demo_base}" "${CMAKE_CURRENT_SOURCE_DIR}/data/nuscenes")
file(RELATIVE_PATH demo_engine "${demo_base}" "${depth_dir}/da3-small.engine")
file(RELATIVE_PATH demo_sdk "${demo_base}" "${TENSORRT_ROOT}")
file(GENERATE OUTPUT "$<TARGET_FILE_DIR:ndv_demo>/ndv.build.json" CONTENT
"{
  \"dataRoot\": \"${demo_data}\",
  \"engine\": \"${demo_engine}\",
  \"tensorRT\": \"${demo_sdk}/bin/nvinfer_10.dll\"
}
")

# Default install contains only project files. Keep the local machine's
# engine, third-party runtime files and camera data in opt-in components.
install(PROGRAMS "$<TARGET_FILE:ndv_demo>" "$<TARGET_FILE:ndv_depth_trt>" DESTINATION .)
install(FILES LICENSE packaging/README.ko.md DESTINATION .)
install(CODE "
    if(NOT EXISTS \"\${CMAKE_INSTALL_PREFIX}/ndv.json\")
        file(INSTALL DESTINATION \"\${CMAKE_INSTALL_PREFIX}\" TYPE FILE
            FILES \"${CMAKE_CURRENT_SOURCE_DIR}/packaging/ndv.json\")
    endif()
")
install(FILES "${depth_dir}/da3-small.engine" DESTINATION models
        COMPONENT LocalRuntime EXCLUDE_FROM_ALL)
install(FILES "${depth_dir}/da3-small-fp16.engine" DESTINATION models
        COMPONENT LocalFP16 EXCLUDE_FROM_ALL)
install(FILES "${TENSORRT_ROOT}/bin/nvinfer_10.dll"
              "${CUDAToolkit_BIN_DIR}/cudart64_${CUDAToolkit_VERSION_MAJOR}.dll"
        DESTINATION . COMPONENT LocalRuntime EXCLUDE_FROM_ALL)

set(demo_dataset "${CMAKE_CURRENT_SOURCE_DIR}/data/nuscenes" CACHE PATH "Local nuScenes mini dataset")
foreach(table scene sample sensor calibrated_sensor ego_pose sample_data)
    install(FILES "${demo_dataset}/v1.0-mini/${table}.json" DESTINATION data/nuscenes/v1.0-mini
            COMPONENT LocalData EXCLUDE_FROM_ALL)
endforeach()
foreach(segment samples sweeps)
    foreach(camera CAM_FRONT CAM_FRONT_LEFT CAM_FRONT_RIGHT CAM_BACK CAM_BACK_LEFT CAM_BACK_RIGHT)
        install(DIRECTORY "${demo_dataset}/${segment}/${camera}" DESTINATION "data/nuscenes/${segment}"
                COMPONENT LocalData EXCLUDE_FROM_ALL FILES_MATCHING PATTERN "*.jpg")
    endforeach()
endforeach()
