cmake_minimum_required(VERSION 3.16)
project(pdc_parallel_image_processing LANGUAGES CXX)

find_package(MPI REQUIRED COMPONENTS CXX)
find_package(OpenMP REQUIRED COMPONENTS CXX)

add_executable(pdc_image src/main.cpp src/image.cpp src/filters.cpp src/hybrid.cpp)
target_include_directories(pdc_image PRIVATE include)
target_compile_features(pdc_image PRIVATE cxx_std_17)
set_target_properties(pdc_image PROPERTIES CXX_EXTENSIONS OFF)
target_link_libraries(pdc_image PRIVATE MPI::MPI_CXX OpenMP::OpenMP_CXX)

if(MSVC)
    target_compile_options(pdc_image PRIVATE /W4)
else()
    target_compile_options(pdc_image PRIVATE -Wall -Wextra -Wpedantic)
endif()

include(CTest)
if(BUILD_TESTING)
    find_package(Python3 REQUIRED COMPONENTS Interpreter)
    add_test(NAME correctness COMMAND "${Python3_EXECUTABLE}"
        "${PROJECT_SOURCE_DIR}/tests/correctness.py" --exe "$<TARGET_FILE:pdc_image>"
        --launcher "${MPIEXEC_EXECUTABLE}" "--np-flag=${MPIEXEC_NUMPROC_FLAG}")
    set_tests_properties(correctness PROPERTIES TIMEOUT 180)
endif()
