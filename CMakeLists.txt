# Copyright (c) 2026 Anirudh Bharadwaj. All rights reserved.
# SPDX-License-Identifier: LicenseRef-Proprietary

cmake_minimum_required(VERSION 3.20)
project(drone3d_native LANGUAGES CXX)
find_package(Python REQUIRED COMPONENTS Interpreter Development.Module)
execute_process(COMMAND "${Python_EXECUTABLE}" -m pybind11 --cmakedir
    OUTPUT_VARIABLE pybind11_DIR OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
find_package(pybind11 CONFIG REQUIRED)
pybind11_add_module(_native NO_EXTRAS native/kernels.cpp)
target_compile_features(_native PRIVATE cxx_std_20)
if(MINGW)
    target_link_options(_native PRIVATE -static)
endif()
install(TARGETS _native LIBRARY DESTINATION drone3d RUNTIME DESTINATION drone3d)
