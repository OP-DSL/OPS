# Look for dependancies 

# OpenMP
include(OPS_OMP)
# HDF5
set(HDF5_PREFER_PARALLEL true)
find_package(HDF5 QUIET COMPONENTS C HL)
if(NOT HDF5_FOUND)
  message(WARNING "HDF5 support NOT FOUND. The HDF5 IO routines won't work! Please use -DHDF5_ROOT to specify the path!")
endif()
# Python 
find_package(Python3 REQUIRED)
if(NOT Python3_FOUND)
  message(FATAL_ERROR "Python3 support NOT FOUND! The Python translator needs Python3! Please use -DPython3_EXECUTABLE to specify the path.")
endif()
# CUDA Support
# Set the NUMBER of GPU to 1 in any case
# CUDA and HIP will look if more are available
set(GPU_NUMBER 1)
if(OPS_CUDA)
  include(OPS_CUDA)
endif()
# HIP Support
if(OPS_HIP)
  include(OPS_HIP)
endif()
# SYCL (only for Intel)
if(CMAKE_CXX_COMPILER_ID MATCHES "Intel")
  find_package(IntelSYCL QUIET)
endif()
# MPI
include(OPS_MPI)
# NCCL for the MPI+CUDA tridiagonal solver wrapper
if(USE_NCCL)
  find_package(NCCL)
  if(NOT NCCL_FOUND)
    message(WARNING "NCCL NOT FOUND! The tridiagonal library wrapper will be compiled without NCCL")
  endif()
endif()
