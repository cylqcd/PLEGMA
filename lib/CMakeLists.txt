set (PLEGMA_OBJS 
  PLEGMA_Correlator.cu
  PLEGMA.cu
  PLEGMA_Propagator.cu
  PLEGMA_Vector.cu
  PLEGMA_Gauge.cu
  PLEGMA_GaugeU1.cu
  PLEGMA_Field.cu
  PLEGMA_Su3field.cu
  PLEGMA_Random.cu
  PLEGMA_prop_quda_offset.cu
  kernels/PLEGMA_baryons_NtoN_OS.cu
  kernels/PLEGMA_threep_local.cu
  kernels/PLEGMA_threep_noe.cu
  kernels/PLEGMA_mesons_noe.cu
  kernels/PLEGMA_mesons_noe_SIB.cu
  kernels/PLEGMA_mesons_noe_LIBE.cu
  kernels/PLEGMA_threep_oneD.cu
)
if(PLEGMA_NUCLEON_3PF_FIX_SINK OR PLEGMA_THREEP_THREED)
  list(APPEND PLEGMA_OBJS kernels/PLEGMA_baryons_NtoN.cu)
endif()
if(PLEGMA_NUCLEON_3PF_FIX_SINK)
  list(APPEND PLEGMA_OBJS kernels/PLEGMA_seqSourceNucleon.cu)
endif()

if(PLEGMA_THREEP_THREED)
  LIST(APPEND PLEGMA_OBJS
  kernels/PLEGMA_threep_twoD.cu
    kernels/PLEGMA_threep_threeD_part1.cu
    kernels/PLEGMA_threep_threeD_part2.cu
    kernels/PLEGMA_threep_threeD_part3.cu
    kernels/PLEGMA_threep_threeD_part4.cu
  )
endif()

LIST(APPEND PLEGMA_OBJS
  kernels/PLEGMA_threep_wilsonLine.cu
  kernels/PLEGMA_threep_staple.cu
  kernels/PLEGMA_threep_qgq.cu	
  PLEGMA_QLoops.cu
  PLEGMA_FT.cu
  PLEGMA_BLAS.cu
  PLEGMA_Fmunu.cu
)
if(PLEGMA_UDSC_BARYONS)
  LIST(APPEND PLEGMA_OBJS
    kernels/PLEGMA_baryons_udsc.cu
    kernels/PLEGMA_baryons_udsc_arrays.cu
    #    kernels/PLEGMA_heavy_light_tetraquarks.cu
    #kernels/PLEGMA_heavy_light_tetraquarks_stochastic.cu
    #kernels/PLEGMA_heavy_light_tetraquarks_open_contractions.cu
    #kernels/PLEGMA_heavy_light_tetraquarks_arrays.cu
    #kernels/PLEGMA_heavy_light_tetraquarks_arrays_stoch.cu
    #kernels/PLEGMA_bcud_tetraquarks.cu
    #kernels/PLEGMA_bcud_tetraquarks_stochastic.cu
    #kernels/PLEGMA_bcud_tetraquarks_arrays.cu
    #kernels/PLEGMA_bcud_tetraquarks_arrays_stoch.cu
  )
endif()
if(PLEGMA_SCATTERING_CONTRACTIONS)
  LIST(APPEND PLEGMA_OBJS
    PLEGMA_ScattCorrelator.cu
    kernels/PLEGMA_scattreductionsT.cu
    kernels/PLEGMA_scattreductionsV.cu
  )
endif()
    

if(PLEGMA_LIGHT_BARYONS)
  LIST(APPEND PLEGMA_OBJS
    kernels/PLEGMA_baryons_NtoR.cu
    kernels/PLEGMA_baryons_RtoN.cu
    kernels/PLEGMA_baryons_RtoR.cu
  )
endif()

if(PLEGMA_BUILD_DELTA)
  list(APPEND PLEGMA_OBJS
    kernels/PLEGMA_seqSourceNucleonDelta.cu
    kernels/PLEGMA_seqSourceNucleonDeltaSource.cu)
  if(PLEGMA_LIGHT_BARYONS)
    list(APPEND PLEGMA_OBJS kernels/PLEGMA_baryons_deltas.cu)
  endif()
else()
  # Only these two translation units need to know about the disabled channels.
  set_property(SOURCE PLEGMA_Vector.cu PLEGMA_Correlator.cu
               APPEND PROPERTY COMPILE_DEFINITIONS PLEGMA_DISABLE_DELTA)
endif()

# --- Wilson flow for fermions (adjointFermionFlow_QUDA: experimental, not validated) ---
LIST(APPEND PLEGMA_OBJS QUDA_wilson_flow.cu)

# --- Higher-order covariant derivative contractions ---
# Contracts up to 6th order using 5 directions (X, Y, Z, T+, T-).
# Covers both connected (nucleon 3pt) and disconnected (quark loop) diagrams.
# Also includes fast device-side QLoops accumulator (avoids repeated D2H transfers).
option(PLEGMA_HIGHER_DERIV "Build higher-order covariant derivative contractions" OFF)
if(PLEGMA_HIGHER_DERIV)
  LIST(APPEND PLEGMA_OBJS
    PLEGMA_fiveD.cu
    PLEGMA_fiveD_QLoops.cu
    kernels/PLEGMA_oneD.cu
    kernels/contractG5_fast.cu
  )
endif()

## split source into cu and cpp files
FOREACH(item ${PLEGMA_OBJS})
  STRING(REGEX MATCH ".+\\.cu$" item_match ${item})
  IF(item_match)
    LIST(APPEND QUDA_CU_OBJS ${item})
  ENDIF(item_match)
ENDFOREACH(item ${PLEGMA_OBJS})

LIST(REMOVE_ITEM PLEGMA_OBJS ${QUDA_CU_OBJS})

# QUDA_CU_OBJS shoudl contain all cuda files now
# PLEGMA_OBJS all c, cpp, fortran sources

# include_directories
include_directories(${QUDA_HOME}/lib/)
include_directories(${QUDA_HOME}/_deps/eigen-src/)
include_directories(${QUDA_SRC}/include/targets/cuda/)
#PLEGMA: 
include_directories(code_pieces)
include_directories(SYSTEM ${PLEGMA_GSLHOME}/include)
include_directories(SYSTEM ${PLEGMA_HDF5HOME}/include)

include_directories(SYSTEM ${PLEGMA_HDF5HOME}/src)
include_directories(SYSTEM ${PLEGMA_LIMEHOME}/include)
if(PLEGMA_ARPACK)
  include_directories(SYSTEM ${PLEGMA_ARPACKHOME}/PARPACK/SRC/MPI)
  include_directories(SYSTEM ${PLEGMA_ARPACKHOME}/PARPACK/UTIL/MPI)
  include_directories(SYSTEM ${PLEGMA_ARPACKHOME}/SRC)
  include_directories(SYSTEM ${PLEGMA_ARPACKHOME}/UTIL)
endif(PLEGMA_ARPACK)
#PLEGMA: 

set(PLEGMA_LIB ${QUDA_CU_OBJS})

# generate a cmake object library for all cpp files first
if(PLEGMA_OBJS)
  add_library(PLEGMA_cpp OBJECT ${PLEGMA_OBJS})

  # add some definitions that cause issues with cmake 3.7 and nvcc only to cpp files 
  target_compile_definitions(PLEGMA_cpp PUBLIC -DQUDA_HASH="${HASH}")
  if(PLEGMA_BUILD_SHAREDLIB)
    set_target_properties(PLEGMA_cpp PROPERTIES POSITION_INDEPENDENT_CODE TRUE)
  endif()

  LIST(APPEND PLEGMA_LIB $<TARGET_OBJECTS:PLEGMA_cpp>)

endif()

# make one library
if(PLEGMA_BUILD_SHAREDLIB)
    cuda_add_library(PLEGMA SHARED ${PLEGMA_LIB})
else()
  cuda_add_library(PLEGMA STATIC ${PLEGMA_LIB})
endif()
target_include_directories(PLEGMA PUBLIC $<BUILD_INTERFACE:${CMAKE_BINARY_DIR}/include>
  $<INSTALL_INTERFACE:include>)


LIST(APPEND PLEGMA ${PLEGMA_GSL_LIB})
LIST(APPEND PLEGMA ${PLEGMA_HDF5_LIB})
LIST(APPEND PLEGMA ${PLEGMA_LIME_LIB})
if(PLEGMA_ARPACK)
  LIST(APPEND PLEGMA ${PLEGMA_PARPACK_LIB})
  LIST(APPEND PLEGMA ${PLEGMA_ARPACK_LIB})
endif(PLEGMA_ARPACK)

if(PLEGMA_OPENBLAS)
  LIST(APPEND PLEGMA ${PLEGMA_OPENBLAS_GOMP})
  LIST(APPEND PLEGMA ${PLEGMA_OPENBLAS_LIB})
endif(PLEGMA_OPENBLAS)
  
if(PLEGMA_MKL)
  LIST(APPEND PLEGMA ${PLEGMA_MKL_LIB_IOMP5})
  LIST(APPEND PLEGMA ${PLEGMA_MKL_LIB_GFORTRAN})
  LIST(APPEND PLEGMA ${PLEGMA_MKL_LIB_LP64})
  LIST(APPEND PLEGMA ${PLEGMA_MKL_LIB_THREAD})
  LIST(APPEND PLEGMA ${PLEGMA_MKL_LIB_CORE})
endif(PLEGMA_MKL)



# add dependencies for linking
# if CUDA_cuda_LIBRARY (driver api) is not found look for stubs
FIND_LIBRARY(CUDA_cuda_LIBRARY cuda HINTS ${CUDA_TOOLKIT_ROOT_DIR}/lib/ ${CUDA_TOOLKIT_ROOT_DIR}/lib/stubs)

target_link_libraries(PLEGMA ${CMAKE_THREAD_LIBS_INIT} ${QUDA_LIB} ${QUDA_LIBS} ${CUDA_cuda_LIBRARY})
if(TARGET BoostPP)
  add_dependencies(PLEGMA BoostPP)
endif()

if(QUDA_QMP)
  target_link_libraries(PLEGMA ${QMP_LIB} ${MPI_CXX_LIBRARIES})
endif()

if(QUDA_MPI)
  target_link_libraries(PLEGMA ${MPI_CXX_LIBRARIES})
endif()

if(QUDA_MAGMA)
  target_link_libraries(PLEGMA ${MAGMA})
endif()

if(QUDA_ARPACK)
  target_link_libraries(PLEGMA ${PARPACK_OR_ARPACK})
endif()

# malloc.cpp uses both the driver and runtime api
# So we need to find the CUDA_cuda_LIBRARY (driver api) or the stub version
find_library(CUDA_cuda_LIBRARY cuda HINTS ${CUDA_TOOLKIT_ROOT_DIR}/lib/ ${CUDA_TOOLKIT_ROOT_DIR}/lib/stubs)
target_link_libraries(PLEGMA ${CUDA_cuda_LIBRARY})

# until we define an install step copy the include directory to the build directory
ADD_CUSTOM_COMMAND(TARGET PLEGMA POST_BUILD COMMAND ${CMAKE_COMMAND} -E copy_directory ${CMAKE_SOURCE_DIR}/include ${CMAKE_BINARY_DIR}/include)
# some hackery to prevent having old shared / static builds of quda messing with the current build
ADD_CUSTOM_COMMAND(TARGET PLEGMA PRE_LINK COMMAND ${CMAKE_COMMAND} -E remove ${CMAKE_CURRENT_BINARY_DIR}/libPLEGMA.a ${CMAKE_CURRENT_BINARY_DIR}/libPLEGMA.so)

install(TARGETS PLEGMA EXPORT PLEGMATargets
        LIBRARY DESTINATION lib
        ARCHIVE DESTINATION lib
        INCLUDES DESTINATION include)

install(DIRECTORY ${CMAKE_SOURCE_DIR}/include/ DESTINATION include)
include(CMakePackageConfigHelpers)
write_basic_package_version_file( 
  "${CMAKE_CURRENT_BINARY_DIR}/qudaConfigVersion.cmake" 
  VERSION ${QUDA_VERSION}
  COMPATIBILITY AnyNewerVersion
)

export(EXPORT PLEGMATargets FILE "${CMAKE_CURRENT_BINARY_DIR}/PLEGMATargets.cmake" NAMESPACE quda::)
set(ConfigPackageLocation lib/cmake/quda/)
install(EXPORT PLEGMATargets NAMESPACE quda:: DESTINATION ${ConfigPackageLocation})


add_custom_target(gen ${PYTHON_EXECUTABLE} ${PLEGMA_QUDA_HOME}/lib/generate/gen.py
  WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
  COMMENT "Generating dslash_core files" )

add_custom_target(mpi_nvtx ${PYTHON_EXECUTABLE} ${PLEGMA_QUDA_HOME}/lib/generate/wrap.py -g -o ${PLEGMA_QUDA_HOME}/lib/nvtx_pmpi.c ${PLEGMA_QUDA_HOME}/lib/generate/nvtx.w
  WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
  COMMENT "Generating mpi_nvtx wrapper" )
