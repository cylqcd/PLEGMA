set(yan_programs Zfac)
if(PLEGMA_SCATTERING_CONTRACTIONS)
  list(APPEND yan_programs
    jPP
    loop
    PJP
    test
    NJNpi_xcheck
    NpiScattering_Wilson
    NpiJNpi
  )
endif()

foreach(program IN LISTS yan_programs)
  cuda_add_executable(${program} EXCLUDE_FROM_ALL ${program}.cpp)
  target_link_libraries(${program} ${PLEGMA_LIBS})
endforeach()

cuda_add_executable(GluonLoops EXCLUDE_FROM_ALL GluonLoops.cu)
target_link_libraries(GluonLoops ${MPI_CXX_LIBRARIES} ${CUDA_cufft_LIBRARY} ${HDF5_C_LIBRARY_hdf5})
# Match the CUDA arithmetic flags used to validate the standalone calculation.
target_compile_options(GluonLoops PRIVATE
  "$<$<COMPILE_LANGUAGE:CUDA>:--ftz=false;--prec-div=true;--prec-sqrt=true>")
