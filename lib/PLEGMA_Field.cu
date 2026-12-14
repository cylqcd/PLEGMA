#include <target_device.h>
#include <PLEGMA_Field.h> 
#include <PLEGMA_Thrust.h>
#include <PLEGMA_field_utils.cuh>
#include <PLEGMA_shifts.cuh>
#include <PLEGMA_Random.h>
#include <vector>
#include <algorithm>
#include <cstring>
#include <cstdlib>
#include <time.h>
#include <mpi.h>
#include <PLEGMA_BLAS.h>
#include <PLEGMA_utils.h>
#include <PLEGMA_FT.cuh>
#include <utils/PLEGMA_auxiliary.h>
#include <io/PLEGMA_lime.h>
#include <comm_quda.h>
#include <communicator_quda.h>
#include <malloc_quda.h>
#include <quda_api.h>
#include <device.h>
using namespace plegma;

namespace {
bool plegma_rdma_enabled()
{
  const char *env = std::getenv("PLEGMA_ENABLE_RDMA");
  if (env) return std::strcmp(env, "1") == 0;
  return comm_gdr_enabled();
}
}

#define DEVICE_MEMORY_REPORT
#define CMPLX_FLOAT std::complex<Float>
#define PLEGMA_DBG_PRINTF(...)               \
  do {                                       \
    if (HGC_verbosity >= 3) {                \
      fprintf(stderr, __VA_ARGS__);          \
      fflush(stderr);                        \
    }                                        \
  } while (0)

//--------------------------//
// class PLEGMA_Field //
//--------------------------//

// This is is a class which allocates memory on either
// the device, or host, or both for the structures:
// Field: one complex number per spacetime point.
// Gauge: one SU(3) link variable per spacetime point X spacetime dimension.
// Vector: 12 complex numbers (3colour x 4spin) per spacetime point.
// Vector3D: as above, but only defined on a single timeslice.
// Propagator: 12x12 complex matrix per sink position 
// (usually a whole spacetime volume.)
// Propagtor3D: as above, but with sinks only at one timeslice.

//: computes the size of fields and alloc mem on both sides
template<typename Float>
void PLEGMA_Field<Float>::
initialize(ALLOCATION_FLAG alloc_flag, int field_l, size_t vol_l) {
  if(HGC_init_PLEGMA_flag == false) 
    PLEGMA_error("You must initialize init_PLEGMA first");

  field_length = field_l;
  total_length = vol_l;
  site_shape = {field_l};

  ghost_length = 0;
  single_ghost_length = 0;
  ghost_corner_length = 0;
  single_corner_length = 0;
  ghost_vertex_length = 0;
  
  if(ghost_flag>NO_GHOSTS) {
    assert(vol_l==HGC_localVolume || vol_l==HGC_localVolume3D);

    if(vol_l==HGC_localVolume) {
      for(int i = 0 ; i < N_DIMS ; i++){
        if(ghost_flag >= FIRST_SIDE){ 
	  ghost_length += 2*HGC_surface3D[i];
	  single_ghost_length += 2*HGC_surface3D[i];
	}
	if(ghost_flag >= SECOND_SIDE) ghost_length += 2*HGC_surface3D[i];
        if(ghost_flag >= THIRD_SIDE) ghost_length += 2*HGC_surface3D[i];
        for(int j = i+1; j < N_DIMS; j++){
          if(ghost_flag >= FIRST_CORNER){
	    ghost_corner_length += 4*HGC_surface2D[OFF2(i,j)];
	    single_corner_length += 4*HGC_surface2D[OFF2(i,j)];
	  }
	  if(ghost_flag >= SECOND_CORNER) ghost_corner_length += 8*HGC_surface2D[OFF2(i,j)];
	  for(int k = j+1; k < N_DIMS; k++){
            if(ghost_flag >= FIRST_VERTEX) ghost_vertex_length += 8*HGC_surface1D[OFF3(i,j,k)];
      	  }
	}
      }
      if(ghost_flag >= FIRST_SIDE) assert(ghost_length == (ghost_flag >= THIRD_SIDE ? 3 : ghost_flag >= SECOND_SIDE ? 2 : 1)*HGC_sideGhostVolume);
      if(ghost_flag >= FIRST_CORNER) assert(ghost_corner_length == (ghost_flag >= SECOND_CORNER ? 3 : 1)*HGC_cornerGhostVolume);
      if(ghost_flag >= FIRST_VERTEX) assert(ghost_vertex_length == HGC_vertexGhostVolume);
  } else if(vol_l==HGC_localVolume3D) {
      for(int i = 0 ; i < N_DIMS-1 ; i++){
	if(ghost_flag >= FIRST_SIDE) {
          ghost_length += 2*HGC_surface3D[i]/HGC_localL[DIM_T];
          single_ghost_length += 2*HGC_surface3D[i]/HGC_localL[DIM_T];
        }
        if(ghost_flag >= SECOND_SIDE) ghost_length += 2*HGC_surface3D[i]/HGC_localL[DIM_T];
        if(ghost_flag >= THIRD_SIDE) ghost_length += 2*HGC_surface3D[i]/HGC_localL[DIM_T];
	for(int j = i+1; j < N_DIMS-1; j++){
	  if(ghost_flag >= FIRST_CORNER){
            ghost_corner_length += 4*HGC_surface2D[OFF2(i,j)]/HGC_localL[DIM_T];
            single_corner_length += 4*HGC_surface2D[OFF2(i,j)]/HGC_localL[DIM_T];
          }
          if(ghost_flag >= SECOND_CORNER) ghost_corner_length += 8*HGC_surface2D[OFF2(i,j)]/HGC_localL[DIM_T];
	  for(int k = j+1; k < N_DIMS-1; k++){
	    if(ghost_flag >= FIRST_VERTEX) ghost_vertex_length += 8*HGC_surface1D[OFF3(i,j,k)]/HGC_localL[DIM_T];
	  }	
	}
      }
      if(ghost_flag >= FIRST_SIDE) assert(ghost_length == (ghost_flag >= THIRD_SIDE ? 3 : ghost_flag >= SECOND_SIDE ? 2 : 1)*HGC_sideGhostVolume3D);
      if(ghost_flag >= FIRST_CORNER) assert(ghost_corner_length == (ghost_flag >= SECOND_CORNER ? 3 : 1)*HGC_cornerGhostVolume3D);
      if(ghost_flag >= FIRST_VERTEX) assert(ghost_vertex_length == HGC_vertexGhostVolume3D);
   }
  }
  
  if( alloc_flag == BOTH ){
    create_host();
    create_device();
  }
  else if (alloc_flag == HOST){
    create_host();
  }
  else if (alloc_flag == DEVICE){
    create_device();
  }
  else if (alloc_flag == NONE){
  }
  else{
    PLEGMA_error("Error not supported %d\n",alloc_flag);
  }
}

template<typename Float>
PLEGMA_Field<Float>::PLEGMA_Field(ALLOCATION_FLAG alloc_flag, int site_size, size_t localVol, GHOST_FLAG ghost_flag, bool isPinnedHost, bool checkErr):
  h_elem(NULL), d_elem(NULL), d_ext_ghost(NULL), h_ext_ghost_r(NULL), h_ext_ghost_s(NULL),
  h_ext_ghost_corner_r(NULL), h_ext_ghost_corner_s(NULL),
  h_ext_ghost_vertex_r(NULL), h_ext_ghost_vertex_s(NULL), randstate_ptr(NULL), 
  ghost_flag(ghost_flag), allocation(alloc_flag),isPinnedHost(isPinnedHost), isAllocHost(false), isAllocDevice(false), checkErr(checkErr), field_type(CUSTOM)
{
  initialize(alloc_flag, site_size, localVol);
  field_name = "PLEGMA_CUSTOM";
}

template<typename Float>
PLEGMA_Field<Float>::PLEGMA_Field(ALLOCATION_FLAG alloc_flag, CLASS_ENUM classT, GHOST_FLAG ghost_flag, bool isPinnedHost, bool checkErr):
  h_elem(NULL), d_elem(NULL), d_ext_ghost(NULL), h_ext_ghost_r(NULL), h_ext_ghost_s(NULL),
  h_ext_ghost_corner_r(NULL), h_ext_ghost_corner_s(NULL),
  h_ext_ghost_vertex_r(NULL), h_ext_ghost_vertex_s(NULL), randstate_ptr(NULL), 
  ghost_flag(ghost_flag), allocation(alloc_flag),isPinnedHost(isPinnedHost), isAllocHost(false), isAllocDevice(false), checkErr(checkErr), field_type(classT)
{
  if(HGC_init_PLEGMA_flag == false) 
    PLEGMA_error("You must initialize init_PLEGMA first");
  
  switch(classT){
  case SCALAR:
    initialize(alloc_flag, 1, HGC_localVolume);
    field_name = "PLEGMA_SCALAR";
    setSiteShape({});
    break;
  case SU3FIELD:
    initialize(alloc_flag, N_COLS * N_COLS, HGC_localVolume);
    field_name = "PLEGMA_SU3FIELD";
    setSiteShape({N_COLS, N_COLS});
    break;
  case GAUGE:
    initialize(alloc_flag, N_DIMS * N_COLS * N_COLS, HGC_localVolume);
    field_name = "PLEGMA_GAUGE";
    setSiteShape({N_DIMS, N_COLS, N_COLS});
    break;    
  case GAUGE3D:
    initialize(alloc_flag, N_DIMS * N_COLS * N_COLS, HGC_localVolume3D);
    field_name = "PLEGMA_GAUGE3D";
    setSiteShape({N_DIMS, N_COLS, N_COLS});
    break;
  case GAUGEU1:
    initialize(alloc_flag, N_DIMS, HGC_localVolume);
    field_name = "PLEGMA_GAUGEU1";
    setSiteShape({N_DIMS});
    break;    
  case VECTOR:
    initialize(alloc_flag, N_SPINS * N_COLS, HGC_localVolume);
    field_name = "PLEGMA_VECTOR";
    setSiteShape({N_SPINS, N_COLS});
    break;
  case VECTOR3D:
    initialize(alloc_flag, N_SPINS * N_COLS, HGC_localVolume3D);
    field_name = "PLEGMA_VECTOR3D";
    setSiteShape({N_SPINS, N_COLS});
    break;
  case PROPAGATOR:
    initialize(alloc_flag, N_SPINS * N_COLS * N_SPINS * N_COLS, HGC_localVolume);
    field_name = "PLEGMA_PROPAGATOR";
    setSiteShape({N_SPINS, N_SPINS, N_COLS, N_COLS});
    break;
  case PROPAGATOR3D:
    initialize(alloc_flag, N_SPINS * N_COLS * N_SPINS * N_COLS, HGC_localVolume3D);
    field_name = "PLEGMA_PROPAGATOR3D";
    setSiteShape({N_SPINS, N_SPINS, N_COLS, N_COLS});
    break;
  case QLOOPS:
    initialize(alloc_flag, N_SPINS * N_SPINS, HGC_localVolume);
    field_name = "PLEGMA_QLOOPS";
    setSiteShape({N_SPINS, N_SPINS});
    break;
  case FMUNU:
    initialize(alloc_flag, ((N_SPINS * (N_SPINS-1))/2) * N_COLS * N_COLS, HGC_localVolume);
    field_name = "PLEGMA_FMUNU";
    setSiteShape({((N_SPINS * (N_SPINS-1))/2), N_COLS, N_COLS});
    break;
  default:
    PLEGMA_error("Unknown field class %d\n", classT);
  }
}

//Destructor
template<typename Float>
PLEGMA_Field<Float>::~PLEGMA_Field(){
  if(isAllocHost) destroy_host();
  if(isAllocDevice) destroy_device();
  destroy_randstate();
}

template<typename Float>
void PLEGMA_Field<Float>::pack( Float *topack ){
  for(int i=0; i<field_length; i++){
    for(int j=0; j<total_length; j++){
      for(int part=0; part<2; part++)
        h_elem[i*total_length*2 + j*2 + part] = topack[j*field_length*2 + i*2 + part];
    }
  }
}

template<typename Float>
void PLEGMA_Field<Float>::unpack(Float *out){
  for(int i=0; i<field_length; i++){
    for(int j=0; j<total_length; j++){
      for(int part=0; part<2; part++)
        out[j*field_length*2 + i*2 + part] = h_elem[i*total_length*2 + j*2 + part];
    }
  }  
}

template<typename Float>
void PLEGMA_Field<Float>::load(){
  if(allocation != BOTH) PLEGMA_error("Load from Host to Device needs BOTH allocation");
  qudaMemcpy(d_elem, h_elem, Bytes_total(), qudaMemcpyHostToDevice );
  if(checkErr) checkQudaError();
}

template<typename Float>
void PLEGMA_Field<Float>::unload() const{
  if(allocation != BOTH) PLEGMA_error("Unload from Device to Host needs BOTH allocation");
  qudaMemcpy(h_elem, d_elem, Bytes_total(), qudaMemcpyDeviceToHost);
  if(checkErr) checkQudaError();
}


template<typename Float>
void PLEGMA_Field<Float>::create_host(){
  if(!isPinnedHost)hostMalloc(h_elem, Bytes_total_plus_ghost());
  else hostMallocPinned(h_elem, Bytes_total_plus_ghost());
  isAllocHost = true;
  zero_host();
}

template<typename Float>
void PLEGMA_Field<Float>::create_device(){
  d_elem=(Float *)device_malloc(Bytes_total_plus_ghost());
  //qudaMalloc((void**)&d_elem,Bytes_total_plus_ghost());
  if(checkErr) checkQudaError();
#ifdef DEVICE_MEMORY_REPORT
  // device memory in MB
  HGC_deviceMemory += Bytes_total_plus_ghost()/(1024.*1024.);          
  if(HGC_verbosity>1) PLEGMA_printf("Device memory in use is %f MB A PLEGMA \n",HGC_deviceMemory);
#endif
  zero_device();
  if(ghost_flag >= FIRST_SIDE){
#ifdef HAVE_PINNED_GHOST
    qudaMallocHost((void**)&h_ext_ghost_r, Bytes_ghost());
    qudaMallocHost((void**)&h_ext_ghost_s, Bytes_ghost());
#else
    hostMalloc(h_ext_ghost_r, Bytes_ghost());
    hostMalloc(h_ext_ghost_s, Bytes_ghost());
#endif
  }
  if(ghost_flag >= FIRST_CORNER){
#ifdef HAVE_PINNED_GHOST
    qudaMallocHost((void**)&h_ext_ghost_corner_r, Bytes_ghostCorner());
    qudaMallocHost((void**)&h_ext_ghost_corner_s, Bytes_ghostCorner());
#else    
    hostMalloc(h_ext_ghost_corner_r, Bytes_ghostCorner());
    hostMalloc(h_ext_ghost_corner_s, Bytes_ghostCorner());
#endif
  }
  if(ghost_flag >= FIRST_VERTEX){
#ifdef HAVE_PINNED_GHOST
    qudaMallocHost((void**)&h_ext_ghost_vertex_r, Bytes_ghostVertex());
    qudaMallocHost((void**)&h_ext_ghost_vertex_s, Bytes_ghostVertex());
#else    
    hostMalloc(h_ext_ghost_vertex_r, Bytes_ghostVertex());
    hostMalloc(h_ext_ghost_vertex_s, Bytes_ghostVertex());
#endif
  }
  if(checkErr) checkQudaError();
  isAllocDevice = true;
}

template<typename Float>
void PLEGMA_Field<Float>::destroy_host(){
  if(!isPinnedHost)hostFree(h_elem, Bytes_total_plus_ghost());
  else hostFreePinned(h_elem, Bytes_total_plus_ghost());
  isAllocHost=false;
}

template<typename Float>
void PLEGMA_Field<Float>::destroy_device(){
  freeSideGhostP2P();  // must precede device_free(d_elem)
  device_free(d_elem);
  if(checkErr) checkQudaError();
  d_elem = NULL;
#ifdef DEVICE_MEMORY_REPORT
  HGC_deviceMemory -= Bytes_total_plus_ghost()/(1024.*1024.);
  if(HGC_verbosity>1) PLEGMA_printf("Device memory in use is %f MB D PLEGMA\n",HGC_deviceMemory);
#endif
  if(ghost_flag >= FIRST_SIDE){
#ifdef HAVE_PINNED_GHOST
    qudaFreeHost(h_ext_ghost_r); h_ext_ghost_r=NULL;
    qudaFreeHost(h_ext_ghost_s); h_ext_ghost_s=NULL;
#else
    hostFree(h_ext_ghost_r,Bytes_ghost()); h_ext_ghost_r=NULL;
    hostFree(h_ext_ghost_s,Bytes_ghost()); h_ext_ghost_s=NULL;
#endif
  }
  if(ghost_flag >= FIRST_CORNER){
#ifdef HAVE_PINNED_GHOST
    qudaFreeHost(h_ext_ghost_corner_r); h_ext_ghost_corner_r=NULL;
    qudaFreeHost(h_ext_ghost_corner_s); h_ext_ghost_corner_s=NULL;
#else
    hostFree(h_ext_ghost_corner_r,Bytes_ghostCorner()); h_ext_ghost_corner_r=NULL;
    hostFree(h_ext_ghost_corner_s,Bytes_ghostCorner()); h_ext_ghost_corner_s=NULL;
#endif
  }
  if(ghost_flag >= FIRST_VERTEX){
#ifdef HAVE_PINNED_GHOST
    qudaFreeHost(h_ext_ghost_vertex_r); h_ext_ghost_vertex_r=NULL;
    qudaFreeHost(h_ext_ghost_vertex_s); h_ext_ghost_vertex_s=NULL;
#else
    hostFree(h_ext_ghost_vertex_r,Bytes_ghostVertex()); h_ext_ghost_vertex_r=NULL;
    hostFree(h_ext_ghost_vertex_s,Bytes_ghostVertex()); h_ext_ghost_vertex_s=NULL;
#endif
  }
  if(checkErr) checkQudaError();
  isAllocDevice=false;
}

template<typename Float>
void PLEGMA_Field<Float>::zero_host(){
  if(isAllocHost)memset(h_elem,0,Bytes_total_plus_ghost());
}

template<typename Float>
void PLEGMA_Field<Float>::zero_device(){
  if(isAllocDevice)qudaMemset(d_elem,0,Bytes_total_plus_ghost());
}

template<typename Float>
void PLEGMA_Field<Float>::zero_where(ALLOCATION_FLAG alloc_flag){

  if( alloc_flag == BOTH ){
    zero_host();
    zero_device();
  }
  else if (alloc_flag == HOST){
    zero_host();
  }
  else if (alloc_flag == DEVICE){
    zero_device();
  }
  else if(alloc_flag == NONE){
    
  } 
  else{
    PLEGMA_error("Not supported %d\n",alloc_flag);
  }
}

template<typename Float>
cudaTextureObject_t PLEGMA_Field<Float>::createTexObject() const{
#ifdef PLEGMA_TEXTURE
  cudaTextureObject_t tex;
  cudaChannelFormatDesc desc;
  memset(&desc, 0, sizeof(cudaChannelFormatDesc));
  int precision = PLEGMA_Field<Float>::Precision();
  if(precision == 4) desc.f = cudaChannelFormatKindFloat;
  else desc.f = cudaChannelFormatKindSigned;

  if(precision == 4){
    desc.x = 8*precision;
    desc.y = 8*precision;
    desc.z = 0;
    desc.w = 0;
  }
  else if(precision == 8){
    desc.x = 8*precision/2;
    desc.y = 8*precision/2;
    desc.z = 8*precision/2;
    desc.w = 8*precision/2;
  }

  cudaResourceDesc resDesc;
  memset(&resDesc, 0, sizeof(resDesc));
  resDesc.resType = cudaResourceTypeLinear;
  resDesc.res.linear.devPtr = d_elem;
  resDesc.res.linear.desc = desc;
  resDesc.res.linear.sizeInBytes = Bytes_total_plus_ghost();

  cudaTextureDesc texDesc;
  memset(&texDesc, 0, sizeof(texDesc));
  texDesc.readMode = cudaReadModeElementType;

  cudaCreateTextureObject(&tex, &resDesc, &texDesc, NULL);
  return tex;
#else
  return 0;
#endif
}

template<typename Float>
void PLEGMA_Field<Float>::destroyTexObject(cudaTextureObject_t tex) const{
#ifdef PLEGMA_TEXTURE
  cudaDestroyTextureObject(tex);
#endif
}

template<typename Float>
void PLEGMA_Field<Float>::printInfo(){
  PLEGMA_printf("This object has precision %d\n",Precision());
  PLEGMA_printf("This object needs %f Mb\n",
      Bytes_total_plus_ghost()/(1024.*1024.));
  PLEGMA_printf("The flag for the host allocation is %d\n",(int) isAllocHost);
  PLEGMA_printf("The flag for the device allocation is %d\n",(int) isAllocDevice);
}

// ---------------------------------------------------------------------------
// CUDA IPC P2P side-ghost initialisation / teardown
// ---------------------------------------------------------------------------
template<typename Float>
void PLEGMA_Field<Float>::initSideGhostP2P() {
  PLEGMA_DBG_PRINTF("[P2P_DBG] rank %d: initSideGhostP2P START\n", comm_rank());
  
  // Close any previously opened handles first (re-init safety)
  for (int i = 0; i < N_DIMS; i++)
    for (int s = 0; s < 2; s++) {
      if (p2p_side_avail[i][s] && p2p_peer_d_elem[i][s])
        cudaIpcCloseMemHandle(p2p_peer_d_elem[i][s]);
      p2p_side_avail[i][s]  = false;
      p2p_side_recv_avail[i][s] = false;
      p2p_peer_d_elem[i][s] = nullptr;
    }
  p2p_side_any = false;

  if (comm_size() == 1) return;

  char local_node[MPI_MAX_PROCESSOR_NAME] = {};
  int node_name_len = 0;
  PLEGMA_DBG_PRINTF("[P2P_DBG] rank %d: calling MPI_Get_processor_name\n", comm_rank());
  MPI_Get_processor_name(local_node, &node_name_len);
  PLEGMA_DBG_PRINTF("[P2P_DBG] rank %d: got processor name: '%s' (len=%d)\n", comm_rank(), local_node, node_name_len);

  // Get IPC handle for this field's device allocation (cudaMalloc base ptr).
  // Every rank must participate in the following reduction, otherwise a rank
  // with IPC disabled would make its neighbours hang during handle exchange.
  cudaIpcMemHandle_t my_handle;
  PLEGMA_DBG_PRINTF("[P2P_DBG] rank %d: calling cudaIpcGetMemHandle\n", comm_rank());
  int handle_ok = (cudaIpcGetMemHandle(&my_handle, static_cast<void*>(d_elem)) == cudaSuccess) ? 1 : 0;
  PLEGMA_DBG_PRINTF("[P2P_DBG] rank %d: cudaIpcGetMemHandle handle_ok=%d\n", comm_rank(), handle_ok);
  int handle_ok_sum = handle_ok;
  PLEGMA_DBG_PRINTF("[P2P_DBG] rank %d: calling comm_allreduce_int\n", comm_rank());
  comm_allreduce_int(handle_ok_sum);
  PLEGMA_DBG_PRINTF("[P2P_DBG] rank %d: comm_allreduce_int done, handle_ok_sum=%d comm_size=%d\n", 
          comm_rank(), handle_ok_sum, comm_size());
  if (handle_ok_sum != static_cast<int>(comm_size())) {
    if (HGC_verbosity > 0 && comm_rank() == 0)
      PLEGMA_printf("[P2P] cudaIpcGetMemHandle failed on at least one rank - using MPI fallback\n");
    return;
  }

  // For each split dimension, determine same-node status and exchange IPC handles
  // Using simple relative communicator exchanges (already handles correct neighbor discovery)
  const int delta[2] = {-1, +1};
  PLEGMA_DBG_PRINTF("[P2P_DBG] rank %d: entering dimension loop\n", comm_rank());
  
  for (int i = 0; i < N_DIMS; i++) {
    PLEGMA_DBG_PRINTF("[P2P_DBG] rank %d: dim %d: HGC_dimBreak=%d comm_dim=%d\n", 
            comm_rank(), i, HGC_dimBreak[i], comm_dim(i));
    if (!HGC_dimBreak[i] || comm_dim(i) == 1) continue;
    
    // For each direction, use relative comm to exchange hostnames and IPC handles
    for (int s = 0; s < 2; s++) {
      // Use the predefined delta array: delta[0]=-1, delta[1]=+1
      // This directly corresponds to rank neighbor displacement
      int disp = delta[s];
      
      // Step 1: Exchange hostnames to detect cross-node
      char peer_node[MPI_MAX_PROCESSOR_NAME] = {};
      PLEGMA_DBG_PRINTF("[P2P_DBG] rank %d: dim=%d s=%d: exchanging hostname (disp=%d)\n", comm_rank(), i, s, disp);
      
      MsgHandle *recv_node = comm_declare_receive_relative(peer_node, i, disp, MPI_MAX_PROCESSOR_NAME);
      MsgHandle *send_node = comm_declare_send_relative(local_node, i, -disp, MPI_MAX_PROCESSOR_NAME);
      comm_start(recv_node);
      comm_start(send_node);
      comm_wait(recv_node);
      comm_wait(send_node);
      comm_free(recv_node);
      comm_free(send_node);
      
      bool is_same_node = (std::strncmp(local_node, peer_node, MPI_MAX_PROCESSOR_NAME) == 0);
      PLEGMA_DBG_PRINTF("[P2P_DBG] rank %d: dim=%d s=%d: peer_node='%s' local_node='%s' same_node=%d\n", 
              comm_rank(), i, s, peer_node, local_node, is_same_node ? 1 : 0);
      
      // Step 2: Exchange IPC handles (128-byte buffer for all to avoid truncation)
      // IMPORTANT: Always send our own real handle unconditionally.
      // The send direction (-disp) is different from the hostname-recv direction (disp).
      // The receiver will decide whether to open the handle based on their own same-node check.
      unsigned char exchange_buf[128] = {};
      unsigned char peer_buf[128] = {};
      
      // Always copy real handle into send buffer (receiver decides whether to use it)
      std::memcpy(exchange_buf, &my_handle, sizeof(cudaIpcMemHandle_t));
      if (is_same_node) {
        PLEGMA_DBG_PRINTF("[P2P_DBG] rank %d: dim=%d s=%d: prepared real IPC handle (same-node push target)\n", comm_rank(), i, s);
      } else {
        PLEGMA_DBG_PRINTF("[P2P_DBG] rank %d: dim=%d s=%d: prepared real IPC handle (cross-node push target, but send direction may be same-node)\n", comm_rank(), i, s);
      }
      
      MsgHandle *recv_handle = comm_declare_receive_relative(peer_buf, i, disp, sizeof(peer_buf));
      MsgHandle *send_handle = comm_declare_send_relative(exchange_buf, i, -disp, sizeof(exchange_buf));
      comm_start(recv_handle);
      comm_start(send_handle);
      PLEGMA_DBG_PRINTF("[P2P_DBG] rank %d: dim=%d s=%d: waiting for 128-byte exchange\n", comm_rank(), i, s);
      comm_wait(recv_handle);
      comm_wait(send_handle);
      comm_free(recv_handle);
      comm_free(send_handle);
      
      // Step 3: Process received data based on same-node status
      p2p_side_avail[i][s] = is_same_node;
      
      if (is_same_node) {
        cudaIpcMemHandle_t peer_handle;
        std::memcpy(&peer_handle, peer_buf, sizeof(cudaIpcMemHandle_t));
        void *mapped = nullptr;
        cudaError_t err = cudaIpcOpenMemHandle(&mapped, peer_handle, cudaIpcMemLazyEnablePeerAccess);
        if (err == cudaSuccess) {
          p2p_peer_d_elem[i][s] = mapped;
          PLEGMA_DBG_PRINTF("[P2P_DBG] rank %d: dim=%d s=%d: cudaIpcOpenMemHandle SUCCESS, mapped=%p\n", 
                  comm_rank(), i, s, mapped);
        } else {
          PLEGMA_DBG_PRINTF("[P2P_DBG] rank %d: dim=%d s=%d: cudaIpcOpenMemHandle FAILED err=%d\n", 
                  comm_rank(), i, s, err);
          p2p_side_avail[i][s] = false;
        }
      } else {
        p2p_peer_d_elem[i][s] = nullptr;
        PLEGMA_DBG_PRINTF("[P2P_DBG] rank %d: dim=%d s=%d: cross-node, no IPC mapping\n", comm_rank(), i, s);
      }
    }
  }
  

  // Tell each target whether we will write its ghost slot through P2P.  The
  // receive side must be tracked separately from the send side because mixed
  // intra-node / inter-node decompositions may use P2P in only one direction.
  PLEGMA_DBG_PRINTF("[P2P_DBG] rank %d: starting status exchange loop\n", comm_rank());
  bool local_p2p_any = false;
  for (int i = 0; i < N_DIMS; i++) {
    if (!HGC_dimBreak[i] || comm_dim(i) == 1) continue;
    for (int s = 0; s < 2; s++) {
      int disp = delta[s];  // delta[0]=-1, delta[1]=+1
      PLEGMA_DBG_PRINTF("[P2P_DBG] rank %d: dim=%d s=%d: exchanging P2P status (disp=%d)\n", comm_rank(), i, s, disp);
      unsigned char send_status = p2p_side_avail[i][s] ? 1 : 0;
      unsigned char recv_status = 0;
      // Correct direction: ghost[i][s] is filled by neighbor at -delta[s] direction
      // (message loop: s=0 recv from +1 = -delta[0]; s=1 recv from -1 = -delta[1])
      // So we recv the filler's p2p_side_avail from -delta[s], and send ours to delta[s].
      MsgHandle *recv_handle = comm_declare_receive_relative(&recv_status, i, -disp, sizeof(recv_status));
      MsgHandle *send_handle = comm_declare_send_relative(&send_status, i,  disp, sizeof(send_status));
      comm_start(recv_handle);
      comm_start(send_handle);
      PLEGMA_DBG_PRINTF("[P2P_DBG] rank %d: dim=%d s=%d: waiting for status exchange\n", comm_rank(), i, s);
      comm_wait(recv_handle);
      comm_wait(send_handle);
      PLEGMA_DBG_PRINTF("[P2P_DBG] rank %d: dim=%d s=%d: status exchange done. send_status=%d recv_status=%d\n", 
              comm_rank(), i, s, send_status, recv_status);
      comm_free(recv_handle);
      comm_free(send_handle);

      p2p_side_recv_avail[i][s] = (recv_status != 0);
      local_p2p_any = local_p2p_any || p2p_side_avail[i][s] || p2p_side_recv_avail[i][s];
    }
    PLEGMA_DBG_PRINTF("[P2P_DBG] rank %d: dimension %d complete, calling barrier\n", comm_rank(), i);
    comm_barrier();
    PLEGMA_DBG_PRINTF("[P2P_DBG] rank %d: dimension %d barrier done\n", comm_rank(), i);
  }
  PLEGMA_DBG_PRINTF("[P2P_DBG] rank %d: finished status exchange loop, local_p2p_any=%d\n", comm_rank(), local_p2p_any);

  int p2p_any_sum = local_p2p_any ? 1 : 0;
  PLEGMA_DBG_PRINTF("[P2P_DBG] rank %d: calling final comm_allreduce_int for p2p_any\n", comm_rank());
  comm_allreduce_int(p2p_any_sum);
  PLEGMA_DBG_PRINTF("[P2P_DBG] rank %d: final allreduce done, p2p_any_sum=%d\n", comm_rank(), p2p_any_sum);
  p2p_side_any = (p2p_any_sum != 0);

  if (HGC_verbosity > 0 && comm_rank() == 0)
    PLEGMA_printf("[P2P] Side ghost CUDA IPC P2P: %s\n",
                  p2p_side_any ? "enabled" : "disabled (MPI fallback)");

  // Allocate staging buffer: separates pack source from ghost receive slot.
  // This prevents the race where rank A reads d_elem_A[ghost[i][s]] to push to a
  // neighbour while another neighbour simultaneously writes into d_elem_A[ghost[i][s]].
  for (int i = 0; i < N_DIMS; i++)
    for (int s = 0; s < 2; s++)
      d_side_ghost_pack_ptr[i][s] = nullptr;
  const bool gdr_enabled = plegma_rdma_enabled();
  if (p2p_side_any || gdr_enabled) {
    if (d_side_ghost_pack_stage) { device_free(d_side_ghost_pack_stage); d_side_ghost_pack_stage = nullptr; }
    size_t stage_floats = 0;
    const bool runT = (total_length == HGC_localVolume);
    const size_t scaleT = runT ? 1 : HGC_localL[DIM_T];
    for (int i = 0; i < N_DIMS; i++)
      for (int s = 0; s < 2; s++)
        if (p2p_side_avail[i][s] || p2p_side_recv_avail[i][s]
            || (gdr_enabled && HGC_dimBreak[i] && comm_dim(i) > 1))
          stage_floats += HGC_surface3D[i] / scaleT * field_length * 2;
    if (stage_floats > 0) {
      d_side_ghost_pack_stage = static_cast<Float*>(device_malloc(stage_floats * sizeof(Float)));
      Float *cur = d_side_ghost_pack_stage;
      for (int i = 0; i < N_DIMS; i++)
        for (int s = 0; s < 2; s++)
          if (p2p_side_avail[i][s] || p2p_side_recv_avail[i][s]
              || (gdr_enabled && HGC_dimBreak[i] && comm_dim(i) > 1)) {
            d_side_ghost_pack_ptr[i][s] = cur;
            cur += HGC_surface3D[i] / scaleT * field_length * 2;
          }
    }
  }
  PLEGMA_DBG_PRINTF("[P2P_DBG] rank %d: initSideGhostP2P COMPLETED\n", comm_rank());
}

template<typename Float>
void PLEGMA_Field<Float>::freeSideGhostP2P() {
  for (int i = 0; i < N_DIMS; i++)
    for (int s = 0; s < 2; s++) {
      if (p2p_side_avail[i][s] && p2p_peer_d_elem[i][s]) {
        cudaIpcCloseMemHandle(p2p_peer_d_elem[i][s]);
        p2p_peer_d_elem[i][s] = nullptr;
        p2p_side_avail[i][s]  = false;
      }
      p2p_side_recv_avail[i][s] = false;
    }
  p2p_side_any       = false;
  p2p_side_init_done = false;
  if (d_side_ghost_pack_stage) { device_free(d_side_ghost_pack_stage); d_side_ghost_pack_stage = nullptr; }
  for (int i = 0; i < N_DIMS; i++)
    for (int s = 0; s < 2; s++)
      d_side_ghost_pack_ptr[i][s] = nullptr;
}
// ---------------------------------------------------------------------------

template<typename Float>
void PLEGMA_Field<Float>::communicateSideGhost(short dir, ORIENTATION sign, ACTION action){
  PLEGMA_DBG_PRINTF("[SGhost-ENTRY-DBG] rank %d entered communicateSideGhost(dir=%d, sign=%d, action=%d)\n", 
          comm_rank(), dir, sign, action);
  
  if(comm_size() == 1) return;
  assert(Total_length()==HGC_localVolume || Total_length()==HGC_localVolume3D);

  if(ghost_flag < FIRST_SIDE)
    PLEGMA_error("First side ghosts have not been allocated.\n");
  if(dir<-1 || dir>=N_DIMS)
    PLEGMA_error("Directions should be in [-1,%d] range with -1 all directions",N_DIMS);
  if(sign<0 || sign>DIR_BOTH)
    PLEGMA_error("Directions should be an orientation enum");

  // Lazy P2P initialisation (once per field instance, after QUDA/MPI are ready)
  if (!p2p_side_init_done) {
    PLEGMA_DBG_PRINTF("[SGhost-P2P-INIT] rank %d: calling initSideGhostP2P\n", comm_rank());
    p2p_side_init_done = true;
    if (ghost_flag >= FIRST_SIDE && comm_size() > 1) initSideGhostP2P();
    PLEGMA_DBG_PRINTF("[SGhost-P2P-INIT] rank %d: initSideGhostP2P completed\n", comm_rank());
  }

  bool isAll = (dir<0) ? true:false;
  bool runT = Total_length()==HGC_localVolume;
  size_t scaleT = runT ? 1 : HGC_localL[DIM_T];
  const bool use_gdr = plegma_rdma_enabled();
  PLEGMA_DBG_PRINTF("[SGhost-START-INIT] rank %d: dir=%d isAll=%d runT=%d scaleT=%zu action=%d\n", 
          comm_rank(), dir, isAll, runT, scaleT, action);

  if(action==START || action==DO_ALL) {
    PLEGMA_DBG_PRINTF("[SGhost-START-COPY] rank %d: starting copy_side_to_ghost loop\n", comm_rank());
    for(short i=0; i<N_DIMS; i++){
      if( (dir == i || isAll) && HGC_dimBreak[i] && (i < N_DIMS-1 || runT) ){
	for(short s = 0; s < DIR_BOTH; s++){
	  if(sign == s || sign==DIR_BOTH){
	    // collecting elements from device
	    copy_side_to_ghost(toField2<pFloat2>(*this), i, s, FIRST_SIDE);
	  }
	}
      }
    }
    PLEGMA_DBG_PRINTF("[SGhost-START-COPY] rank %d: finished copy_side_to_ghost loop\n", comm_rank());
    double t_sync0 = MPI_Wtime();
    PLEGMA_DBG_PRINTF("[SGhost-START-SYNC] rank %d: about to qudaDeviceSynchronize\n", comm_rank());
    qudaDeviceSynchronize();
    PLEGMA_DBG_PRINTF("[SGhost-START-SYNC] rank %d: qudaDeviceSynchronize completed\n", comm_rank());
    double t_d2h0 = MPI_Wtime();
    if(checkErr) checkQudaError();
    // Pre-BARRIER: copy pack data to a local device staging buffer.
    // This fixes the race in the PUSH model: after BARRIER, rank A's d_elem[ghost[i][s]]
    // is simultaneously read (outgoing push) and written (incoming push from neighbour).
    PLEGMA_DBG_PRINTF("[SGhost-START-STAGING] rank %d: p2p_side_any=%d d_side_ghost_pack_stage=%p\n", 
            comm_rank(), p2p_side_any, d_side_ghost_pack_stage);
    if (d_side_ghost_pack_stage) {
      PLEGMA_DBG_PRINTF("[SGhost-START-STAGING] rank %d: starting staging buffer copy\n", comm_rank());
      for (short i = 0; i < N_DIMS; i++) {
        if (!((dir == i || isAll) && HGC_dimBreak[i] && (i < N_DIMS-1 || runT))) continue;
        for (short s = 0; s < DIR_BOTH; s++) {
          if (!(sign == s || sign == DIR_BOTH)) continue;
          const bool need_stage = p2p_side_avail[i][s] || p2p_side_recv_avail[i][s] || use_gdr;
          if (!need_stage || !d_side_ghost_pack_ptr[i][s]) continue;
          size_t nb = HGC_surface3D[i]/scaleT * field_length * 2 * sizeof(Float);
          Float *src = d_elem + (HGC_sideGhost[i][s]/scaleT + total_length) * field_length * 2;
          qudaMemcpy(d_side_ghost_pack_ptr[i][s], src, nb, qudaMemcpyDeviceToDevice);
        }
      }
      PLEGMA_DBG_PRINTF("[SGhost-START-STAGING] rank %d: finished staging buffer copy\n", comm_rank());
      // Finish the staging snapshot before READY lets a peer overwrite our ghost slots.
      qudaDeviceSynchronize();
    }
    // P2P neighbour handshake: only wait for peers that will receive a direct
    // write from this rank, instead of synchronising the full communicator.
    PLEGMA_DBG_PRINTF("[SGhost-START-HANDSHAKE] rank %d: starting P2P ready handshake\n", comm_rank());
    std::vector<MsgHandle*> p2p_ready_recvs;
    std::vector<MsgHandle*> p2p_ready_sends;
    unsigned char p2p_ready_recv_token[N_DIMS][2] = {};
    unsigned char p2p_ready_send_token[N_DIMS][2] = {};
    for (short i = 0; i < N_DIMS; i++) {
      if (!((dir == i || isAll) && HGC_dimBreak[i] && (i < N_DIMS-1 || runT))) continue;
      for (short s = 0; s < DIR_BOTH; s++) {
        if (!(sign == s || sign == DIR_BOTH)) continue;
        int recv_disp = (s==DIR_PLUS) ? +1 : -1;
        int send_disp = -recv_disp;
        if (p2p_side_avail[i][s]) {
          MsgHandle *handle = comm_declare_receive_relative(&p2p_ready_recv_token[i][s], i, send_disp,
                                                            sizeof(p2p_ready_recv_token[i][s]));
          p2p_ready_recvs.push_back(handle);
          comm_start(handle);
        }
        if (p2p_side_recv_avail[i][s]) {
          p2p_ready_send_token[i][s] = 1;
          MsgHandle *handle = comm_declare_send_relative(&p2p_ready_send_token[i][s], i, recv_disp,
                                                         sizeof(p2p_ready_send_token[i][s]));
          p2p_ready_sends.push_back(handle);
          comm_start(handle);
        }
      }
    }
    PLEGMA_DBG_PRINTF("[SGhost-START-HANDSHAKE] rank %d: finished declaring P2P ready messages, recvs.size()=%zu sends.size()=%zu\n", 
            comm_rank(), p2p_ready_recvs.size(), p2p_ready_sends.size());
    for (auto handle : p2p_ready_recvs) { 
      PLEGMA_DBG_PRINTF("[SGhost-START-HANDSHAKE] rank %d: waiting on p2p_ready_recv %p\n", comm_rank(), (void*)handle);
      comm_wait(handle); 
      PLEGMA_DBG_PRINTF("[SGhost-START-HANDSHAKE] rank %d: p2p_ready_recv %p completed\n", comm_rank(), (void*)handle);
      comm_free(handle); 
    }
    for (auto handle : p2p_ready_sends) { 
      PLEGMA_DBG_PRINTF("[SGhost-START-HANDSHAKE] rank %d: waiting on p2p_ready_send %p\n", comm_rank(), (void*)handle);
      comm_wait(handle); 
      PLEGMA_DBG_PRINTF("[SGhost-START-HANDSHAKE] rank %d: p2p_ready_send %p completed\n", comm_rank(), (void*)handle);
      comm_free(handle); 
    }
    PLEGMA_DBG_PRINTF("[SGhost-START-HANDSHAKE] rank %d: finished P2P ready handshake\n", comm_rank());

    PLEGMA_DBG_PRINTF("[SGhost-START-DONE] rank %d: starting P2P done handshake\n", comm_rank());
    std::vector<MsgHandle*> p2p_done_recvs;
    std::vector<MsgHandle*> p2p_done_sends;
    unsigned char p2p_done_recv_token[N_DIMS][2] = {};
    unsigned char p2p_done_send_token[N_DIMS][2] = {};
    for (short i = 0; i < N_DIMS; i++) {
      if (!((dir == i || isAll) && HGC_dimBreak[i] && (i < N_DIMS-1 || runT))) continue;
      for (short s = 0; s < DIR_BOTH; s++) {
        if (!(sign == s || sign == DIR_BOTH)) continue;
        if (!p2p_side_recv_avail[i][s]) continue;
        int recv_disp = (s==DIR_PLUS) ? +1 : -1;
        MsgHandle *handle = comm_declare_receive_relative(&p2p_done_recv_token[i][s], i, recv_disp,
                                                          sizeof(p2p_done_recv_token[i][s]));
        p2p_done_recvs.push_back(handle);
        comm_start(handle);
      }
    }
    PLEGMA_DBG_PRINTF("[SGhost-START-DONE] rank %d: declared p2p_done_recvs.size()=%zu\n", comm_rank(), p2p_done_recvs.size());
    size_t total_nbytes = 0;
    size_t p2p_nbytes   = 0;
    size_t mpi_send_nbytes = 0;
    PLEGMA_DBG_PRINTF("[SGhost-START-LOOP] rank %d: entering message loop\n", comm_rank());
    for(short i=0; i<N_DIMS; i++){
      if( (dir == i || isAll) && HGC_dimBreak[i] && (i < N_DIMS-1 || runT) ){
	for(short s = 0; s < DIR_BOTH; s++){
	  if(sign == s || sign==DIR_BOTH){
	    size_t nbytes = HGC_surface3D[i]/scaleT*field_length*2*sizeof(Float);
	    total_nbytes += nbytes;
	    Float *pointer_device = d_elem+(HGC_sideGhost[i][s]/scaleT+total_length)*field_length*2;
      const bool outgoing_p2p = p2p_side_avail[i][s];
      const bool incoming_p2p = p2p_side_recv_avail[i][s];
      int disp = (s==DIR_PLUS) ? +1 : -1;
      PLEGMA_DBG_PRINTF("[SGhost-START-LOOP] rank %d: dim=%d s=%d outgoing_p2p=%d incoming_p2p=%d\n", 
              comm_rank(), i, s, outgoing_p2p, incoming_p2p);
      if (!incoming_p2p) {
        Float *pointer_receive = use_gdr
          ? d_elem+(HGC_sideGhost[i][s]/scaleT+total_length)*field_length*2
          : h_ext_ghost_r+HGC_sideGhost[i][s]/scaleT*field_length*2;
        messages.push_back(comm_declare_receive_relative(pointer_receive,i,disp,nbytes));
        comm_start(messages.back());
        PLEGMA_DBG_PRINTF("[SGhost-START-LOOP] rank %d: started receive for dim=%d s=%d (%s)\n",
                          comm_rank(), i, s, use_gdr ? "device" : "host");
      }
      if (outgoing_p2p) {
	      // P2P PUSH from staging buffer (not from d_elem ghost slot).
	      // d_elem ghost slot is now receive-only; staging is the send source.
	      Float *peer_dst = static_cast<Float*>(p2p_peer_d_elem[i][s])
	                        + (HGC_sideGhost[i][s]/scaleT + total_length) * field_length * 2;
	      Float *stage_src = d_side_ghost_pack_ptr[i][s] ? d_side_ghost_pack_ptr[i][s] : pointer_device;
	      qudaMemcpy(peer_dst, stage_src, nbytes, qudaMemcpyDeviceToDevice);
        // DONE must mean the peer data is complete, not just queued on this GPU.
        qudaDeviceSynchronize();
        p2p_done_send_token[i][s] = 1;
        MsgHandle *done_handle = comm_declare_send_relative(&p2p_done_send_token[i][s], i, -disp,
                                                            sizeof(p2p_done_send_token[i][s]));
        p2p_done_sends.push_back(done_handle);
        comm_start(done_handle);
	      p2p_nbytes += nbytes;
        PLEGMA_DBG_PRINTF("[SGhost-START-LOOP] rank %d: P2P push for dim=%d s=%d\n", comm_rank(), i, s);
	    } else {
        // If this ghost slot may be overwritten by an inbound transfer,
        // send from staging to avoid read/write overlap.
          Float *src_for_mpi = (d_side_ghost_pack_ptr[i][s] && (incoming_p2p || use_gdr))
            ? d_side_ghost_pack_ptr[i][s]
            : pointer_device;
        disp *= -1;
        if (use_gdr) {
          messages.push_back(comm_declare_send_relative(src_for_mpi, i, disp, nbytes));
        } else {
          Float *pointer_send = h_ext_ghost_s+HGC_sideGhost[i][s]/scaleT*field_length*2;
          qudaMemcpy(pointer_send, src_for_mpi, nbytes, qudaMemcpyDeviceToHost);
          messages.push_back(comm_declare_send_relative(pointer_send, i, disp, nbytes));
        }
        comm_start(messages.back());
        mpi_send_nbytes += nbytes;
        PLEGMA_DBG_PRINTF("[SGhost-START-LOOP] rank %d: started send for dim=%d s=%d (src=%s mode=%s)\n",
                          comm_rank(), i, s,
                          src_for_mpi == d_side_ghost_pack_ptr[i][s] ? "staging" : "device",
                          use_gdr ? "device" : "host");
	    }
	  }	    
	}
      }
    }
    PLEGMA_DBG_PRINTF("[SGhost-START-LOOP] rank %d: finished message loop, total_nbytes=%zu p2p_nbytes=%zu mpi_send=%zu messages.size()=%zu\n", 
            comm_rank(), total_nbytes, p2p_nbytes, mpi_send_nbytes, messages.size());
    for (auto handle : p2p_done_recvs) { comm_wait(handle); comm_free(handle); }
    for (auto handle : p2p_done_sends) { comm_wait(handle); comm_free(handle); }
    double t_mpi0 = MPI_Wtime();
    if(HGC_verbosity>2)
      PLEGMA_printf("  [SGhost] sync=%.4fs stage+send=%.4fs p2p_bytes=%zu mpi_bytes=%zu\n",
                    t_d2h0-t_sync0, t_mpi0-t_d2h0, p2p_nbytes, mpi_send_nbytes);
    if(checkErr) checkQudaError();
  }
  if(action==FINISH || action==DO_ALL) {
    PLEGMA_DBG_PRINTF("[SGhost-FINISH-ENTRY-DBG] rank %d: entered FINISH phase for dir=%d sign=%d\n", comm_rank(), dir, sign);
    double t_wait0 = MPI_Wtime();
    // Wait for any remaining MPI messages (non-P2P directions).
    PLEGMA_DBG_PRINTF("[SGhost-FINISH-DBG] rank %d: about to wait for MPI messages, messages.size()=%zu\n", 
            comm_rank(), messages.size());
    while (! messages.empty()) {
      PLEGMA_DBG_PRINTF("[SGhost-FINISH-DBG] rank %d: waiting on message %p\n", comm_rank(), (void*)messages.back());
      comm_wait(messages.back());
      PLEGMA_DBG_PRINTF("[SGhost-FINISH-DBG] rank %d: message %p completed\n", comm_rank(), (void*)messages.back());
      comm_free(messages.back());
      messages.pop_back();
    }
    PLEGMA_DBG_PRINTF("[SGhost-FINISH-DBG] rank %d: finished waiting for MPI messages\n", comm_rank());
    double t_h2d0 = MPI_Wtime();
    // Copy received data to device – skip P2P pairs (already landed in d_elem)
    size_t total_h2d = 0;
    size_t total_direct = 0;
    for(short i=0; i<N_DIMS; i++){
      if( (dir == i || isAll) && HGC_dimBreak[i] && (i < N_DIMS-1 || runT) ){
	for(short s = 0; s < DIR_BOTH; s++){
	  if(sign == s || sign==DIR_BOTH){
	    size_t nb = HGC_surface3D[i]/scaleT*field_length*2*sizeof(Float);
      if (p2p_side_recv_avail[i][s]) {
        total_direct += nb;  // already in d_elem via P2P push
      } else if (use_gdr) {
        total_direct += nb;  // received directly in d_elem by GPU-aware comm
	    } else {
	      Float *host   = h_ext_ghost_r + HGC_sideGhost[i][s]/scaleT*field_length*2;
	      Float *device = d_elem + (HGC_sideGhost[i][s]/scaleT+total_length)*field_length*2;
	      total_h2d += nb;
	      qudaMemcpy(device, host, nb, qudaMemcpyHostToDevice);
	      if(checkErr) checkQudaError();
	    }
	  }
	}
      }
    }
    double t_h2d1 = MPI_Wtime();
    if(HGC_verbosity>2)
      PLEGMA_printf("  [SGhost] wait=%.4fs H2D=%.4fs direct_bytes=%zu h2d_bytes=%zu\n",
                    t_h2d0-t_wait0, t_h2d1-t_h2d0, total_direct, total_h2d);
    if(checkErr) checkQudaError();
    PLEGMA_DBG_PRINTF("[SGhost-EXIT-DBG] rank %d: exiting communicateSideGhost(dir=%d, sign=%d, action=%d)\n", 
            comm_rank(), dir, sign, action);
  }
}

template<typename Float>
void PLEGMA_Field<Float>::communicateSecondSideGhost(short dir, ORIENTATION sign, ACTION action){
  if(comm_size() == 1) return;
  assert(Total_length()==HGC_localVolume || Total_length()==HGC_localVolume3D);
  
  if(ghost_flag < SECOND_SIDE)
    PLEGMA_error("Second side ghosts have not been allocated.\n");
  if(dir<-1 || dir>=N_DIMS)
    PLEGMA_error("Directions should be in [-1,%d] range with -1 all directions",N_DIMS);
  if(sign<0 || sign>DIR_BOTH)
    PLEGMA_error("Directions should be an orientation enum");

  bool isAll = (dir<0) ? true:false;
  bool runT = Total_length()==HGC_localVolume;
  size_t scaleT = runT ? 1 : HGC_localL[DIM_T];

  if(action==START || action==DO_ALL) {
    for(short i=0; i<N_DIMS; i++){
      if( (dir == i || isAll) && HGC_dimBreak[i] && (i < N_DIMS-1 || runT) ){
	for(short s = 0; s < DIR_BOTH; s++){
	  if(sign == s || sign==DIR_BOTH){
	    // collecting elements from device
	    copy_side_to_ghost(toField2<pFloat2>(*this), i, s, SECOND_SIDE);
	  }
	}
      }
    }
    qudaStreamSynchronize(device::get_stream(0));
    if(checkErr) checkQudaError();
    for(short i=0; i<N_DIMS; i++){
      if( (dir == i || isAll) && HGC_dimBreak[i] && (i < N_DIMS-1 || runT) ){
	for(short s = 0; s < DIR_BOTH; s++){
	  if(sign == s || sign==DIR_BOTH){
	    size_t nbytes = HGC_surface3D[i]/scaleT*field_length*2*sizeof(Float);
	    
	    Float *pointer_receive = h_ext_ghost_r+(HGC_sideGhost[i][s]/scaleT+single_ghost_length)*field_length*2;
	    Float *pointer_send = h_ext_ghost_s+(HGC_sideGhost[i][s]/scaleT+single_ghost_length)*field_length*2;
	    Float *pointer_device = d_elem+(HGC_sideGhost[i][s]/scaleT+total_length+single_ghost_length+single_corner_length+ghost_vertex_length)*field_length*2;
	    qudaMemcpy(pointer_send, pointer_device, nbytes, qudaMemcpyDeviceToHost);
	      
	    int disp;
	    disp = (s==DIR_PLUS) ? +1 : -1;
	    messages.push_back(comm_declare_receive_relative(pointer_receive,i,disp,nbytes));
	    comm_start(messages.back());
	    disp *= -1;
	    messages.push_back(comm_declare_send_relative(pointer_send,i,disp,nbytes));
	    comm_start(messages.back());
	  }	    
	}
      }
    }
    if(checkErr) checkQudaError();
  }
  if(action==FINISH || action==DO_ALL) {
    // waiting for communications
    while (! messages.empty()) {
      comm_wait(messages.back());
      comm_free(messages.back());
      messages.pop_back();
    }
    //copying to device
    if(isAll && sign==DIR_BOTH) {
      Float *host = h_ext_ghost_r+single_ghost_length*field_length*2;
      Float *device = d_elem+(total_length+single_ghost_length+single_corner_length+ghost_vertex_length)*field_length*2;
      qudaMemcpy(device, host, Bytes_singleghost(),qudaMemcpyHostToDevice);
      if(checkErr) checkQudaError();
    } else {
      for(short i=0; i<N_DIMS; i++){
	if( (dir == i || isAll) && HGC_dimBreak[i] && (i < N_DIMS-1 || runT) ){
	  for(short s = 0; s < DIR_BOTH; s++){
	    if(sign == s || sign==DIR_BOTH){
	      Float *host = h_ext_ghost_r + (HGC_sideGhost[dir][s]/scaleT+single_ghost_length)*field_length*2;
	      Float *device = d_elem + (HGC_sideGhost[dir][s]/scaleT+total_length+single_ghost_length+single_corner_length+ghost_vertex_length)*field_length*2;
	      qudaMemcpy(device, host, HGC_surface3D[dir]/scaleT*field_length*2*sizeof(Float),
			 qudaMemcpyHostToDevice);
	      if(checkErr) checkQudaError();
	    }
	  }
	}
      }
    }
  }
}

template<typename Float>
void PLEGMA_Field<Float>::communicateThirdSideGhost(short dir, ORIENTATION sign, ACTION action){
  if(comm_size() == 1) return;
  assert(Total_length()==HGC_localVolume || Total_length()==HGC_localVolume3D);
  
  if(ghost_flag < THIRD_SIDE)
    PLEGMA_error("Third side ghosts have not been allocated.\n");
  if(dir<-1 || dir>=N_DIMS)
    PLEGMA_error("Directions should be in [-1,%d] range with -1 all directions",N_DIMS);
  if(sign<0 || sign>DIR_BOTH)
    PLEGMA_error("Directions should be an orientation enum");

  bool isAll = (dir<0) ? true:false;
  bool runT = Total_length()==HGC_localVolume;
  size_t scaleT = runT ? 1 : HGC_localL[DIM_T];

  if(action==START || action==DO_ALL) {
    for(short i=0; i<N_DIMS; i++){
      if( (dir == i || isAll) && HGC_dimBreak[i] && (i < N_DIMS-1 || runT) ){
	for(short s = 0; s < DIR_BOTH; s++){
	  if(sign == s || sign==DIR_BOTH){
	    // collecting elements from device
	    copy_side_to_ghost(toField2<pFloat2>(*this), i, s, THIRD_SIDE);
	  }
	}
      }
    }
    qudaStreamSynchronize(device::get_stream(0));
    if(checkErr) checkQudaError();
    for(short i=0; i<N_DIMS; i++){
      if( (dir == i || isAll) && HGC_dimBreak[i] && (i < N_DIMS-1 || runT) ){
	for(short s = 0; s < DIR_BOTH; s++){
	  if(sign == s || sign==DIR_BOTH){
	    size_t nbytes = HGC_surface3D[i]/scaleT*field_length*2*sizeof(Float);
	    
	    Float *pointer_receive = h_ext_ghost_r+(HGC_sideGhost[i][s]/scaleT+2*single_ghost_length)*field_length*2;
	    Float *pointer_send = h_ext_ghost_s+(HGC_sideGhost[i][s]/scaleT+2*single_ghost_length)*field_length*2;
	    Float *pointer_device = d_elem+(HGC_sideGhost[i][s]/scaleT+total_length+2*single_ghost_length+3*single_corner_length+ghost_vertex_length)*field_length*2;
	    qudaMemcpy(pointer_send, pointer_device, nbytes, qudaMemcpyDeviceToHost);
	      
	    int disp;
	    disp = (s==DIR_PLUS) ? +1 : -1;
	    messages.push_back(comm_declare_receive_relative(pointer_receive,i,disp,nbytes));
	    comm_start(messages.back());
	    disp *= -1;
	    messages.push_back(comm_declare_send_relative(pointer_send,i,disp,nbytes));
	    comm_start(messages.back());
	  }	    
	}
      }
    }
    if(checkErr) checkQudaError();
  }
  if(action==FINISH || action==DO_ALL) {
    // waiting for communications
    while (! messages.empty()) {
      comm_wait(messages.back());
      comm_free(messages.back());
      messages.pop_back();
    }
    #ifndef GPU_DIRECT
    //copying to device
    if(isAll && sign==DIR_BOTH) {
      Float *host = h_ext_ghost_r +2*single_ghost_length*field_length*2;
      Float *device = d_elem+(total_length+2*single_ghost_length+3*single_corner_length+ghost_vertex_length)*field_length*2;
      qudaMemcpy(device, host, Bytes_singleghost(),qudaMemcpyHostToDevice);
      if(checkErr) checkQudaError();
    } else {
      for(short i=0; i<N_DIMS; i++){
	if( (dir == i || isAll) && HGC_dimBreak[i] && (i < N_DIMS-1 || runT) ){
	  for(short s = 0; s < DIR_BOTH; s++){
	    if(sign == s || sign==DIR_BOTH){
	      Float *host = h_ext_ghost_r + (HGC_sideGhost[dir][s]/scaleT+2*single_ghost_length)*field_length*2;
	      Float *device = d_elem + (HGC_sideGhost[dir][s]/scaleT+total_length+2*single_ghost_length+3*single_corner_length+ghost_vertex_length)*field_length*2;
	      qudaMemcpy(device, host, HGC_surface3D[dir]/scaleT*field_length*2*sizeof(Float),
			 qudaMemcpyHostToDevice);
	      if(checkErr) checkQudaError();
	    }
	  }
	}
      }
    }
    #endif
  }
}

template<typename Float>
void PLEGMA_Field<Float>::communicateCornerGhost(short dir, ORIENTATION sign, ACTION action){
  if(comm_size() == 1) return;
  assert(Total_length()==HGC_localVolume || Total_length()==HGC_localVolume3D);

  if(ghost_flag < FIRST_CORNER)
    PLEGMA_error("First corner ghosts have not been allocated.\n");
  if(dir<-1 || dir>=N_DIMS)
    PLEGMA_error("Directions should be in [-1,%d] range with -1 all directions",N_DIMS);
  if(sign<0 || sign>DIR_BOTH)
    PLEGMA_error("Directions should be an orientation enum");

  bool isAll = (dir<0) ? true:false;
  bool runT = Total_length()==HGC_localVolume;
  size_t scaleT = runT ? 1 : HGC_localL[DIM_T];

  std::vector<MsgHandle*> messages;

  if(action==START || action==DO_ALL) {
    for(short i=0; i<N_DIMS; i++){
      for(short j=i+1; j<N_DIMS; j++){
	if( HGC_dimBreak[i] && HGC_dimBreak[j] && (dir == i || dir == j || isAll) && (j < N_DIMS-1 || runT)){
	  for(short s1 = 0; s1 < DIR_BOTH; s1++){
	    for(short s2 = 0; s2 < DIR_BOTH; s2++){
	      if(sign == s1 || sign == s2 || sign==DIR_BOTH) {
		// collecting elements from device
		copy_corner_to_ghost(toField2<pFloat2>(*this), i, j, s1, s2, FIRST_CORNER);
	      }
	    }
	  }
	}
      }
    }		  
    qudaStreamSynchronize(device::get_stream(0));
    if(checkErr) checkQudaError();
    for(short i=0; i<N_DIMS; i++){
      for(short j=i+1; j<N_DIMS; j++){
	if( HGC_dimBreak[i] && HGC_dimBreak[j] && (dir == i || dir == j || isAll) && (j < N_DIMS-1 || runT)){
	  for(short s1 = 0; s1 < DIR_BOTH; s1++){
	    for(short s2 = 0; s2 < DIR_BOTH; s2++){
	      if(sign == s1 || sign == s2 || sign==DIR_BOTH) {
		size_t nbytes = HGC_surface2D[OFF2(i,j)]/scaleT*field_length*2*sizeof(Float);

		Float *pointer_receive = h_ext_ghost_corner_r + HGC_cornerGhost[OFF2SIGN(i,j,s1,s2)]/scaleT*field_length*2;
		Float *pointer_send = h_ext_ghost_corner_s + HGC_cornerGhost[OFF2SIGN(i,j,s1,s2)]/scaleT*field_length*2;
		Float *pointer_device = d_elem + (HGC_cornerGhost[OFF2SIGN(i,j,s1,s2)]/scaleT+total_length+single_ghost_length)*field_length*2;
		qudaMemcpy(pointer_send, pointer_device, nbytes, qudaMemcpyDeviceToHost);
		  
		// communicating
		int disp[N_DIMS] = {0};
		disp[i] = (s1==DIR_PLUS) ? +1 : -1;
		disp[j] = (s2==DIR_PLUS) ? +1 : -1;
		messages.push_back(comm_declare_receive_displaced(pointer_receive,disp,nbytes)); 
		comm_start(messages.back());
		disp[i] *= -1;
		disp[j] *= -1;
		messages.push_back(comm_declare_send_displaced(pointer_send,disp,nbytes));
		disp[i] = 0; disp[j] = 0;	  
		comm_start(messages.back());
	      }
	    }
	  }
	}
      }
    }
    if(checkErr) checkQudaError();		  
  }
  if(action==FINISH || action==DO_ALL) {
    // waiting for communications
    while (! messages.empty()) {
      comm_wait(messages.back());
      comm_free(messages.back());
      messages.pop_back();
    }
    //copying to device
    if(isAll && sign==DIR_BOTH) {
      Float *hostCorner = h_ext_ghost_corner_r;
      Float *device = d_elem+(total_length+single_ghost_length)*field_length*2;
      qudaMemcpy(device,hostCorner,Bytes_singleCorner(),qudaMemcpyHostToDevice);
      if(checkErr) checkQudaError();
    } else {
      for(short i=0; i<N_DIMS; i++){
	for(short j=i+1; j<N_DIMS; j++){
	  if( HGC_dimBreak[i] && HGC_dimBreak[j] && (dir == i || dir == j || isAll) && (j < N_DIMS-1 || runT)){
	    for(short s1 = 0; s1 < DIR_BOTH; s1++){
	      for(short s2 = 0; s2 < DIR_BOTH; s2++){
		if(sign == s1 || sign == s2 || sign==DIR_BOTH) {
		  Float *hostCorner = h_ext_ghost_corner_r + HGC_cornerGhost[OFF2SIGN(i,j,s1,s2)]/scaleT*field_length*2;
		  Float *device = d_elem+(HGC_cornerGhost[OFF2SIGN(i,j,s1,s2)]/scaleT+total_length+single_ghost_length)*field_length*2;
		  qudaMemcpy(device, hostCorner, HGC_surface2D[OFF2(i,j)]/scaleT*field_length*2*sizeof(Float),
		       qudaMemcpyHostToDevice);
		  if(checkErr) checkQudaError();
		}
	      }
	    }
	  }
	}
      }
    }
  }
}

template<typename Float>
void PLEGMA_Field<Float>::communicateSecondCornerGhost(short dir, ORIENTATION sign, ACTION action){
  if(comm_size() == 1) return;
  assert(Total_length()==HGC_localVolume || Total_length()==HGC_localVolume3D);
  
  if(ghost_flag < SECOND_CORNER)
    PLEGMA_error("Second corner ghosts have not been allocated.\n");
  if(dir<-1 || dir>=N_DIMS)
    PLEGMA_error("Directions should be in [-1,%d] range with -1 all directions",N_DIMS);
  if(sign<0 || sign>DIR_BOTH)
    PLEGMA_error("Directions should be an orientation enum");

  bool isAll = (dir<0) ? true:false;
  bool runT = Total_length()==HGC_localVolume;
  size_t scaleT = runT ? 1 : HGC_localL[DIM_T];

  std::vector<MsgHandle*> messages;

  if(action==START || action==DO_ALL) {
    for(short i=0; i<N_DIMS; i++){
      for(short j=0; j<N_DIMS; j++){
	if(i != j){
	  if( HGC_dimBreak[i] && HGC_dimBreak[j] && (dir == i || dir == j || isAll) && (j < N_DIMS-1 || runT)){
	    for(short s1 = 0; s1 < DIR_BOTH; s1++){
	      for(short s2 = 0; s2 < DIR_BOTH; s2++){
		if(sign == s1 || sign == s2 || sign==DIR_BOTH) {
		  // collecting elements from device
		  copy_corner_to_ghost(toField2<pFloat2>(*this), i, j, s1, s2, SECOND_CORNER);
		}
	      }
	    }
	  }
	}	
      }
    }
    qudaStreamSynchronize(device::get_stream(0));
    if(checkErr) checkQudaError();
    for(short i=0; i<N_DIMS; i++){
      for(short j=0; j<N_DIMS; j++){
	if(i != j){
	  if( HGC_dimBreak[i] && HGC_dimBreak[j] && (dir == i || dir == j || isAll) && (j < N_DIMS-1 || runT)){
	    for(short s1 = 0; s1 < DIR_BOTH; s1++){
	      for(short s2 = 0; s2 < DIR_BOTH; s2++){
	        if(sign == s1 || sign == s2 || sign==DIR_BOTH) {
		  size_t nbytes = HGC_surface2D[OFF2(i,j)]/scaleT*field_length*2*sizeof(Float);
                  
		  Float *pointer_receive = h_ext_ghost_corner_r + (HGC_cornerGhost[OFF2SIGN(i,j,s1,s2)]/scaleT+(i<j ? 1:2)*single_corner_length)*field_length*2;
		  Float *pointer_send = h_ext_ghost_corner_s + (HGC_cornerGhost[OFF2SIGN(i,j,s1,s2)]/scaleT+(i<j ? 1:2)*single_corner_length)*field_length*2;
		  Float *pointer_device = d_elem + (HGC_cornerGhost[OFF2SIGN(i,j,s1,s2)]/scaleT+total_length+2*single_ghost_length+(i<j ? 1:2)*single_corner_length+ghost_vertex_length)*field_length*2;
		  qudaMemcpy(pointer_send, pointer_device, nbytes, qudaMemcpyDeviceToHost);
		  
		  // communicating
		  int disp[N_DIMS] = {0};
		  disp[i] = (s1==DIR_PLUS) ? +1 : -1;
		  disp[j] = (s2==DIR_PLUS) ? +1 : -1;
		  messages.push_back(comm_declare_receive_displaced(pointer_receive,disp,nbytes)); 
		  comm_start(messages.back());
		  disp[i] *= -1;
		  disp[j] *= -1;
		  messages.push_back(comm_declare_send_displaced(pointer_send,disp,nbytes));
		  disp[i] = 0; disp[j] = 0;	  
		  comm_start(messages.back());
		}
	      }
	    }
	  }
	}
      }
    }
    if(checkErr) checkQudaError();		  
  }
  if(action==FINISH || action==DO_ALL) {
    // waiting for communications
    while (! messages.empty()) {
      comm_wait(messages.back());
      comm_free(messages.back());
      messages.pop_back();
    }
    #ifndef GPU_DIRECT
    //copying to device
    if(isAll && sign==DIR_BOTH) {
      Float *hostCorner = h_ext_ghost_corner_r+single_corner_length*field_length*2;
      Float *device = d_elem+(total_length+2*single_ghost_length+single_corner_length+ghost_vertex_length)*field_length*2;
      qudaMemcpy(device,hostCorner,2*Bytes_singleCorner(),qudaMemcpyHostToDevice);
      if(checkErr) checkQudaError();
    } else {
      for(short i=0; i<N_DIMS; i++){
	for(short j=0; j<N_DIMS; j++){
	  if(i != j){
	    if( HGC_dimBreak[i] && HGC_dimBreak[j] && (dir == i || dir == j || isAll) && (j < N_DIMS-1 || runT)){
	      for(short s1 = 0; s1 < DIR_BOTH; s1++){
		for(short s2 = 0; s2 < DIR_BOTH; s2++){
		  if(sign == s1 || sign == s2 || sign==DIR_BOTH) {
		    Float *hostCorner = h_ext_ghost_corner_r + (HGC_cornerGhost[OFF2SIGN(i,j,s1,s2)]/scaleT+(i<j ? 1:2)*single_corner_length)*field_length*2;
		    Float *device = d_elem+(HGC_cornerGhost[OFF2SIGN(i,j,s1,s2)]/scaleT+total_length+2*single_ghost_length+(i<j ? 1:2)*single_corner_length+ghost_vertex_length)*field_length*2;
		    qudaMemcpy(device, hostCorner, HGC_surface2D[OFF2(i,j)]/scaleT*field_length*2*sizeof(Float),
			       qudaMemcpyHostToDevice);
		    if(checkErr) checkQudaError();
		  }
		}
	      }
	    }
	  }
	}
      }
    }
    #endif
  }
}
#if 0 // Duplicate implementation; retained for comparison
template<typename Float>
void PLEGMA_Field<Float>::communicateSecondCornerGhost(short dir, ORIENTATION sign, ACTION action){
  if(comm_size() == 1) return;
  assert(Total_length()==HGC_localVolume || Total_length()==HGC_localVolume3D);

  if(ghost_flag < SECOND_CORNER)
    PLEGMA_error("Second corner ghosts have not been allocated.\n");
  if(dir<-1 || dir>=N_DIMS)
    PLEGMA_error("Directions should be in [-1,%d] range with -1 all directions",N_DIMS);
  if(sign<0 || sign>DIR_BOTH)
    PLEGMA_error("Directions should be an orientation enum");

  bool isAll = (dir<0) ? true:false;
  bool runT = Total_length()==HGC_localVolume;
  size_t scaleT = runT ? 1 : HGC_localL[DIM_T];

  std::vector<MsgHandle*> messages;

  if(action==START || action==DO_ALL) {
    for(short i=0; i<N_DIMS; i++){
      for(short j=0; j<N_DIMS; j++){
        if(i != j){
          if( HGC_dimBreak[i] && HGC_dimBreak[j] && (dir == i || dir == j || isAll) && (j < N_DIMS-1 || runT)){
            for(short s1 = 0; s1 < DIR_BOTH; s1++){
              for(short s2 = 0; s2 < DIR_BOTH; s2++){
                if(sign == s1 || sign == s2 || sign==DIR_BOTH) {
                  // collecting elements from device
                  #ifdef GPU_DIRECT
                  copy_corner_to_ghost_ext(toField2<pFloat2>(*this), d_ext_ghost, i, j, s1, s2, SECOND_CORNER);
                  #else
                  copy_corner_to_ghost(toField2<pFloat2>(*this), i, j, s1, s2, SECOND_CORNER);
                  #endif
                }
              }
            }
          }
        }
      }
    }
    cudaDeviceSynchronize();
    if(checkErr) checkQudaError();
    for(short i=0; i<N_DIMS; i++){
      for(short j=0; j<N_DIMS; j++){
        if(i != j){
          if( HGC_dimBreak[i] && HGC_dimBreak[j] && (dir == i || dir == j || isAll) && (j < N_DIMS-1 || runT)){
            for(short s1 = 0; s1 < DIR_BOTH; s1++){
              for(short s2 = 0; s2 < DIR_BOTH; s2++){
                if(sign == s1 || sign == s2 || sign==DIR_BOTH) {
                  size_t nbytes = HGC_surface2D[OFF2(i,j)]/scaleT*field_length*2*sizeof(Float);

                  #ifdef GPU_DIRECT
                  Float *pointer_receive = d_elem + (HGC_cornerGhost[OFF2SIGN(i,j,s1,s2)]/scaleT+total_length+2*single_ghost_length+(i<j ? 1:2)*single_corner_length+ghost_vertex_length)*field_length*2;
                  Float *pointer_send = d_ext_ghost + (HGC_cornerGhost[OFF2SIGN(i,j,s1,s2)]/scaleT+2*single_ghost_length+(i<j ? 1:2)*single_corner_length+ghost_vertex_length)*field_length*2;

                  #else
                  Float *pointer_receive = h_ext_ghost_corner_r + (HGC_cornerGhost[OFF2SIGN(i,j,s1,s2)]/scaleT+(i<j ? 1:2)*single_corner_length)*field_length*2;
                  Float *pointer_send = h_ext_ghost_corner_s + (HGC_cornerGhost[OFF2SIGN(i,j,s1,s2)]/scaleT+(i<j ? 1:2)*single_corner_length)*field_length*2;
                  Float *pointer_device = d_elem + (HGC_cornerGhost[OFF2SIGN(i,j,s1,s2)]/scaleT+total_length+2*single_ghost_length+(i<j ? 1:2)*single_corner_length+ghost_vertex_length)*field_length*2;
                  cudaMemcpy(pointer_send, pointer_device, nbytes, cudaMemcpyDeviceToHost);
                  #endif

                  // communicating
                  int disp[N_DIMS] = {0};
                  disp[i] = (s1==DIR_PLUS) ? +1 : -1;
                  disp[j] = (s2==DIR_PLUS) ? +1 : -1;
                  messages.push_back(comm_declare_receive_displaced(pointer_receive,disp,nbytes));
                  comm_start(messages.back());
                  disp[i] *= -1;
                  disp[j] *= -1;
                  messages.push_back(comm_declare_send_displaced(pointer_send,disp,nbytes));
                  disp[i] = 0; disp[j] = 0;
                  comm_start(messages.back());
                }
              }
            }
          }
        }
      }
    }
    if(checkErr) checkQudaError();
  }
  if(action==FINISH || action==DO_ALL) {
    // waiting for communications
    while (! messages.empty()) {
      comm_wait(messages.back());
      comm_free(messages.back());
      messages.pop_back();
    }
    #ifndef GPU_DIRECT
    //copying to device
    if(isAll && sign==DIR_BOTH) {
      Float *hostCorner = h_ext_ghost_corner_r+single_corner_length*field_length*2;
      Float *device = d_elem+(total_length+2*single_ghost_length+single_corner_length+ghost_vertex_length)*field_length*2;
      cudaMemcpy(device,hostCorner,2*Bytes_singleCorner(),cudaMemcpyHostToDevice);
      if(checkErr) checkQudaError();
    } else {
      for(short i=0; i<N_DIMS; i++){
        for(short j=0; j<N_DIMS; j++){
          if(i != j){
            if( HGC_dimBreak[i] && HGC_dimBreak[j] && (dir == i || dir == j || isAll) && (j < N_DIMS-1 || runT)){
              for(short s1 = 0; s1 < DIR_BOTH; s1++){
                for(short s2 = 0; s2 < DIR_BOTH; s2++){
                  if(sign == s1 || sign == s2 || sign==DIR_BOTH) {
                    Float *hostCorner = h_ext_ghost_corner_r + (HGC_cornerGhost[OFF2SIGN(i,j,s1,s2)]/scaleT+(i<j ? 1:2)*single_corner_length)*field_length*2;
                    Float *device = d_elem+(HGC_cornerGhost[OFF2SIGN(i,j,s1,s2)]/scaleT+total_length+2*single_ghost_length+(i<j ? 1:2)*single_corner_length+ghost_vertex_length)*field_length*2;
                    qudaMemcpy(device, hostCorner, HGC_surface2D[OFF2(i,j)]/scaleT*field_length*2*sizeof(Float),
                               qudaMemcpyHostToDevice);
                    if(checkErr) checkQudaError();
                  }
                }
              }
            }
          }
        }
      }
    }
    #endif
  }
}
#endif

#if 0

template<typename Float>
void PLEGMA_Field<Float>::communicateSecondCornerGhost(short dir, ORIENTATION sign, ACTION action){
  if(comm_size() == 1) return;
  assert(Total_length()==HGC_localVolume || Total_length()==HGC_localVolume3D);

  if(ghost_flag < SECOND_CORNER)
    PLEGMA_error("Second corner ghosts have not been allocated.\n");
  if(dir<-1 || dir>=N_DIMS)
    PLEGMA_error("Directions should be in [-1,%d] range with -1 all directions",N_DIMS);
  if(sign<0 || sign>DIR_BOTH)
    PLEGMA_error("Directions should be an orientation enum");

  bool isAll = (dir<0) ? true:false;
  bool runT = Total_length()==HGC_localVolume;
  size_t scaleT = runT ? 1 : HGC_localL[DIM_T];

  std::vector<MsgHandle*> messages;

  if(action==START || action==DO_ALL) {
    for(short i=0; i<N_DIMS; i++){
      for(short j=0; j<N_DIMS; j++){
        if(i != j){
          if( HGC_dimBreak[i] && HGC_dimBreak[j] && (dir == i || dir == j || isAll) && (j < N_DIMS-1 || runT)){
            for(short s1 = 0; s1 < DIR_BOTH; s1++){
              for(short s2 = 0; s2 < DIR_BOTH; s2++){
                if(sign == s1 || sign == s2 || sign==DIR_BOTH) {
                  // collecting elements from device
                  #ifdef GPU_DIRECT
                  copy_corner_to_ghost_ext(toField2<pFloat2>(*this), d_ext_ghost, i, j, s1, s2, SECOND_CORNER);
                  #else
                  copy_corner_to_ghost(toField2<pFloat2>(*this), i, j, s1, s2, SECOND_CORNER);
                  #endif
                }
              }
            }
          }
        }
      }
    }
    cudaDeviceSynchronize();
    if(checkErr) checkQudaError();
    for(short i=0; i<N_DIMS; i++){
      for(short j=0; j<N_DIMS; j++){
        if(i != j){
          if( HGC_dimBreak[i] && HGC_dimBreak[j] && (dir == i || dir == j || isAll) && (j < N_DIMS-1 || runT)){
            for(short s1 = 0; s1 < DIR_BOTH; s1++){
              for(short s2 = 0; s2 < DIR_BOTH; s2++){
                if(sign == s1 || sign == s2 || sign==DIR_BOTH) {
                  size_t nbytes = HGC_surface2D[OFF2(i,j)]/scaleT*field_length*2*sizeof(Float);

                  #ifdef GPU_DIRECT
                  Float *pointer_receive = d_elem + (HGC_cornerGhost[OFF2SIGN(i,j,s1,s2)]/scaleT+total_length+2*single_ghost_length+(i<j ? 1:2)*single_corner_length+ghost_vertex_length)*field_length*2;
                  Float *pointer_send = d_ext_ghost + (HGC_cornerGhost[OFF2SIGN(i,j,s1,s2)]/scaleT+2*single_ghost_length+(i<j ? 1:2)*single_corner_length+ghost_vertex_length)*field_length*2;

                  #else
                  Float *pointer_receive = h_ext_ghost_corner_r + (HGC_cornerGhost[OFF2SIGN(i,j,s1,s2)]/scaleT+(i<j ? 1:2)*single_corner_length)*field_length*2;
                  Float *pointer_send = h_ext_ghost_corner_s + (HGC_cornerGhost[OFF2SIGN(i,j,s1,s2)]/scaleT+(i<j ? 1:2)*single_corner_length)*field_length*2;
                  Float *pointer_device = d_elem + (HGC_cornerGhost[OFF2SIGN(i,j,s1,s2)]/scaleT+total_length+2*single_ghost_length+(i<j ? 1:2)*single_corner_length+ghost_vertex_length)*field_length*2;
                  cudaMemcpy(pointer_send, pointer_device, nbytes, cudaMemcpyDeviceToHost);
                  #endif

                  // communicating
                  int disp[N_DIMS] = {0};
                  disp[i] = (s1==DIR_PLUS) ? +1 : -1;
                  disp[j] = (s2==DIR_PLUS) ? +1 : -1;
                  messages.push_back(comm_declare_receive_displaced(pointer_receive,disp,nbytes));
                  comm_start(messages.back());
                  disp[i] *= -1;
                  disp[j] *= -1;
                  messages.push_back(comm_declare_send_displaced(pointer_send,disp,nbytes));
                  disp[i] = 0; disp[j] = 0;
                  comm_start(messages.back());
                }
              }
            }
          }
        }
      }
    }
    if(checkErr) checkQudaError();
  }
  if(action==FINISH || action==DO_ALL) {
    // waiting for communications
    while (! messages.empty()) {
      comm_wait(messages.back());
      comm_free(messages.back());
      messages.pop_back();
    }
    #ifndef GPU_DIRECT
    //copying to device
    if(isAll && sign==DIR_BOTH) {
      Float *hostCorner = h_ext_ghost_corner_r+single_corner_length*field_length*2;
      Float *device = d_elem+(total_length+2*single_ghost_length+single_corner_length+ghost_vertex_length)*field_length*2;
      cudaMemcpy(device,hostCorner,2*Bytes_singleCorner(),cudaMemcpyHostToDevice);
      if(checkErr) checkQudaError();
    } else {
      for(short i=0; i<N_DIMS; i++){
        for(short j=0; j<N_DIMS; j++){
          if(i != j){
            if( HGC_dimBreak[i] && HGC_dimBreak[j] && (dir == i || dir == j || isAll) && (j < N_DIMS-1 || runT)){
              for(short s1 = 0; s1 < DIR_BOTH; s1++){
                for(short s2 = 0; s2 < DIR_BOTH; s2++){
                  if(sign == s1 || sign == s2 || sign==DIR_BOTH) {
                    Float *hostCorner = h_ext_ghost_corner_r + (HGC_cornerGhost[OFF2SIGN(i,j,s1,s2)]/scaleT+(i<j ? 1:2)*single_corner_length)*field_length*2;
                    Float *device = d_elem+(HGC_cornerGhost[OFF2SIGN(i,j,s1,s2)]/scaleT+total_length+2*single_ghost_length+(i<j ? 1:2)*single_corner_length+ghost_vertex_length)*field_length*2;
                    cudaMemcpy(device, hostCorner, HGC_surface2D[OFF2(i,j)]/scaleT*field_length*2*sizeof(Float),
                               cudaMemcpyHostToDevice);
                    if(checkErr) checkQudaError();
                  }
                }
              }
            }
          }
        }
      }
    }
    #endif
  }
}

#endif
template<typename Float>
void PLEGMA_Field<Float>::communicateVertexGhost(short dir, ORIENTATION sign, ACTION action){
  if(comm_size() == 1) return;
  assert(Total_length()==HGC_localVolume || Total_length()==HGC_localVolume3D);
  
  if(ghost_flag < FIRST_VERTEX)
    PLEGMA_error("First vertex ghosts have not been allocated.\n");
  if(dir<-1 || dir>=N_DIMS)
    PLEGMA_error("Directions should be in [-1,%d] range with -1 all directions",N_DIMS);

  bool isAll = (dir<0) ? true:false;
  bool runT = Total_length()==HGC_localVolume;
  size_t scaleT = runT ? 1 : HGC_localL[DIM_T];

  std::vector<MsgHandle*> messages;

  if(action==START || action==DO_ALL){
    for(short i=0; i<N_DIMS; i++)
      for(short j=i+1; j<N_DIMS; j++)
	for(short k=j+1; k<N_DIMS; k++)
	  if( HGC_dimBreak[i] && HGC_dimBreak[j] && HGC_dimBreak[k] && (dir == i || dir == j || dir == k || isAll) && (k < N_DIMS-1 || runT))
	    for(short s1 = 0; s1 < DIR_BOTH; s1++)
	      for(short s2 = 0; s2 < DIR_BOTH; s2++)
		for(short s3 = 0; s3 < DIR_BOTH; s3++)
		  if(sign == s1 || sign == s2  || sign == s3 || sign==DIR_BOTH) {
		    // collecting elements from device
		    copy_vertex_to_ghost(toField2<pFloat2>(*this), i, j, k, s1, s2, s3);
		  }
    qudaStreamSynchronize(device::get_stream(0));
    if(checkErr) checkQudaError();
    for(short i=0; i<N_DIMS; i++)
      for(short j=i+1; j<N_DIMS; j++)
	for(short k=j+1; k<N_DIMS; k++)
	  if( HGC_dimBreak[i] && HGC_dimBreak[j] && HGC_dimBreak[k] && (dir == i || dir == j || dir == k || isAll) && (k < N_DIMS-1 || runT))
	    for(short s1 = 0; s1 < DIR_BOTH; s1++)
	      for(short s2 = 0; s2 < DIR_BOTH; s2++)
		for(short s3 = 0; s3 < DIR_BOTH; s3++)
		  if(sign == s1 || sign == s2  || sign == s3 || sign==DIR_BOTH) {
		    size_t nbytes = HGC_surface1D[OFF3(i,j,k)]/scaleT*field_length*2*sizeof(Float);
		    
		    Float *pointer_receive = h_ext_ghost_vertex_r + HGC_vertexGhost[OFF3SIGN(i,j,k,s1,s2,s3)]/scaleT*field_length*2;
		    Float *pointer_send = h_ext_ghost_vertex_s + HGC_vertexGhost[OFF3SIGN(i,j,k,s1,s2,s3)]/scaleT*field_length*2;
		    Float *pointer_device = d_elem + (HGC_vertexGhost[OFF3SIGN(i,j,k,s1,s2,s3)]/scaleT+total_length+single_ghost_length+single_corner_length)*field_length*2;

		    qudaMemcpy(pointer_send, pointer_device, nbytes, qudaMemcpyDeviceToHost);
		    
		    // communicating
		    int disp[N_DIMS] = {0};
		    qudaMemcpy(pointer_send, pointer_device, nbytes, qudaMemcpyDeviceToHost);
		    if(checkErr) checkQudaError();
	    
		    // communicating
		    disp[i] = (s1==DIR_PLUS) ? +1 : -1;
		    disp[j] = (s2==DIR_PLUS) ? +1 : -1;
		    disp[k] = (s3==DIR_PLUS) ? +1 : -1;	
		    messages.push_back(comm_declare_receive_displaced(pointer_receive,disp,nbytes)); 
		    comm_start(messages.back());
		    disp[i] *= -1;
		    disp[j] *= -1;
		    disp[k] *= -1;
		    messages.push_back(comm_declare_send_displaced(pointer_send,disp,nbytes));
		    disp[i] = 0; disp[j] = 0; disp[k] = 0;  
		    comm_start(messages.back());
		  }
    if(checkErr) checkQudaError();	    
  }
  if(action==FINISH || action==DO_ALL) {
    // waiting for communications
    while (! messages.empty()) {
      comm_wait(messages.back());
      comm_free(messages.back());
      messages.pop_back();
    }
    //copying to device
    if(isAll && sign==DIR_BOTH) {
      Float *hostVertex = h_ext_ghost_vertex_r;
      Float *device = d_elem+(total_length+single_ghost_length+single_corner_length)*field_length*2; 
      qudaMemcpy(device,hostVertex,Bytes_ghostVertex(),qudaMemcpyHostToDevice);
      if(checkErr) checkQudaError();
    } else {
      for(short i=0; i<N_DIMS; i++)
	for(short j=i+1; j<N_DIMS; j++)
	  for(short k=j+1; k<N_DIMS; k++)
	    if( HGC_dimBreak[i] && HGC_dimBreak[j] && HGC_dimBreak[k] && (dir == i || dir == j || dir == k || isAll) && (k < N_DIMS-1 || runT))
	      for(short s1 = 0; s1 < DIR_BOTH; s1++)
		for(short s2 = 0; s2 < DIR_BOTH; s2++)
		  for(short s3 = 0; s3 < DIR_BOTH; s3++)
		    if(sign == s1 || sign == s2 || sign == s3 || sign==DIR_BOTH) {
		      Float *hostVertex = h_ext_ghost_vertex_r + HGC_vertexGhost[OFF3SIGN(i,j,k,s1,s2,s3)]/scaleT*field_length*2;
		      Float *device = d_elem+(HGC_vertexGhost[OFF3SIGN(i,j,k,s1,s2,s3)]/scaleT+total_length+single_ghost_length+single_corner_length)*field_length*2;
		      qudaMemcpy(device, hostVertex, HGC_surface1D[OFF3(i,j,k)]/scaleT*field_length*2*sizeof(Float),
				 qudaMemcpyHostToDevice);
		      if(checkErr) checkQudaError();
		  }
    }
  }
}

template<typename Float>
void PLEGMA_Field<Float>::communicateGhost(short dir, ORIENTATION sign, GHOST_FLAG which_ghost, ACTION action){
  if(which_ghost == ALL_GHOSTS) which_ghost = ghost_flag;
  if(ghost_flag < which_ghost) {
    PLEGMA_error("Asking to communicate ghost but they have not been allocated.\n");
  }
  if(which_ghost >= FIRST_SIDE){
    communicateSideGhost(dir, sign, action);
  }
  if(which_ghost >= FIRST_CORNER){
    communicateCornerGhost(dir, sign, action);
  }
  if(which_ghost >= FIRST_VERTEX){
    communicateVertexGhost(dir, sign, action);
  }
  if(which_ghost >= SECOND_SIDE){
    communicateSecondSideGhost(dir, sign, action);
  }
  if(which_ghost >= SECOND_CORNER){
    communicateSecondCornerGhost(dir, sign, action);
  }
  if(which_ghost >= THIRD_SIDE){
    communicateThirdSideGhost(dir, sign, action);
  }
}
template<typename Float>
void PLEGMA_Field<Float>::conjugate(){
  // we have to make sure that we have the ghost
  conjugate_k(*this);
}


template<typename Float>
void PLEGMA_Field<Float>::shift(PLEGMA_Field<Float> &Fin, short dirOr){
  // we have to make sure that we have the ghost
  Fin.communicateSideGhost(dirOr%N_DIMS, dirOr<N_DIMS ? DIR_MINUS : DIR_PLUS);
  shiftField(Fin,*this,dirOr);
}

template<typename Float>
void PLEGMA_Field<Float>::shift(PLEGMA_Field<Float> &Fin, short dirOr1, short dirOr2){
  // we have to make sure that we have the ghost
  assert(dirOr1!=dirOr2);
  Fin.communicateGhost(-1, DIR_BOTH, FIRST_CORNER);
  shiftField(Fin,*this,dirOr1,dirOr2);
}

template<typename Float>
void PLEGMA_Field<Float>::shift(PLEGMA_Field<Float> &Fin, short dirOr1, short dirOr2, short dirOr3){
  // we have to make sure that we have the ghost
  assert(dirOr1!=dirOr2 && dirOr2!=dirOr3 && dirOr1!=dirOr3);
  Fin.communicateGhost(-1, DIR_BOTH, FIRST_VERTEX);
  shiftField(Fin,*this,dirOr1,dirOr2,dirOr3);
}

template<typename Float>
void PLEGMA_Field<Float>::randInit(int seed){

  randstate_ptr = new PLEGMA_RNG(seed, total_length);
  if(checkErr) checkQudaError();  
}

template<typename Float>
void PLEGMA_Field<Float>::destroy_randstate(){
  if(randstate_ptr != NULL) delete randstate_ptr;
}

template<typename Float>
void PLEGMA_Field<Float>::stochastic_Z(int n){
  this->zero_device();
  if(randstate_ptr == NULL) PLEGMA_error("Random number generator state not initialized");
  int rng_size = this->total_length;
  switch( n ){
    case 2:
      set_stochastic<Float, 2>( *randstate_ptr, *this, this->field_length, rng_size);
      break;
    case 3:
      set_stochastic<Float, 3>( *randstate_ptr, *this, this->field_length, rng_size);
      break;
    case 4:
      set_stochastic<Float, 4>( *randstate_ptr, *this, this->field_length, rng_size);
      break;
    default:
      PLEGMA_error("This value of n has not been compiled. Come here to add it");
  }
  if(checkErr) checkQudaError();
}

template<typename Float>
void PLEGMA_Field<Float>::random(DIST sampling){
  this->zero_device();
  int rng_size = this->total_length;
  if(randstate_ptr==NULL)
    randInit(time(NULL));
  set_random<Float>( *randstate_ptr, *this, this->field_length, rng_size, sampling);    
}


template<typename Float>
void PLEGMA_Field<Float>::setUnit(std::vector<int> indDiag){
  if(!isAllocDevice) PLEGMA_error("This function needs allocation on the device to work\n");
  for(int i = 0 ; i < Field_length(); i++){
    std::vector<int>::iterator it = std::find(indDiag.begin(), indDiag.end(), i);
    thrust::device_ptr<Float2<Float> > dev_ptr( (Float2<Float>*) (this->D_elem() + i*(this->Total_length())*2));
    Float2<Float> value;
    value.y=0.;
    value.x=(it != indDiag.end() )?1.:0.;
    thrust::fill(dev_ptr, dev_ptr + this->Total_length(), value);
  }
}

template<typename Float>
template<typename FloatMom>
void PLEGMA_Field<Float>::mulMomentumPhases(std::vector<FloatMom> mom, int sign){
  if(!isAllocDevice) PLEGMA_error("This function needs allocation on the device to work\n");
  if(sign != +1 && sign != -1) PLEGMA_error("Sign should be either +1 or -1\n");
  if(mom.size() != 3 && mom.size() != 4) PLEGMA_error("Momentum size vector should be either 3 or 4\n");
  if(total_length == HGC_localVolume && mom.size() != 4 ) PLEGMA_error("A 4D field needs a 4D momentum vector\n");
  if( (total_length == HGC_localVolume3D) && mom.size() != 3 ) PLEGMA_error("A 3D field needs a 3D momentum vector\n");
  int D3D4 = mom.size();
  int V = D3D4 == 3 ? HGC_localVolume3D : HGC_localVolume;
  Float2<Float> *x;
  x=(Float2<Float> *)device_malloc(V*2*sizeof(Float));
  //qudaMalloc((void**)&x, V*2*sizeof(Float));
  qudaMemset((void*) x,0,V*2*sizeof(Float));
  if(checkErr) checkQudaError();
  std::vector<Float> momF(mom.begin(), mom.end());
  createMomField(x, momF, D3D4, sign);
  for(int dof = 0; dof < field_length; dof++)
    plegma::elemWiseMul(V,(Float*) x, d_elem + dof*total_length*2);
  device_free(x);
  if(checkErr) checkQudaError();
}

template<typename FloatOut, typename FloatIn>
static void qudaCopyOrCast(PLEGMA_Field<FloatOut> &fieldOut, PLEGMA_Field<FloatIn> &fieldIn){
  assert(fieldOut.checkVolume(fieldIn));
  if(typeid(FloatIn) != typeid(FloatOut) )
    cudaCast(toField2<pFloat2>(fieldOut), toField2<pFloat2>(fieldIn));
  else
    qudaMemcpy(fieldOut.D_elem(), fieldIn.D_elem(), fieldIn.Bytes_total(), 
	       qudaMemcpyDeviceToDevice);
  checkQudaError();
}

template<typename FloatOut, typename FloatIn>
static void hostCopyOrCast(PLEGMA_Field<FloatOut> &fieldOut, PLEGMA_Field<FloatIn> &fieldIn){
  if(typeid(FloatIn) != typeid(FloatOut) )
    for(size_t i = 0; i<fieldIn.Bytes_total()/sizeof(FloatIn); i++)
      fieldOut.H_elem()[i] = (FloatOut) fieldIn.H_elem()[i];
  else
    memcpy(fieldOut.H_elem(), fieldIn.H_elem(), fieldIn.Bytes_total());
}

template<typename FloatOut>
template<typename FloatIn>
void PLEGMA_Field<FloatOut>::copy(PLEGMA_Field<FloatIn> &f, ALLOCATION_FLAG where){
  assert(this->checkVolume(f));
  if(field_length != f.Field_length()) PLEGMA_error("The d.o.f of the fields does not match\n");
  if(total_length != f.Total_length()) PLEGMA_error("The lattice points of the fields do not match\n");
  switch(where){
  case(HOST):
    if(!isAllocHost || !f.IsAllocHost() ) PLEGMA_error("Allocation flags do not match for copying\n");
    hostCopyOrCast(*this, f);
    break;
  case(DEVICE):
    if(!isAllocDevice || !f.IsAllocDevice() ) PLEGMA_error("Allocation flags do not match for copying\n");
    qudaCopyOrCast(*this, f);
    break;
  case(BOTH):
    if(!isAllocHost || !f.IsAllocHost() ) PLEGMA_error("Allocation flags do not match for copying\n");
    hostCopyOrCast(*this, f);
    if(!isAllocDevice || !f.IsAllocDevice() ) PLEGMA_error("Allocation flags do not match for copying\n");
    qudaCopyOrCast(*this, f);
    break;
  }
}

template<typename Float>
void PLEGMA_Field<Float>::applyHpropColoring4D(PLEGMA_Field<Float> &fin,PLEGMA_Hprobing &hprob, int ih, std::vector<int> indDof){
  if(total_length != HGC_localVolume || fin.Total_length() != HGC_localVolume) PLEGMA_error("Probing for now works only for 4D fields");
  if(ih >= hprob.get_NHad()) PLEGMA_error("You have exceeded the size of the Hadamard matrix");
  copy(fin,DEVICE);
  for(int i = 0 ; i < Field_length(); i++){
    std::vector<int>::iterator it = std::find(indDof.begin(), indDof.end(), i);
    if(it != indDof.end()){
      apply_hprob_coloring_4D(D_elem() + i*total_length*2, hprob.D_arrVc(), ih);
    }
  }
}

// field4D <- field3D
template<typename Float>
void PLEGMA_Field<Float>::absorb(const PLEGMA_Field3D<Float> &field, int global_it, bool forcetozero){
  if(global_it >= HGC_totalL[3]) PLEGMA_error("The global time slice you provided exceed the temporal extent\n");
  assert(field.Field_length() == this->Field_length());
  if (forcetozero == true){
    this->zero_where(allocation);
  }
  
  int my_it = global_it - HGC_procPosition[3] * HGC_localL[3];
  bool is_myIt = (my_it >= 0) && ( my_it < HGC_localL[3] );

  size_t V4 = HGC_localVolume*2;
  size_t V3 = HGC_localVolume3D*2;
  { 
    Float2<Float> *tempquda=(Float2<Float> *)device_malloc(V3 * sizeof(Float));
    PLEGMA_memcpy(tempquda,tempquda,V3 * sizeof(Float),qudaMemcpyDeviceToDevice);
    device_free(tempquda);
  }
  if(not is_myIt) return;
  
  Float *pointer_src = NULL;
  Float *pointer_dst = NULL;
  for(int i = 0; i < this->Field_length(); i++) {
    pointer_src = (field.D_elem() + i*V3);
    pointer_dst = (this->D_elem() + i*V4 + my_it*V3);
    PLEGMA_memcpy(pointer_dst, pointer_src, V3 * sizeof(Float), qudaMemcpyDeviceToDevice);
  }
  checkQudaError();
}

template<typename Float>
void PLEGMA_Field<Float>::writeLIME(std::string filename, bool unloadFromDev) const{
  if(total_length != HGC_localVolume) PLEGMA_error("Writing of 3D fields is not supported");
  FILE *fid;
  LimeWriter *limewriter = (LimeWriter*)NULL;
  if(unloadFromDev) unload();
  if(comm_rank() == 0){
    fid=fopen(filename.c_str(),"w");
    if(fid==NULL) PLEGMA_error("Error opening file for writing: %s\n", filename.c_str());
    limewriter = limeCreateWriter(fid);
    if(limewriter==(LimeWriter*)NULL) PLEGMA_error("Could not create limeWriter");
    std::string xlf_message = getDateAndTime(); // More xlf-info can be added
    write_lime_header(limewriter,"xlf-info",xlf_message,1,1);
    std::ostringstream oss;
    oss << lime_version_header() << "<field>" << Field_name() << "</field>\n" << "<precision>" <<  Precision()*8 << "</precision>\n";
    oss << "<dof>" << field_length << "</dof>\n";
    std::vector<std::string> xyzt = {"x","y","z","t"};
    for(int i = 0 ; i < N_DIMS; i++) oss << "<l" << xyzt[i] << ">" << HGC_totalL[i] << "</l" << xyzt[i] << ">\n";
    oss << "</ildgFormat>";
    write_lime_header(limewriter,"ildg-format",oss.str(),1,0);
  }
  write_binary_to_lime(filename,fid,limewriter,h_elem,field_length);
  limeDestroyWriter(limewriter);
}

template<typename Float>
void PLEGMA_Field<Float>::readLIME(std::string filename, bool loadToDev){
  int precRead=0, dofRead=0;

  FILE *fid = NULL;
  LimeReader *limereader = NULL;
  if(comm_rank() == 0){
    fid=fopen(filename.c_str(),"r");
    if(fid==NULL) PLEGMA_error("Error opening file for reading: %s\n", filename.c_str());
    if ((limereader = limeCreateReader(fid))==NULL) PLEGMA_error("Could not create limeReader");
    read_lime_header(limereader,precRead,dofRead);
  }
  comm_broadcast(&precRead,sizeof(int));
  comm_broadcast(&dofRead,sizeof(int));
  if(precRead != Precision()) PLEGMA_error("PLEGMA field precision %d != %d precision read from LIME",Precision(),precRead);
  if(!isAllocHost) PLEGMA_error("Host memory should be allocated to read data from lime");
  if(dofRead > 0 && dofRead != field_length) PLEGMA_error("PLEGMA field dof %d != %d dof read from LIME", field_length, dofRead);
  read_binary_from_lime(filename,fid,limereader,h_elem,field_length);
  // 紧跟在 read_binary_from_lime(...) 之后，加这个调试块
if (comm_rank() == 0) {
  const size_t vol  = HGC_localVolume;                  // 本 MPI rank 的格点数
  const int    dof  = field_length;                     // 每个格点的自由度(含方向、颜色等)，每个自由度是复数
  const size_t ncmp = (size_t)dof * vol * 2;            // *2 是 re/im

  // 1) 抽样打印：第 0 个格点的前几个自由度
  for (int s = 0; s < std::min(dof, 4); ++s) {
    size_t base = ((size_t)s * vol + 0) * 2;            // site=0
    double re = (double)h_elem[base + 0];
    double im = (double)h_elem[base + 1];
    PLEGMA_printf("LIME sample site=0 dof=%d : (% .6e, % .6e)\n", s, re, im);
  }

  // 2) 简单统计：min/max/非零个数
  double minv =  std::numeric_limits<double>::infinity();
  double maxv = -std::numeric_limits<double>::infinity();
  size_t nz = 0;
  for (size_t i = 0; i < ncmp; ++i) {
    double v = (double)h_elem[i];
    if (v != 0.0) ++nz;
    if (v < minv) minv = v;
    if (v > maxv) maxv = v;
  }
  PLEGMA_DBG_PRINTF("[DEBUG] elems=%zu, nonzeros=%zu (%.3f%%), min=% .6e, max=% .6e\n",
        ncmp, nz, 100.0 * (double)nz / (double)ncmp, minv, maxv);

}

  if(comm_rank() == 0){
    limeDestroyReader(limereader);
    fclose(fid);
  }
  if(loadToDev) if(isAllocDevice) load();
}

template<typename Float>
std::string PLEGMA_Field<Float>::
fill_H5_shapes(std::vector<hsize_t> &shape, std::vector<hsize_t> &lshape, std::vector<hsize_t> &start) const{
  std::string descr = "shape: ";

  // Field shape
  if(!this->site_shape.empty()) {
    descr += "/" + field_name;
    for(auto s : this->site_shape) {
      shape.push_back(s);
      lshape.push_back(s);
      start.push_back(0);    
    }
  }
  
  if(total_length == HGC_localVolume3D) {
    descr += "/z/y/x";
    // Volume
    for(int i=N_DIMS-2; i>=0; i--) {
      shape.push_back(HGC_totalL[i]);
      lshape.push_back(HGC_localL[i]);
      start.push_back(HGC_procPosition[i]*HGC_localL[i]);
    }
    if(not includesActiveTimeSlice()) lshape[0]=0;
  } else {
    descr += "/t/z/y/x";
    // Volume
    for(int i=N_DIMS-1; i>=0; i--) {
      shape.push_back(HGC_totalL[i]);
      lshape.push_back(HGC_localL[i]);
      start.push_back(HGC_procPosition[i]*HGC_localL[i]);
    }
  }

  //re-im
  descr += "/re-im";
  shape.push_back(2);
  lshape.push_back(2);
  start.push_back(0);

  return descr;
}


template<typename Float>
void PLEGMA_Field<Float>::writeHDF5(std::string filename, bool unloadFromDev) const{
  if(total_length != HGC_localVolume && total_length != HGC_localVolume3D)
    PLEGMA_error("Writing of 3D fields is not supported");
  assert(isAllocHost);
  if(unloadFromDev) unload();
  std::vector<hsize_t> shape, lshape, start;
  std::string descr = fill_H5_shapes(shape, lshape, start);

  std::string dataset = "data"; // default name
  
  // checking if dataset name provided in filename
  // NOTE: use '/' at the end of filename to use default name
  size_t ext = filename.rfind(".h5");
  if(ext + 3 < filename.length() && filename[ext+3] == '/') {
    size_t last = filename.rfind("/");
    if(last + 1 < filename.length()) {
      dataset = filename.substr(last+1);
      filename = filename.substr(0, last+1);
    }
  }

  HDF5 writer(filename, HGC_fullComm);

  writer.write_dataset(dataset, h_elem, shape, lshape, start);
  writer.write_attribute(dataset, "description", descr);
}

template<typename Float>
void PLEGMA_Field<Float>::absorbTimeslice(PLEGMA_Field<Float> &srcfield, int global_it, bool forcetozero){
  if(!this->isAllocDevice) PLEGMA_error("This function needs allocation on the device to work\n");
  if(!srcfield.IsAllocDevice()) PLEGMA_error("This function needs allocation of input field on the device to work\n");
  
  if(global_it >= HGC_totalL[3]) PLEGMA_error("The global time slice you provided exceed the temporal extent\n");
  if( this->field_name.compare(srcfield.Field_name()) != 0) PLEGMA_error("Fields types does not match %s %s \n",this->field_name.c_str(),srcfield.Field_name().c_str());

  //check dimensions
  
  int my_it = global_it - comm_coord(3) * HGC_localL[3];
  bool is_myIt = (my_it >= 0) && ( my_it < HGC_localL[3] );
  int V3 = HGC_localVolume/HGC_localL[3];
  int V4 = HGC_localVolume;
  Float *pointer_src = NULL;
  Float *pointer_dst = NULL;

  static bool init_absorbTimeslice = false;

  if (!init_absorbTimeslice) {
    Float2<Float> *tempquda=(Float2<Float> *)device_malloc(V3*2 * sizeof(Float));
    PLEGMA_memcpy(tempquda, tempquda, V3*2 * sizeof(Float), qudaMemcpyDeviceToDevice);
    device_free(tempquda);
    init_absorbTimeslice=true;
  }


  for(int i = 0 ; i < this->field_length; i++){
    if( forcetozero ){
      qudaMemset( this->d_elem + i*V4*2, 0, V4*2*sizeof(Float));
    }
    if(is_myIt){
      pointer_dst = (this->d_elem + i*V4*2 + my_it*V3*2);
      pointer_src = (srcfield.D_elem() + i*V4*2 + my_it*V3*2);
      PLEGMA_memcpy(pointer_dst, pointer_src, V3*2 * sizeof(Float), qudaMemcpyDeviceToDevice);
    }
  }
  comm_barrier();
  checkQudaError();
}


template<typename Float>
void PLEGMA_Field<Float>::TrFmunuSu3FmunuSu3(PLEGMA_Fmunu<Float> &Fl, std::pair<int,int> munu_l, PLEGMA_Su3field<Float> &Wl,
					PLEGMA_Fmunu<Float> &Fr, std::pair<int,int> munu_r,
					PLEGMA_Su3field<Float> &Wr){
  traceMulFmunuSu3FmunuSu3_k(*this,Fl,munu_l,Wl,Fr,munu_r,Wr);
}
template<typename Float>
void PLEGMA_Field<Float>::trPmunu(PLEGMA_Gauge<Float> &gauge, std::pair<int,int> munu){
  gauge.communicateSideGhost();
  trPmunu_k(*this,gauge,munu);
}

template<typename Float>
void PLEGMA_Field<Float>::SU3Trace(PLEGMA_Su3field<Float> &su3field){
  SU3Trace_k(*this,su3field);
}

template<typename Float>
Float PLEGMA_Field<Float>::norm(){
  return cuBLAS::norm(total_length*field_length, d_elem, HGC_fullComm);
}

template<typename Float>
void PLEGMA_Field<Float>::scale(Float val){
  if(!isAllocDevice) PLEGMA_error("This function needs allocation on the device to work\n");
  cuBLAS::scal(field_length*total_length, val, d_elem);
}

template<typename Float>
void PLEGMA_Field<Float>::cscale(std::complex<Float> val){
  if(!isAllocDevice) PLEGMA_error("This function needs allocation on the device to work\n");
  cuBLAS::cscal(field_length*total_length, reinterpret_cast<Float(&)[2]>(val), d_elem);
}

template<typename Float>
void PLEGMA_Field<Float>::add(PLEGMA_Field<Float> &Fin, std::complex<Float> alpha){
  if(field_length != Fin.Field_length()) PLEGMA_error("The d.o.f of the fields do not match\n");
  if(total_length != Fin.Total_length()) PLEGMA_error("The lattice points of the fields do not match\n");
  Float a[2]; a[0]=alpha.real(); a[1]=alpha.imag();
  cuBLAS::axpy(total_length*field_length, a, Fin.D_elem(), d_elem);
}

template class PLEGMA_Field<float>;
template class PLEGMA_Field<double>;
// Forcing initialization of the following cases
template void PLEGMA_Field<float>::copy<float>(PLEGMA_Field<float> &f, ALLOCATION_FLAG where);
template void PLEGMA_Field<float>::copy<double>(PLEGMA_Field<double> &f, ALLOCATION_FLAG where);
template void PLEGMA_Field<double>::copy<float>(PLEGMA_Field<float> &f, ALLOCATION_FLAG where);
template void PLEGMA_Field<double>::copy<double>(PLEGMA_Field<double> &f, ALLOCATION_FLAG where);
template void PLEGMA_Field<float>::mulMomentumPhases<int>(std::vector<int> mom, int sign);
template void PLEGMA_Field<float>::mulMomentumPhases<float>(std::vector<float> mom, int sign);
template void PLEGMA_Field<float>::mulMomentumPhases<double>(std::vector<double> mom, int sign);
template void PLEGMA_Field<double>::mulMomentumPhases<int>(std::vector<int> mom, int sign);
template void PLEGMA_Field<double>::mulMomentumPhases<float>(std::vector<float> mom, int sign);
template void PLEGMA_Field<double>::mulMomentumPhases<double>(std::vector<double> mom, int sign);

// field3D <- field4D
template<typename Float>
void PLEGMA_Field3D<Float>::absorb(const PLEGMA_Field<Float> &field, int global_it, bool broadcast){
  if(global_it >= HGC_totalL[3]) PLEGMA_error("The global time slice you provided exceed the temporal extent\n");
  assert(field.Field_length() == this->Field_length());
  int my_it = global_it - HGC_procPosition[3] * HGC_localL[3];
  this->activeTimeSlice = (my_it >= 0) && ( my_it < HGC_localL[3] );
  size_t V3 = HGC_localVolume3D*2;
  size_t V4 = HGC_localVolume*2;
  Float *pointer_src = NULL;
  Float *pointer_dst = NULL;

  static bool init_absorb_vec3D_vec4D = false;
  if (!init_absorb_vec3D_vec4D) 
  {

    Float2<Float> *tmpquda=(Float2<Float> *)device_malloc(V3 * sizeof(Float));
    Float *tmphost=(Float*)malloc(sizeof(Float)*V3);
    if (broadcast ==true){
      PLEGMA_memcpy(tmphost, tmpquda, V3 * sizeof(Float), qudaMemcpyDeviceToHost);
      PLEGMA_memcpy(tmpquda, tmphost, V3 * sizeof(Float), qudaMemcpyHostToDevice);
    }
    PLEGMA_memset(tmpquda, 0, V3 * sizeof(Float));
    PLEGMA_memcpy(tmpquda, tmpquda, V3 * sizeof(Float), qudaMemcpyDeviceToDevice);
    device_free(tmpquda);
    free(tmphost);
    init_absorb_vec3D_vec4D=true;
  }


  for(int i = 0; i < this->Field_length(); i++) {
    pointer_dst = (this->D_elem() + i*V3);
    if(this->activeTimeSlice) {
      pointer_src = (field.D_elem() + i*V4 + my_it*V3);
      PLEGMA_memcpy(pointer_dst, pointer_src, V3 * sizeof(Float), qudaMemcpyDeviceToDevice);
    }
    if (broadcast == true){
      int time_rank=global_it/HGC_localL[3];
      Float *temp=(Float *)malloc(sizeof(Float)*V3);
      PLEGMA_memcpy(temp, pointer_dst, V3* sizeof(Float), qudaMemcpyDeviceToHost);
      MPI_Bcast(temp, V3 , MPI_Type<Float>(), time_rank, HGC_timeComm);
      PLEGMA_memcpy(pointer_dst, temp, V3* sizeof(Float), qudaMemcpyHostToDevice);
      free(temp);
    }
    if (broadcast == false && !(this->activeTimeSlice)){
      PLEGMA_memset(pointer_dst, 0, V3 * sizeof(Float));
    }
  }
  checkQudaError();
}


template<typename Float>
std::complex<Float> PLEGMA_Field3D<Float>::dot(PLEGMA_Field3D<Float> &fieldIn){
  // TODO: need to think about appropriate communicator
  if (HGC_localVolume != HGC_totalVolume)
    PLEGMA_warning("3D Vector dot might not work with multiple MPI ranks\n");
  return cuBLAS::dot(this->total_length*this->field_length, this->d_elem, fieldIn.D_elem(), HGC_fullComm);
}

	template class PLEGMA_Field3D<float>;
template class PLEGMA_Field3D<double>;
