#include <PLEGMA_kernel_utils.cuh>
#include <PLEGMA_projectors.cuh>
#include <PLEGMA_Vector.h>
#include <PLEGMA_seqSourceNucleon.cuh>

// Fixed source and sink coefficients, including the original source sign.
#ifdef PLEGMA_NUCLEON_3PF_FIX_SINK
static const __device__ short int NtoN_indices[16][4] = {0,1,0,1,
                                                         0,1,1,0,
                                                         0,1,2,3,
                                                         0,1,3,2,
                                                         1,0,0,1,
                                                         1,0,1,0,
                                                         1,0,2,3,
                                                         1,0,3,2,
                                                         2,3,0,1,
                                                         2,3,1,0,
                                                         2,3,2,3,
                                                         2,3,3,2,
                                                         3,2,0,1,
                                                         3,2,1,0,
                                                         3,2,2,3,
                                                         3,2,3,2};
static const __device__ float NtoN_values[16] = {-1,1,-1,1,1,-1,1,-1,-1,1,-1,1,1,-1,1,-1};
#endif

using namespace plegma;

// The original overloads use the fixed C*gamma5 coefficient table.
template<typename FloatC, typename FloatA, typename FloatB, bool isTwoPropDiff, int c_nu, int c_c2>
__device__ void contractNucleonSeqSource(vector2<FloatC>& vec, propTex<FloatA>& prop1, propTex<FloatB>& prop2, WHICHPROJECTOR proj, WHICHPARTICLE particle){
#ifdef PLEGMA_NUCLEON_3PF_FIX_SINK
  size_t sid = blockIdx.x*blockDim.x + threadIdx.x;
  if(sid >= vec.volume()) return;
  const Float2<float> (*pr)[8];
  const short int (*prInd)[8][2];
  if(particle == PROTON){
    pr = (Float2<float> (*)[8]) projTmP;
    prInd = projIndTmP;
  }
  else if(particle == NEUTRON){
    pr = (Float2<float> (*)[8]) projTmM;
    prInd = projIndTmM;
  }
  else{
    printf("Error: You can use only PROTON or NEUTRON\n");
    asm("trap;");
  }

#ifdef PLEGMA_SCATTERING_CONTRACTIONS
  const Float2<float> (*prscatt);
  const short int (*prIndscatt)[2];
  prscatt = (Float2<float> (*))projScatt;
  prIndscatt = projIndScatt;
#endif

  Float2<FloatA> P[N_SPINS][N_SPINS][N_COLS][N_COLS];
  Float2<FloatB> P2[N_SPINS][N_SPINS][N_COLS][N_COLS];
  Float2<FloatC> spinor[N_SPINS][N_COLS];
  for(short mu = 0; mu < N_SPINS; mu++)
    for(short cc = 0; cc < N_COLS; cc++)
      spinor[mu][cc] = 0.;

  prop1.get(P,sid);
  if(isTwoPropDiff) prop2.get(P2, sid);

  #pragma unroll
  for(short cc1 = 0 ; cc1 < 6 ; cc1++){
    short c1 = eps[cc1][0];
    short c2 = eps[cc1][1];
    short c3 = eps[cc1][2];
    #pragma unroll
    for(short cc2 = 0 ; cc2 < 6 ; cc2++){
      short c1p = eps[cc2][0];
      short c2p = eps[cc2][1];
      short c3p = eps[cc2][2];
      if(c3p == c_c2)
        #pragma unroll
	for(short idx = 0 ; idx < 16 ; idx++){
	  short mu = NtoN_indices[idx][0];
	  short nu = NtoN_indices[idx][1];
	  short ku = NtoN_indices[idx][2];
	  short lu = NtoN_indices[idx][3];
          if (proj<8){
          #pragma unroll
          for(short nz = 0; nz < 8; nz++){
	    int b = prInd[proj][nz][0];
	    int a = prInd[proj][nz][1];
	    Float2<FloatC> factor = (-1)*sgn_eps[cc1]*sgn_eps[cc2]*NtoN_values[idx]*pr[proj][nz];
	    if(!isTwoPropDiff){
	      if(lu == c_nu){
	        spinor[nu][c3] += factor * P[mu][b][c1][c1p] * P[a][ku][c2][c2p];
		spinor[nu][c3] += factor * P[mu][ku][c1][c1p] * P[a][b][c2][c2p];
	      }
	    }
	    else
#pragma unroll
	      for(short gu = 0 ; gu < 4 ; gu++){
                if( mu == gu && b == c_nu ) spinor[gu][c3] += factor * P2[nu][lu][c1][c1p] * P[a][ku][c2][c2p];
                if( mu == gu && ku == c_nu ) spinor[gu][c3] += factor * P2[nu][lu][c1][c1p] * P[a][b][c2][c2p];
                if( a == gu && b == c_nu ) spinor[gu][c3] += factor * P2[nu][lu][c1][c1p] * P[mu][ku][c2][c2p];
                if( a == gu && ku == c_nu ) spinor[gu][c3] += factor * P2[nu][lu][c1][c1p] * P[mu][b][c2][c2p];
	      }
	  }
	  }
	  else{
#ifdef PLEGMA_SCATTERING_CONTRACTIONS
          int b = prIndscatt[proj][0];
          int a = prIndscatt[proj][1];
          Float2<FloatC> factor = (-1)*sgn_eps[cc1]*sgn_eps[cc2]*NtoN_values[idx]*prscatt[proj];
          if(!isTwoPropDiff){
            if(lu == c_nu){
              spinor[nu][c3] += factor * P[mu][b][c1][c1p] * P[a][ku][c2][c2p];
              spinor[nu][c3] += factor * P[mu][ku][c1][c1p] * P[a][b][c2][c2p];
            }
          }
          else
#pragma unroll
            for(short gu = 0 ; gu < 4 ; gu++){
              if( mu == gu && b == c_nu ) spinor[gu][c3] += factor * P2[nu][lu][c1][c1p] * P[a][ku][c2][c2p];
              if( mu == gu && ku == c_nu ) spinor[gu][c3] += factor * P2[nu][lu][c1][c1p] * P[a][b][c2][c2p];
              if( a == gu && b == c_nu ) spinor[gu][c3] += factor * P2[nu][lu][c1][c1p] * P[mu][ku][c2][c2p];
              if( a == gu && ku == c_nu ) spinor[gu][c3] += factor * P2[nu][lu][c1][c1p] * P[mu][b][c2][c2p];
            }
#endif
	  }

      }}}
  vec.set(spinor, sid);
#endif
}

template<typename FloatC, typename FloatA, typename FloatB, bool isTwoPropDiff, int c_nu>
__device__ void contractNucleonSeqSource(vector2<FloatC>& vec, propTex<FloatA>& prop1, propTex<FloatB>& prop2, WHICHPROJECTOR proj, WHICHPARTICLE particle, int c_c2){
  switch(c_c2){
  case(0):contractNucleonSeqSource<FloatC,FloatA,FloatB,isTwoPropDiff,c_nu,0>(vec,prop1,prop2,proj,particle);break;
  case(1):contractNucleonSeqSource<FloatC,FloatA,FloatB,isTwoPropDiff,c_nu,1>(vec,prop1,prop2,proj,particle);break;
  case(2):contractNucleonSeqSource<FloatC,FloatA,FloatB,isTwoPropDiff,c_nu,2>(vec,prop1,prop2,proj,particle);break;
  }
}

template<typename FloatC, typename FloatA, typename FloatB, bool isTwoPropDiff>
__device__ void contractNucleonSeqSource(vector2<FloatC>& vec, propTex<FloatA>& prop1, propTex<FloatB>& prop2, WHICHPROJECTOR proj, WHICHPARTICLE particle, int c_nu, int c_c2){
  switch(c_nu){
  case(0):contractNucleonSeqSource<FloatC,FloatA,FloatB,isTwoPropDiff,0>(vec,prop1,prop2,proj,particle,c_c2);break;
  case(1):contractNucleonSeqSource<FloatC,FloatA,FloatB,isTwoPropDiff,1>(vec,prop1,prop2,proj,particle,c_c2);break;
  case(2):contractNucleonSeqSource<FloatC,FloatA,FloatB,isTwoPropDiff,2>(vec,prop1,prop2,proj,particle,c_c2);break;
  case(3):contractNucleonSeqSource<FloatC,FloatA,FloatB,isTwoPropDiff,3>(vec,prop1,prop2,proj,particle,c_c2);break;
  }
}

template<typename FloatC, typename FloatA, typename FloatB>
__global__ void contractNucleonSeqSourceFixed_kernel(vector2<FloatC> vec, propTex<FloatA> prop1, propTex<FloatB> prop2, WHICHPROJECTOR proj, WHICHPARTICLE particle, bool isTwoPropDiff, int c_nu, int c_c2){
  if(isTwoPropDiff) contractNucleonSeqSource<FloatC,FloatA,FloatB,true>(vec,prop1,prop2,proj,particle,c_nu,c_c2);
  else contractNucleonSeqSource<FloatC,FloatA,FloatB,false>(vec,prop1,prop2,proj,particle,c_nu,c_c2);
}

template<typename FloatC, typename FloatA, typename FloatB>
static void contractNucleonSeqSource(vector2<FloatC> &vec, propTex<FloatA>& prop1, propTex<FloatB>& prop2, WHICHPROJECTOR proj, WHICHPARTICLE particle, bool isTwoPropDiff, int c_nu, int c_c2){
  ProfileStruct ps(vec.volume());
  tuneAndRun(ps,"contractNucleonSeqSource", contractNucleonSeqSourceFixed_kernel<FloatC,FloatA,FloatB>, vec, prop1, prop2, proj, particle, isTwoPropDiff, c_nu, c_c2);
  checkQudaError();
}

template<typename FloatC, typename FloatA>
void contractNucleonSeqSource(vector2<FloatC> vec, propTex<FloatA>& prop1,WHICHPROJECTOR proj, WHICHPARTICLE particle, int c_nu, int c_c2){
#ifdef PLEGMA_NUCLEON_3PF_FIX_SINK
  propTex<FloatA>& prop2 = prop1;
  contractNucleonSeqSource(vec, prop1,prop2, proj,particle,  false, c_nu, c_c2);
#else
  PLEGMA_error("You must enable PLEGMA_NUCLEON_3PF_FIX_SINK");
#endif
}

template<typename FloatC, typename FloatA, typename FloatB>
void contractNucleonSeqSource(vector2<FloatC> vec, propTex<FloatA>& prop1, propTex<FloatB>& prop2,WHICHPROJECTOR proj, WHICHPARTICLE particle, int c_nu, int c_c2){
#ifdef PLEGMA_NUCLEON_3PF_FIX_SINK
  contractNucleonSeqSource(vec, prop1, prop2, proj,particle,  true, c_nu, c_c2);
#else
  PLEGMA_error("You must enable PLEGMA_NUCLEON_3PF_FIX_SINK");
#endif
}

template void contractNucleonSeqSource<float,float>(vector2<float> vec, propTex<float>& prop1, WHICHPROJECTOR proj, WHICHPARTICLE particle, int c_nu, int c_c2);
template void contractNucleonSeqSource<double,double>(vector2<double> vec, propTex<double>& prop1, WHICHPROJECTOR proj, WHICHPARTICLE particle, int c_nu, int c_c2);


template void contractNucleonSeqSource<float,float,float>(vector2<float> vec, propTex<float>& prop1, propTex<float>& prop2,WHICHPROJECTOR proj, WHICHPARTICLE particle, int c_nu, int c_c2);
template void contractNucleonSeqSource<double,double,double>(vector2<double> vec, propTex<double>& prop1, propTex<double>& prop2,WHICHPROJECTOR proj, WHICHPARTICLE particle, int c_nu, int c_c2);

// Reference table for C*gamma_x at the sink and C*gamma5 at the source.
#if 0
static const __device__ short int NtoN_indices[16][4] ={
                                                              0,0,0,1,//Cgx*Cg5
                                                              0,0,1,0,
                                                              0,0,2,3,
                                                              0,0,3,2,
                                                              1,1,0,1,
                                                              1,1,1,0,
                                                              1,1,2,3,
                                                              1,1,3,2,
                                                              2,2,0,1,
                                                              2,2,1,0,
                                                              2,2,2,3,
                                                              2,2,3,2,
                                                              3,3,0,1,
                                                              3,3,1,0,
                                                              3,3,2,3,
                                                              3,3,3,2};
static const __device__ float NtoN_values[16][2] = {{0,1},{0,-1},{0,1},{0,-1},//Cgx*Cg5
                                                            {0,-1},{0,1},{0,-1},{0,1},
                                                            {0,-1},{0,1},{0,-1},{0,1},
                                                            {0,1},{0,-1},{0,1},{0,-1}};


#endif

// Configurable source and sink gamma matrices use a separate tuning entry.
template<typename FloatC, typename FloatA, typename FloatB, bool isTwoPropDiff, int c_nu, int c_c2>
__device__ void contractNucleonSeqSource(vector2<FloatC>& vec, propTex<FloatA>& prop1, propTex<FloatB>& prop2, GAMMAS_SCATT gamma_source, GAMMAS_SCATT gamma_sink, WHICHPROJECTOR proj, WHICHPARTICLE particle){
#ifdef PLEGMA_NUCLEON_3PF_FIX_SINK
  size_t sid = blockIdx.x*blockDim.x + threadIdx.x;
  if(sid >= vec.volume()) return;
  const auto* pr = particle == PROTON ? projTmP : projTmM;
  const auto* prInd = particle == PROTON ? projIndTmP : projIndTmM;
  const bool openSpin = proj >= P_00;
  const int projectorTerms = openSpin ? 1 : 8;

  Float2<FloatA> P[N_SPINS][N_SPINS][N_COLS][N_COLS];
  Float2<FloatB> P2[N_SPINS][N_SPINS][N_COLS][N_COLS];
  Float2<FloatC> spinor[N_SPINS][N_COLS];
  for(short mu = 0; mu < N_SPINS; mu++)
    for(short cc = 0; cc < N_COLS; cc++)
      spinor[mu][cc] = 0.;

  prop1.get(P,sid);
  if(isTwoPropDiff) prop2.get(P2, sid);

  #pragma unroll
  for(short cc1 = 0 ; cc1 < 6 ; cc1++){
    short c1 = eps[cc1][0];
    short c2 = eps[cc1][1];
    short c3 = eps[cc1][2];
    #pragma unroll
    for(short cc2 = 0 ; cc2 < 6 ; cc2++){
      short c1p = eps[cc2][0];
      short c2p = eps[cc2][1];
      short c3p = eps[cc2][2];
      if (c3p != c_c2) continue;
      const int colorSign = -sgn_eps[cc1] * sgn_eps[cc2];

      #pragma unroll
      for (int idx_source = 0; idx_source < 4; ++idx_source) {
        const int ku = gammaInd_scatt[gamma_source][idx_source][0];
        const int lu = gammaInd_scatt[gamma_source][idx_source][1];
        const auto& gi = gamma_scatt[gamma_source][idx_source];
        #pragma unroll
        for (int idx_sink = 0; idx_sink < 4; ++idx_sink) {
          const int mu = gammaInd_scatt[gamma_sink][idx_sink][0];
          const int nu = gammaInd_scatt[gamma_sink][idx_sink][1];
          const auto& gf = gamma_scatt[gamma_sink][idx_sink];
          // The source matrix is already in the contraction convention.
          const Float2<FloatC> gammaFactor(
              gf[0] * gi[0] - gf[1] * gi[1],
              gf[0] * gi[1] + gf[1] * gi[0]);

          for (int nz = 0; nz < projectorTerms; ++nz) {
            int a, b;
            Float2<float> projection;
#ifdef PLEGMA_SCATTERING_CONTRACTIONS
            if (openSpin) {
              b = projIndScatt[proj][0];
              a = projIndScatt[proj][1];
              projection = Float2<float>(projScatt[proj][0], projScatt[proj][1]);
            } else
#endif
            {
              b = prInd[proj][nz][0];
              a = prInd[proj][nz][1];
              projection = Float2<float>(pr[proj][nz][0], pr[proj][nz][1]);
            }
            const auto factor = gammaFactor * colorSign * projection;
            if (!isTwoPropDiff) {
              // The active line is the only quark of its flavor.
              if (lu == c_nu) {
                spinor[nu][c3] += factor * P[mu][b][c1][c1p] * P[a][ku][c2][c2p];
                spinor[nu][c3] += factor * P[mu][ku][c1][c1p] * P[a][b][c2][c2p];
              }
            } else {
              // The current can act on either of the two like-flavor quarks.
              if (b == c_nu)
                spinor[mu][c3] += factor * P2[nu][lu][c1][c1p] * P[a][ku][c2][c2p];
              if (ku == c_nu)
                spinor[mu][c3] += factor * P2[nu][lu][c1][c1p] * P[a][b][c2][c2p];
              if (b == c_nu)
                spinor[a][c3] += factor * P2[nu][lu][c1][c1p] * P[mu][ku][c2][c2p];
              if (ku == c_nu)
                spinor[a][c3] += factor * P2[nu][lu][c1][c1p] * P[mu][b][c2][c2p];
            }
          }
        }
      }
    }
  }
  vec.set(spinor, sid);
#endif
}

template<typename FloatC, typename FloatA, typename FloatB, bool isTwoPropDiff, int c_nu>
__device__ void contractNucleonSeqSource(vector2<FloatC>& vec, propTex<FloatA>& prop1, propTex<FloatB>& prop2, GAMMAS_SCATT gamma_source, GAMMAS_SCATT gamma_sink,  WHICHPROJECTOR proj, WHICHPARTICLE particle, int c_c2){
  switch(c_c2){
  case(0):contractNucleonSeqSource<FloatC,FloatA,FloatB,isTwoPropDiff,c_nu,0>(vec,prop1,prop2,gamma_source,gamma_sink,proj,particle);break;
  case(1):contractNucleonSeqSource<FloatC,FloatA,FloatB,isTwoPropDiff,c_nu,1>(vec,prop1,prop2,gamma_source,gamma_sink,proj,particle);break;
  case(2):contractNucleonSeqSource<FloatC,FloatA,FloatB,isTwoPropDiff,c_nu,2>(vec,prop1,prop2,gamma_source,gamma_sink,proj,particle);break;
  }
}

template<typename FloatC, typename FloatA, typename FloatB, bool isTwoPropDiff>
__device__ void contractNucleonSeqSource(vector2<FloatC>& vec, propTex<FloatA>& prop1, propTex<FloatB>& prop2, GAMMAS_SCATT gamma_source, GAMMAS_SCATT gamma_sink, WHICHPROJECTOR proj, WHICHPARTICLE particle, int c_nu, int c_c2){
  switch(c_nu){
  case(0):contractNucleonSeqSource<FloatC,FloatA,FloatB,isTwoPropDiff,0>(vec,prop1,prop2,gamma_source,gamma_sink,proj,particle,c_c2);break;
  case(1):contractNucleonSeqSource<FloatC,FloatA,FloatB,isTwoPropDiff,1>(vec,prop1,prop2,gamma_source,gamma_sink,proj,particle,c_c2);break;
  case(2):contractNucleonSeqSource<FloatC,FloatA,FloatB,isTwoPropDiff,2>(vec,prop1,prop2,gamma_source,gamma_sink,proj,particle,c_c2);break;
  case(3):contractNucleonSeqSource<FloatC,FloatA,FloatB,isTwoPropDiff,3>(vec,prop1,prop2,gamma_source,gamma_sink,proj,particle,c_c2);break;
  }
}

template<typename FloatC, typename FloatA, typename FloatB>
__global__ void contractNucleonSeqSource_kernel(vector2<FloatC> vec, propTex<FloatA> prop1, propTex<FloatB> prop2, GAMMAS_SCATT gamma_source, GAMMAS_SCATT gamma_sink, WHICHPROJECTOR proj, WHICHPARTICLE particle, bool isTwoPropDiff, int c_nu, int c_c2){
  if(isTwoPropDiff) contractNucleonSeqSource<FloatC,FloatA,FloatB,true>(vec,prop1,prop2,gamma_source,gamma_sink,proj,particle,c_nu,c_c2);
  else contractNucleonSeqSource<FloatC,FloatA,FloatB,false>(vec,prop1,prop2,gamma_source,gamma_sink,proj,particle,c_nu,c_c2);
}

template<typename FloatC, typename FloatA, typename FloatB>
static void contractNucleonSeqSource(vector2<FloatC> &vec, propTex<FloatA>& prop1, propTex<FloatB>& prop2, GAMMAS_SCATT gamma_source, GAMMAS_SCATT gamma_sink, WHICHPROJECTOR proj, WHICHPARTICLE particle, bool isTwoPropDiff, int c_nu, int c_c2){
  if (particle != PROTON && particle != NEUTRON)
    PLEGMA_error("The nucleon sequential source requires PROTON or NEUTRON");
  if (proj < P4_P || proj > P_33)
    PLEGMA_error("Invalid nucleon sequential-source projector: %d", static_cast<int>(proj));
#ifndef PLEGMA_SCATTERING_CONTRACTIONS
  if (proj >= P_00)
    PLEGMA_error("Open-spin projectors require PLEGMA_SCATTERING_CONTRACTIONS");
#endif
  if (c_nu < 0 || c_nu >= N_SPINS || c_c2 < 0 || c_c2 >= N_COLS)
    PLEGMA_error("Invalid nucleon sequential-source spin/color: %d/%d", c_nu, c_c2);
  constexpr int gammaCount = sizeof(gamma_scatt) / sizeof(gamma_scatt[0]);
  if (gamma_source < 0 || gamma_source >= gammaCount ||
      gamma_sink < 0 || gamma_sink >= gammaCount)
    PLEGMA_error("Invalid nucleon sequential-source gamma: %d/%d",
                 static_cast<int>(gamma_source), static_cast<int>(gamma_sink));

  ProfileStruct ps(vec.volume());
  tuneAndRun(ps,"contractNucleonSeqSourceGamma", contractNucleonSeqSource_kernel<FloatC,FloatA,FloatB>, vec, prop1, prop2, gamma_source, gamma_sink, proj, particle, isTwoPropDiff, c_nu, c_c2);
  checkQudaError();
}

template<typename FloatC, typename FloatA>
void contractNucleonSeqSource(vector2<FloatC> vec, propTex<FloatA>& prop1,GAMMAS_SCATT gamma_source, GAMMAS_SCATT gamma_sink, WHICHPROJECTOR proj, WHICHPARTICLE particle, int c_nu, int c_c2){
#ifdef PLEGMA_NUCLEON_3PF_FIX_SINK
  propTex<FloatA>& prop2 = prop1;
  contractNucleonSeqSource(vec, prop1,prop2, gamma_source, gamma_sink, proj,particle,  false, c_nu, c_c2);
#else
  PLEGMA_error("You must enable PLEGMA_NUCLEON_3PF_FIX_SINK");
#endif
}

template<typename FloatC, typename FloatA, typename FloatB>
void contractNucleonSeqSource(vector2<FloatC> vec, propTex<FloatA>& prop1, propTex<FloatB>& prop2,GAMMAS_SCATT gamma_source, GAMMAS_SCATT gamma_sink, WHICHPROJECTOR proj, WHICHPARTICLE particle, int c_nu, int c_c2){
#ifdef PLEGMA_NUCLEON_3PF_FIX_SINK
  contractNucleonSeqSource(vec, prop1, prop2, gamma_source, gamma_sink, proj,particle,  true, c_nu, c_c2);
#else
  PLEGMA_error("You must enable PLEGMA_NUCLEON_3PF_FIX_SINK");
#endif
}

template void contractNucleonSeqSource<float,float>(vector2<float> vec, propTex<float>& prop1, GAMMAS_SCATT gamma_source, GAMMAS_SCATT gamma_sink, WHICHPROJECTOR proj, WHICHPARTICLE particle, int c_nu, int c_c2);
template void contractNucleonSeqSource<double,double>(vector2<double> vec, propTex<double>& prop1, GAMMAS_SCATT gamma_source, GAMMAS_SCATT gamma_sink, WHICHPROJECTOR proj, WHICHPARTICLE particle, int c_nu, int c_c2);


template void contractNucleonSeqSource<float,float,float>(vector2<float> vec, propTex<float>& prop1, propTex<float>& prop2, GAMMAS_SCATT gamma_source, GAMMAS_SCATT gamma_sink, WHICHPROJECTOR proj, WHICHPARTICLE particle, int c_nu, int c_c2);
template void contractNucleonSeqSource<double,double,double>(vector2<double> vec, propTex<double>& prop1, propTex<double>& prop2, GAMMAS_SCATT gamma_source, GAMMAS_SCATT gamma_sink, WHICHPROJECTOR proj, WHICHPARTICLE particle, int c_nu, int c_c2);
