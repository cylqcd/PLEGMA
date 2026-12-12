#include <PLEGMA.h>
#include <PLEGMA_utils.h>
#include <invert_quda.h>
#include <PLEGMA_BLAS.h>
#include <multigrid.h>
#include <blas_quda.h>
#include <cmath>
#include <limits>
#include <memory>
using namespace std;
using namespace quda;

/*
 * It contins wrapper functions of QUDA features we need (e.g. solvers & Dirac op)
 */

// HACK definition missing in quda headers, but available in the library
// define (static) checkGaugeParam() and checkInvertParam()
#define CHECK_PARAM
#include "check_params.h"
#undef CHECK_PARAM

// HACK definition missing in quda headers, but available in the library
// void quda::setDiracPreParam(DiracParam &diracParam, QudaInvertParam *inv_param, const bool pc, bool comms);
namespace quda{
  void createDirac(Dirac *&d, Dirac *&dSloppy, Dirac *&dPre, QudaInvertParam &param, const bool pc_solve);
  void setDiracParam(DiracParam &diracParam, QudaInvertParam *inv_param, const bool pc);
  QUDA_solver::QUDA_solver(double mu) : QUDA_solver(mu, 1) {}
}

static TimeProfile profileQUDA("QUDA"); 

Solver *solveU, *solveD;
void *mg_preconditionerUP, *mg_preconditionerDN;
QudaInvertParam inv_param;

static void initRand()
{
  int rank = 0;

#if defined(QMP_COMMS)
  rank = QMP_get_node_number();
#elif defined(MPI_COMMS)
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
#endif

  srand(17*rank + 137);
}


void initComms(int argc, char **argv, const int *commDims)
{
  // TODO: QMP not supported right now
#if defined(QMP_COMMS)
  QMP_thread_level_t tl;
  QMP_init_msg_passing(&argc, &argv, QMP_THREAD_SINGLE, &tl);

  QMP_declare_logical_topology(commDims, 4);
#elif defined(MPI_COMMS)
  MPI_Init(&argc, &argv);
#endif

  initCommsGridQuda(4, commDims,NULL, NULL);
  initRand();
}

void finalizeComms()
{
#if defined(QMP_COMMS)
  QMP_finalize_msg_passing();
#elif defined(MPI_COMMS)
  MPI_Finalize();
#endif
}

void gFixingLandauOVR_QUDA(PLEGMA_Gauge<double> &gaugeOut,PLEGMA_Gauge<double> &gaugeIn, int type, double overelaxPar,double tolerance,
			   int maxiter, int verbosePerSteps, int reunit_interval, int stop_theta){
  if(type == 3 && HGC_verbosity>1) PLEGMA_printf("Gauge fixing using Coulomb gauge\n");
  if(type == 4 && HGC_verbosity>1) PLEGMA_printf("Gauge fixing using Landau gauge\n");
  if(type != 3 && type != 4) PLEGMA_error("Choose type 3 for Coulomb and type 4 for Landau\n");
    
  QudaGaugeParam gauge_param = newQudaGaugeParam();
  setGaugeParam(gauge_param);
  gauge_param.type = QUDA_WILSON_LINKS;
  gauge_param.make_resident_gauge = 0;
  gaugeIn.unload();
  double* buf[N_DIMS];
  for(int i=0; i<N_DIMS; i++) hostMalloc(buf[i], gaugeIn.Bytes_total()/N_DIMS);
  unpackGaugeToEvenOdd(buf, gaugeIn);
  computeGaugeFixingOVRQuda(buf,type,maxiter,verbosePerSteps,overelaxPar,tolerance,reunit_interval,stop_theta,&gauge_param);
  packGaugeToNormal(gaugeOut,buf);
  gaugeOut.load();
  for(int i=0; i<N_DIMS; i++) hostFree(buf[i], gaugeIn.Bytes_total()/N_DIMS);
  PLEGMA_printf("Landau Gauge Fixed plaquette is: ");
  gaugeOut.calculatePlaq();
}

void gSmear_QUDA(PLEGMA_Gauge<double> &gaugeOut,
                PLEGMA_Gauge<double> &gaugeIn,
                bool antiperiodic) {
  updateGaugeQuda(gaugeIn, antiperiodic);

  QudaGaugeParam gauge_param = newQudaGaugeParam();
  setGaugeParam(gauge_param);
  gauge_param.type = QUDA_SMEARED_LINKS;
  gauge_param.reconstruct = QUDA_RECONSTRUCT_NO;
  gauge_param.make_resident_gauge = 0;

  const size_t bytes_per_direction = gaugeIn.Bytes_total() / N_DIMS;
  double *new_gauge[N_DIMS];
  for (int i = 0; i < N_DIMS; ++i)
    hostMalloc(new_gauge[i], bytes_per_direction);

  QudaGaugeObservableParam obs_param[51];
  for (auto &obs : obs_param) {
    obs = newQudaGaugeObservableParam();
    obs.compute_polyakov_loop = QUDA_BOOLEAN_TRUE;
    obs.compute_plaquette = QUDA_BOOLEAN_TRUE;
    obs.compute_qcharge = QUDA_BOOLEAN_FALSE;
    obs.su_project = QUDA_BOOLEAN_FALSE;
  }

  QudaGaugeSmearParam smear_param = newQudaGaugeSmearParam();
  smear_param.smear_type = QUDA_GAUGE_SMEAR_HYP;
  smear_param.n_steps = 1;
  smear_param.meas_interval = 1;
  smear_param.alpha1 = 0.75;
  smear_param.alpha2 = 0.60;
  smear_param.alpha3 = 0.30;
  smear_param.restart = QUDA_BOOLEAN_TRUE;

  performGaugeSmearQuda(&smear_param, obs_param);
  plaqQuda();
  saveGaugeQuda(new_gauge, &gauge_param);

  packGaugeToNormal(gaugeOut, new_gauge);
  gaugeOut.load();
  gaugeOut.calculatePlaq();

  for (int i = 0; i < N_DIMS; ++i)
    hostFree(new_gauge[i], bytes_per_direction);
}

void wilsonFlow_QUDA(PLEGMA_Gauge<double> &gaugeOut,
                            PLEGMA_Gauge<double> &gaugeIn,
                            int n_steps, double epsilon, double t0_start,
                            bool compute_plaquette, bool compute_qcharge) {
  if (n_steps < 0) n_steps = 0;

  // Upload input as QUDA resident (precise)
  // updateGaugeQuda(gaugeIn, false);

  // Host↔device metadata for saves
  QudaGaugeParam gauge_param = newQudaGaugeParam();
  setGaugeParam(gauge_param);
  gauge_param.make_resident_gauge = 0;
  gauge_param.t_boundary =  QUDA_PERIODIC_T;

  auto do_one_step = [&](double t0, bool restart_flag) {
    QudaGaugeSmearParam sp = newQudaGaugeSmearParam();
    sp.smear_type    = QUDA_GAUGE_SMEAR_WILSON_FLOW;
    sp.n_steps       = 1;                // advance exactly one step per call
    sp.epsilon       = epsilon;
    sp.t0            = t0;
    sp.restart       = restart_flag ? QUDA_BOOLEAN_TRUE : QUDA_BOOLEAN_FALSE;
    sp.meas_interval = 2;                // n_steps(=1) + 1

    QudaGaugeObservableParam op = newQudaGaugeObservableParam();
    op.compute_plaquette = compute_plaquette ? QUDA_BOOLEAN_TRUE :
    QUDA_BOOLEAN_FALSE; op.compute_qcharge   = compute_qcharge   ? QUDA_BOOLEAN_TRUE : QUDA_BOOLEAN_FALSE;

    performWFlowQuda(&sp, &op);
  };

  // Step 0
  do_one_step(t0_start, false);

  // Steps 1..n_steps-1
  for (int step = 1; step < n_steps; ++step) {
    const double t0 = t0_start + step * epsilon;
    do_one_step(t0, true);

    // Save smeared gauge right before the final step (to mirror PyQUDA)
    if (step == n_steps - 1) {
      QudaLinkType old_type = gauge_param.type;
      QudaReconstructType old_recon = gauge_param.reconstruct;

      double *new_gauge[N_DIMS];
      // PLEGMA_printf(N_DIMS);
        PLEGMA_printf("DIM to invert %d for all component\n",N_DIMS);
      for (int mu = 0; mu < N_DIMS; ++mu)
        hostMalloc(new_gauge[mu], gaugeIn.Bytes_total() / N_DIMS);

      gauge_param.type = QUDA_SMEARED_LINKS;
      gauge_param.reconstruct = QUDA_RECONSTRUCT_NO;
      saveGaugeQuda(new_gauge, &gauge_param);
      gauge_param.type = QUDA_WILSON_LINKS;

      packGaugeToNormal(gaugeOut, new_gauge);
      gaugeOut.load();
      gaugeOut.calculatePlaq();
      //  initGaugeQuda(gaugeOut, false);
      // plaqQuda();
      // gaugeOut.load();

      for (int mu = 0; mu < N_DIMS; ++mu)
        hostFree(new_gauge[mu], gaugeIn.Bytes_total() / N_DIMS);

    }
  }
}

void initGaugeQuda(PLEGMA_Gauge<double> &gauge, bool antiperiodic, QudaLinkType type) {
  QudaGaugeParam gauge_param = newQudaGaugeParam();
  setGaugeParam(gauge_param);
  gauge_param.type = type;

  double* buf[N_DIMS];
  for(int i=0; i<N_DIMS; i++) hostMalloc(buf[i], gauge.Bytes_total()/N_DIMS);

  gauge.unload();
  unpackGaugeToEvenOdd(buf, gauge);
  if(antiperiodic) {
    applyAntiperiodicBoundary(buf);
    gauge_param.t_boundary = QUDA_ANTI_PERIODIC_T;
  }
  else {
    gauge_param.t_boundary = QUDA_PERIODIC_T;
  }
  loadGaugeQuda(buf, &gauge_param);

  if (type == QUDA_WILSON_LINKS && dslash_type == QUDA_TWISTED_CLOVER_DSLASH)  {
    QudaInvertParam inv_param = newQudaInvertParam();
    setInvertParam(inv_param);
    checkInvertParam(&inv_param);
    loadCloverQuda(NULL, NULL, &inv_param);
  }
  for(int i=0; i<N_DIMS; i++) hostFree(buf[i], gauge.Bytes_total()/N_DIMS);
}

void finalizeGaugeQuda() {
  freeGaugeQuda();
  if (dslash_type == QUDA_CLOVER_WILSON_DSLASH || 
      dslash_type == QUDA_TWISTED_CLOVER_DSLASH) freeCloverQuda();
}

void updateGaugeQuda(PLEGMA_Gauge<double> &gauge, bool antiperiodic, QudaLinkType type) {
  finalizeGaugeQuda();
  initGaugeQuda(gauge,antiperiodic,type);
}

void plaqQuda() {
  double plq[3]; // total, spatial and temporal plaquette
  plaqQuda(plq);
  PLEGMA_printf("TEST: Calculated plaquette in QUDA: %f (sp: %f, T: %f)\n", plq[0], plq[1], plq[2]);
}

QUDA_solver::QUDA_solver(double mu, int nsrc) {
  profiler = new TimeProfile(("Solver profiler mu="+std::to_string(mu)).c_str());
  profiler->TPSTART(QUDA_PROFILE_TOTAL);

  if(use_mg){
    mg_inv_param = newQudaInvertParam();
    mg_param = newQudaMultigridParam();
    mg_param.invert_param = &mg_inv_param;
    setMultigridParam(mg_param);
    checkMultigridParam(&mg_param);
    if(HGC_verbosity > 2) printQudaMultigridParam(&mg_param);
    mg_param.invert_param->mu = mu;

#ifdef QUDA_INCLUDES_COMMIT_775a033
    mg_eig_param = new QudaEigParam[mg_param.n_level];
    setEigMultigridParam(mg_param,mg_eig_param);
#endif
    mg_preconditioner = newMultigridQuda(&mg_param);
  }
  
  inv_param = newQudaInvertParam();

  if(use_mg) inv_param.preconditioner = mg_preconditioner;
  else inv_param.preconditioner = nullptr;

  setInvertParam(inv_param);
  checkInvertParam(&inv_param);
  if(HGC_verbosity > 2) {
    printQudaInvertParam(&inv_param);
  }
  if(inv_param.gamma_basis != QUDA_UKQCD_GAMMA_BASIS) 
    PLEGMA_error("initSolver: This function works only with ukqcd gamma basis\n");
  if(inv_param.dirac_order != QUDA_DIRAC_ORDER) 
    PLEGMA_error("initSolver: This function works only with colors inside the spins\n");

  inv_param.mu = mu;
    
  bool pc_solution = false;
  bool pc_solve = true;

  inv_param.secs = 0;
  inv_param.gflops = 0;
  inv_param.iter = 0;

  inv_param.num_src= nsrc; 
  inv_param.num_src_per_sub_partition= nsrc;

  D = NULL;
  DSloppy = NULL;
  DPre = NULL;
  

  // create the dirac operator
  createDirac(D, DSloppy, DPre, inv_param, pc_solve);

  // Create Operators
  M = (inv_param.inv_type == QUDA_CG_INVERTER || inv_param.inv_type ==  QUDA_CA_CG_INVERTER) ? static_cast<DiracMatrix*>(new DiracMdagM(*D)) : static_cast<DiracMatrix*>(new DiracM(*D));
  MSloppy = (inv_param.inv_type == QUDA_CG_INVERTER || inv_param.inv_type ==  QUDA_CA_CG_INVERTER) ? static_cast<DiracMatrix*>(new DiracMdagM(*DSloppy)) : static_cast<DiracMatrix*>(new DiracM(*DSloppy));
  MPre = (inv_param.inv_type == QUDA_CG_INVERTER || inv_param.inv_type ==  QUDA_CA_CG_INVERTER) ? static_cast<DiracMatrix*>(new DiracMdagM(*DPre)) : static_cast<DiracMatrix*>(new DiracM(*DPre));

  // Create Solvers
  solverParam = new SolverParam(inv_param);
  solver = Solver::create(*solverParam, *M, *MSloppy, 
			  *MPre, *MPre);

  quda::lat_dim_t X = {HGC_localL[0], HGC_localL[1], HGC_localL[2], HGC_localL[3]};

  ColorSpinorParam cpuParam(NULL, inv_param, X, pc_solution,
			    inv_param.input_location);
  ColorSpinorParam cudaParam(cpuParam, inv_param,inv_param.input_location);
  cudaParam.create = QUDA_ZERO_FIELD_CREATE;

  for (int i=0; i < nsrc; ++i){

    b.push_back(ColorSpinorField(cudaParam));
    x.push_back(ColorSpinorField(cudaParam));
     
  }

  profiler->TPSTOP(QUDA_PROFILE_TOTAL);
  profiler->Print();
  profiler->TPRESET();
}


// Optional full-M check of the float sequential field stored on HOST.
// Call sites remain guarded by --check-seq-residual (default 0).
void QUDA_solver::check_stored_seq_column(PLEGMA_Vector<float> &stored,
                                          PLEGMA_Vector<double> &source, int column,
                                          double run_mu, bool stored_is_physical) {
    qudaDeviceSynchronize();
    DiracParam params{};
    setDiracParam(params, &inv_param, false);
    auto full = std::unique_ptr<Dirac>(Dirac::create(params));
    ColorSpinorParam fp(x.at(0));
    fp.create = QUDA_ZERO_FIELD_CREATE;
    std::vector<ColorSpinorField> input, output, rhs;
    input.emplace_back(fp); output.emplace_back(fp); rhs.emplace_back(fp);
    PLEGMA_Vector<double> physical, twisted;
    physical.copy(stored);
    // Only the temporary validation vector is converted to the solver basis.
    // With --rotate=0 the saved field is already in that basis.
    if (stored_is_physical)
      twisted.rotateToPhysicalBasis(physical, -run_mu / std::abs(run_mu));
    else
      twisted.copy(physical);
    qudaDeviceSynchronize();
    twisted.copyToQUDA(input, false);
    source.copyToQUDA(rhs, false);
    qudaDeviceSynchronize();
    full->M(output, input);
    qudaDeviceSynchronize();
    if (inv_param.mass_normalization == QUDA_MASS_NORMALIZATION ||
        inv_param.mass_normalization == QUDA_ASYMMETRIC_MASS_NORMALIZATION)
      blas::ax(1 / (2 * inv_param.kappa), output.at(0));
    blas::axpy(-1.0, rhs.at(0), output.at(0));
    qudaDeviceSynchronize();
    double residual = std::sqrt(blas::norm2(output.at(0)) / blas::norm2(rhs.at(0)));
    PLEGMA_printf("[SEQUENTIAL_STORED_RESIDUAL] column=%d relative=%.16e\n", column, residual);
    if (!std::isfinite(residual) || residual > 1e-5)
      PLEGMA_error("Stored float sequential column %d fails full-equation gate: %.16e", column, residual);
}



QUDA_solver::~QUDA_solver(){
  if(use_mg){
  destroyMultigridQuda(mg_preconditioner);
#ifdef QUDA_INCLUDES_COMMIT_775a033
  delete mg_eig_param;
#endif
  }
  delete solver;
  delete solverParam;
  delete profiler;
  for (int i=0; i <inv_param.num_src; ++i){
    b.pop_back();
    x.pop_back();
  }
  //delete b;
  //delete x;
  delete M;
  delete MSloppy;
  delete MPre;
  delete D;
  delete DSloppy;
  delete DPre;
}

struct MG_Transfer{
  typedef Transfer* MG::*type;
  friend type get(MG_Transfer);
};

struct MG_CoarseParam{
  typedef MGParam* MG::*type;
  friend type get(MG_CoarseParam);
};

struct MG_Coarse{
  typedef MG* MG::*type;
  friend type get(MG_Coarse);
};

template<typename Tag,typename Tag::type M>
struct Rob {
  friend typename Tag::type get(Tag){ return M;}
};

struct Profiler_name{
  typedef std::string TimeProfile::*type;
  friend type get(Profiler_name);
};

template struct Rob<MG_Transfer,&MG::transfer>;
template struct Rob<MG_CoarseParam,&MG::param_coarse>;
template struct Rob<MG_Coarse,&MG::coarse>;
template struct Rob<Profiler_name,&TimeProfile::fname>;

inline bool changeBlock(int* blockOut, int* blockIn) {
  bool changed = false;
  for (int i=0; i<QUDA_MAX_DIM; i++) {
    if(blockIn[i]!=blockOut[i]) {
      changed=true;
      blockOut[i]=blockIn[i];
    }
  }
  return changed;
}

static void updateMultigridParam(MG* mg, MGParam* current, QudaMultigridParam* param, int level = 0)
{
  current->nu_pre = param->nu_pre[level];
  current->nu_post = param->nu_post[level];
  current->smoother_tol = param->smoother_tol[level];
  current->cycle_type = param->cycle_type[level];
  current->global_reduction = param->global_reduction[level];
  current->n_vec_batch= param->n_vec_batch[level];
  current->omega = param->omega[level];
  current->smoother = param->smoother[level];
  
  if(level < mg_levels-1 && level < QUDA_MAX_MG_LEVEL-1){
    MG* &coarse = mg->*get(MG_Coarse());
    MGParam* &coarseParam = mg->*get(MG_CoarseParam());
    if(changeBlock(coarseParam->geoBlockSize, param->geo_block_size[level+1])) {
      delete coarse;
      coarse=nullptr;
      delete coarseParam;
      coarseParam=nullptr;
      delete (mg->*get(MG_Transfer()));
      mg->*get(MG_Transfer())=nullptr;
      return;
    }
    if(coarseParam->Nvec != param->n_vec[level+1]) {
      delete coarse;
      coarse=nullptr;
      delete coarseParam;
      coarseParam=nullptr;
      return;
    }
    updateMultigridParam(coarse, coarseParam, param, level+1);
  }
}

void QUDA_solver::UpdateSolver()
{
  profiler->TPSTART(QUDA_PROFILE_TOTAL);
  delete solver;
  delete solverParam;
  delete M;
  delete MSloppy;
  delete MPre;
  delete D; D = NULL;
  delete DSloppy; DSloppy = NULL;
  delete DPre; DPre = NULL;

  if(use_mg){
  PLEGMA_printf("Updating multigrid parameters\n");
  setMultigridParam(mg_param);}

  setInvertParam(inv_param);
  checkInvertParam(&inv_param);

  loadCloverQuda(NULL, NULL, &inv_param);

  if(use_mg){
    inv_param.preconditioner = mg_preconditioner;
    multigrid_solver* mg = (multigrid_solver*) mg_preconditioner;
    if( changeBlock(mg->mgParam->geoBlockSize, mg_param.geo_block_size[0]) ||
	mg->mgParam->Nvec != mg_param.n_vec[0]) {
      destroyMultigridQuda(mg_preconditioner);
      mg_preconditioner = newMultigridQuda(&mg_param);
    } else {
      updateMultigridParam(mg->mg, mg->mgParam, &mg_param);
      updateMultigridQuda(mg_preconditioner, &mg_param);
    }
  }
  else inv_param.preconditioner = nullptr;
  
  bool pc_solve = true;
  createDirac(D, DSloppy, DPre, inv_param, pc_solve);

  // Create Operators
  M = (inv_param.inv_type == QUDA_CG_INVERTER || inv_param.inv_type ==  QUDA_CA_CG_INVERTER) ? static_cast<DiracMatrix*>(new DiracMdagM(*D)) : static_cast<DiracMatrix*>(new DiracM(*D));
  MSloppy = (inv_param.inv_type == QUDA_CG_INVERTER || inv_param.inv_type ==  QUDA_CA_CG_INVERTER) ? static_cast<DiracMatrix*>(new DiracMdagM(*DSloppy)) : static_cast<DiracMatrix*>(new DiracM(*DSloppy));
  MPre = (inv_param.inv_type == QUDA_CG_INVERTER || inv_param.inv_type ==  QUDA_CA_CG_INVERTER) ? static_cast<DiracMatrix*>(new DiracMdagM(*DPre)) : static_cast<DiracMatrix*>(new DiracM(*DPre));

  
  // Create Solvers
  solverParam = new SolverParam(inv_param);
  
  solver = Solver::create(*solverParam, *M, *MSloppy, 
  			 *MPre, *MPre );

  profiler->*get(Profiler_name()) = ((std::string)("Solver profiler mu=")+std::to_string(mu)).c_str();
  profiler->TPSTOP(QUDA_PROFILE_TOTAL);
  profiler->Print();
  profiler->TPRESET();
}

std::vector<ColorSpinorField> QUDA_solver::solve(std::vector<ColorSpinorField>& rhs) {
  return solve_impl(rhs, true);
}

std::vector<ColorSpinorField> QUDA_solver::solve_impl(std::vector<ColorSpinorField>& rhs,
                                                     bool require_convergence) {
  if (rhs.empty() || rhs.size() != x.size())
    PLEGMA_error("QUDA solve: RHS/solution batch-size mismatch (%zu vs %zu)", rhs.size(), x.size());

  if (require_convergence) {
    // QUDA's true_res is ||r||/||b||. Do not silently use it for another norm.
    if (solverParam->residual_type != QUDA_L2_RELATIVE_RESIDUAL)
      PLEGMA_error("QUDA solve: unsupported residual_type %d; expected relative L2",
                   static_cast<int>(solverParam->residual_type));
    if (!solverParam->compute_true_res || !std::isfinite(solverParam->tol) || solverParam->tol < 0)
      PLEGMA_error("QUDA solve: true residual computation and a finite nonnegative tolerance are required");

    // Solver::create() can resize without overwriting existing entries.
    // In particular, a solver returning early must not reuse a prior success.
    solverParam->true_res.assign(rhs.size(), std::numeric_limits<double>::quiet_NaN());
  }

  profiler->TPSTART(QUDA_PROFILE_TOTAL);
  std::vector<ColorSpinorField> in(rhs.size()), out(rhs.size());
  D->prepare(out, in, x, rhs, inv_param.solution_type);
  const int iter_before = solverParam->iter;
  (*solver)(out, in);

  // The QUDA counter is cumulative. Only the residual decides acceptance.
  const auto iter_this_call = static_cast<long long>(solverParam->iter) - iter_before;
  if (require_convergence) {
    if (solverParam->true_res.size() != rhs.size())
      PLEGMA_error("QUDA solve: expected %zu current residuals, got %zu",
                   rhs.size(), solverParam->true_res.size());

    // This is the matrix passed to the solver, often a Schur-complement
    // system. It is not a separate full-operator check after reconstruction.
    for (size_t i = 0; i < rhs.size(); ++i) {
      const double r = solverParam->true_res[i];
      if (!std::isfinite(r) || r < 0 || r > solverParam->tol)
        PLEGMA_error("QUDA solve not converged: rhs=%zu/%zu mu=%.16e true_rel=%.16e tol=%.16e "
                     "iter_call=%lld iter_total=%d maxiter=%d",
                     i, rhs.size(), inv_param.mu, r, solverParam->tol, iter_this_call,
                     solverParam->iter, solverParam->maxiter);
    }
  }

  D->reconstruct(x, rhs, inv_param.solution_type);
  profiler->TPSTOP(QUDA_PROFILE_TOTAL);
  profiler->Print();
  profiler->TPRESET();
  return x;
}


template<bool bl, typename Float>
std::vector<quda::ColorSpinorField> QUDA_solver::solve(typename std::conditional<bl==true, PLEGMA_Vector<Float>,  PLEGMA_Propagator<Float>>::type &vectorIn){
  bool flag_eo=false;
  if( inv_param.matpc_type == QUDA_MATPC_EVEN_EVEN )
    flag_eo = true;

  if constexpr (!bl) assertNrhs(this);
  vectorIn.copyToQUDA(b, flag_eo);
  return solve(b);
}
template<typename Float>
std::vector<quda::ColorSpinorField> QUDA_solver::solve( PLEGMA_Vector<Float> &vectorIn){
  return solve<true, Float>(vectorIn);
}
template<typename Float>
std::vector<quda::ColorSpinorField> QUDA_solver::solve( PLEGMA_Propagator<Float> &vectorIn){
  return solve<false, Float>(vectorIn);
}



template<bool bl, typename Float>
void QUDA_solver::solve(typename std::conditional<bl==true, PLEGMA_Vector<Float>,  PLEGMA_Propagator<Float>>::type &vectorOut,
                        typename std::conditional<bl==true, PLEGMA_Vector<Float>,  PLEGMA_Propagator<Float>>::type &vectorIn){
  bool flag_eo = false;
  if( inv_param.matpc_type == QUDA_MATPC_EVEN_EVEN )
    flag_eo = true;

  x = solve<bl,Float>(vectorIn); 
  vectorOut.copyFromQUDA( x, flag_eo);
  if (inv_param.mass_normalization == QUDA_MASS_NORMALIZATION || 
      inv_param.mass_normalization == QUDA_ASYMMETRIC_MASS_NORMALIZATION) {
      vectorOut.scale(2*inv_param.kappa);
  }

}
template <typename Float> void QUDA_solver::solve( PLEGMA_Vector<Float> &vectorOut, PLEGMA_Vector<Float> &vectorIn ){
  return solve<true, Float>(vectorOut, vectorIn);
}
template <typename Float> void QUDA_solver::solve( PLEGMA_Propagator<Float> &vectorOut, PLEGMA_Propagator<Float> &vectorIn ){
  assertNrhs(this);
  return solve<false, Float>(vectorOut, vectorIn);
}


template void QUDA_solver::solve(PLEGMA_Vector<float> &vectorOut, PLEGMA_Vector<float> &vectorIn);
template void QUDA_solver::solve(PLEGMA_Vector<double> &vectorOut, PLEGMA_Vector<double> &vectorIn);
template void QUDA_solver::solve(PLEGMA_Propagator<float> &vectorOut, PLEGMA_Propagator<float> &vectorIn);
template void QUDA_solver::solve(PLEGMA_Propagator<double> &vectorOut, PLEGMA_Propagator<double> &vectorIn);

template std::vector<ColorSpinorField> QUDA_solver::solve(PLEGMA_Vector<float> &vectorIn);
template std::vector<ColorSpinorField> QUDA_solver::solve(PLEGMA_Vector<double> &vectorIn);

template std::vector<ColorSpinorField> QUDA_solver::solve(PLEGMA_Propagator<float> &vectorIn);
template std::vector<ColorSpinorField> QUDA_solver::solve(PLEGMA_Propagator<double> &vectorIn);

template<bool bl, typename Float>
void QUDA_solver::runOneIter(typename std::conditional<bl==true, PLEGMA_Vector<Float>,  PLEGMA_Propagator<Float>>::type &vectorOut,
                             typename std::conditional<bl==true, PLEGMA_Vector<Float>,  PLEGMA_Propagator<Float>>::type &vectorIn){
  if constexpr (!bl) assertNrhs(this);
  const int maxiter = solverParam->maxiter;
  solverParam->maxiter = 1;
  const bool flag_eo = inv_param.matpc_type == QUDA_MATPC_EVEN_EVEN;
  vectorIn.copyToQUDA(b, flag_eo);
  x = solve_impl(b, false);
  solverParam->maxiter = maxiter;
  vectorOut.copyFromQUDA(x, flag_eo);
  if (inv_param.mass_normalization == QUDA_MASS_NORMALIZATION ||
      inv_param.mass_normalization == QUDA_ASYMMETRIC_MASS_NORMALIZATION)
    vectorOut.scale(2 * inv_param.kappa);
}

template<typename Float>
void QUDA_solver::runOneIter(PLEGMA_Vector<Float> &vectorOut, PLEGMA_Vector<Float> &vectorIn){
  return runOneIter<true, Float>(vectorOut, vectorIn);
}

template<typename Float>
void QUDA_solver::runOneIter(PLEGMA_Propagator<Float> &vectorOut, PLEGMA_Propagator<Float> &vectorIn){
  return runOneIter<false, Float>(vectorOut, vectorIn);
}



template void QUDA_solver::runOneIter(PLEGMA_Vector<float> &vectorOut, PLEGMA_Vector<float> &vectorIn);
template void QUDA_solver::runOneIter(PLEGMA_Vector<double> &vectorOut, PLEGMA_Vector<double> &vectorIn);
template void QUDA_solver::runOneIter(PLEGMA_Propagator<float> &vectorOut, PLEGMA_Propagator<float> &vectorIn);
template void QUDA_solver::runOneIter(PLEGMA_Propagator<double> &vectorOut, PLEGMA_Propagator<double> &vectorIn);


//######################### Quda Dirac operator class ################################

QUDA_dirac::QUDA_dirac(QudaDslashType dslashType):
  D(nullptr), in(), out(){
  if(dslashType != QUDA_WILSON_DSLASH
     && dslashType != QUDA_CLOVER_WILSON_DSLASH
     && dslashType != QUDA_TWISTED_MASS_DSLASH
     && dslashType != QUDA_TWISTED_CLOVER_DSLASH) PLEGMA_error("Error dslashType is not allowed in PLEGMA");

  inv_param = newQudaInvertParam();
  setInvertParam(inv_param);
  inv_param.dslash_type = dslashType; // change to the desired dslash type
  setDiracParam(dParam, &inv_param, false);
  if (dParam.gauge == nullptr) PLEGMA_error("Gauge field not allocated");
  if (dParam. clover == nullptr && ((inv_param.dslash_type == QUDA_CLOVER_WILSON_DSLASH) || (inv_param.dslash_type == QUDA_TWISTED_CLOVER_DSLASH))) PLEGMA_error("Clover field not allocated");
  D = Dirac::create(dParam);
  quda::lat_dim_t X = {HGC_localL[0], HGC_localL[1], HGC_localL[2], HGC_localL[3]};

  ColorSpinorParam cpuParam(nullptr, inv_param, X, false,
			    inv_param.input_location);
  ColorSpinorParam cudaParam(cpuParam, inv_param,inv_param.input_location);
  cudaParam.create = QUDA_ZERO_FIELD_CREATE;
  in.push_back(ColorSpinorField(cudaParam));
  out.push_back(ColorSpinorField(cudaParam));
//  if(in[0]->SiteSubset() != QUDA_FULL_SITE_SUBSET || out[0]->SiteSubset() != QUDA_FULL_SITE_SUBSET)
//    PLEGMA_error("cudaColorSpinorField should be a full vector for this class");
}

QUDA_dirac::~QUDA_dirac(){
  delete D;
  in.pop_back();
  out.pop_back();
//  delete in;
//  delete out;
}

template<APP_TYPE type> void QUDA_dirac::apply(){
  switch (type){
  case(M): D->M(out,in); break;
  case(Mdag): D->Mdag(out,in); break;
  case(MdagM): D->MdagM(out,in);  break;
  case(MMdag): D->MMdag(out,in); break;
  }
}

template<APP_TYPE type,bool bl, typename Float>
void QUDA_dirac::apply(typename std::conditional<bl==true, PLEGMA_Vector<Float>,  PLEGMA_Propagator<Float>>::type &Pout,
                       typename std::conditional<bl==true, PLEGMA_Vector<Float>,  PLEGMA_Propagator<Float>>::type &Pin,
                       QudaMassNormalization normType){
  Pin.copyToQUDA(in);
  apply<type>();
  Pout.copyFromQUDA(out);
  if (normType == QUDA_MASS_NORMALIZATION || normType == QUDA_ASYMMETRIC_MASS_NORMALIZATION){
    Pout.scale(1./(2*inv_param.kappa));
  }
}

template void QUDA_dirac::apply<M, true, float>(
    PLEGMA_Vector<float>&, PLEGMA_Vector<float>&, QudaMassNormalization_s);

template void QUDA_dirac::apply<M, true, double>(
    PLEGMA_Vector<double>&, PLEGMA_Vector<double>&, QudaMassNormalization_s);

template void QUDA_dirac::apply<Mdag, true, float>(
    PLEGMA_Vector<float>&, PLEGMA_Vector<float>&, QudaMassNormalization_s);

template void QUDA_dirac::apply<Mdag, true, double>(
    PLEGMA_Vector<double>&, PLEGMA_Vector<double>&, QudaMassNormalization_s);

template void QUDA_dirac::apply<MdagM, true, float>(
    PLEGMA_Vector<float>&, PLEGMA_Vector<float>&, QudaMassNormalization_s);

template void QUDA_dirac::apply<MdagM, true, double>(
    PLEGMA_Vector<double>&, PLEGMA_Vector<double>&, QudaMassNormalization_s);

template void QUDA_dirac::apply<MMdag, true, float>(
    PLEGMA_Vector<float>&, PLEGMA_Vector<float>&, QudaMassNormalization_s);

template void QUDA_dirac::apply<MMdag, true, double>(
    PLEGMA_Vector<double>&, PLEGMA_Vector<double>&, QudaMassNormalization_s);


// For PLEGMA_Propagator
template void quda::QUDA_dirac::apply<M, float>(PLEGMA_Propagator<float>&, PLEGMA_Propagator<float>&, QudaMassNormalization_s);
template void quda::QUDA_dirac::apply<M, double>(PLEGMA_Propagator<double>&, PLEGMA_Propagator<double>&, QudaMassNormalization_s);




template<APP_TYPE type, typename Float>
void QUDA_dirac::apply(Float *dout, Float *din, QudaMassNormalization normType){
  plegma::copyToQUDA(in,(Float *)din);
  
  apply<type>();
  
  plegma::copyFromQUDA((Float *)dout,out);
  
  if (normType == QUDA_MASS_NORMALIZATION || normType == QUDA_ASYMMETRIC_MASS_NORMALIZATION)
    cuBLAS::scal<Float>(N_SPINS*N_COLS*HGC_localVolume, (Float) (1./(2*inv_param.kappa)), dout);	
}

template void QUDA_dirac::apply<M>(float *dout, float *din, QudaMassNormalization normType);
template void QUDA_dirac::apply<M>(double *dout, double *din, QudaMassNormalization normType);
template void QUDA_dirac::apply<Mdag>(float *dout, float *din, QudaMassNormalization normType);
template void QUDA_dirac::apply<Mdag>(double *dout, double *din, QudaMassNormalization normType);
template void QUDA_dirac::apply<MdagM>(float *dout, float *din, QudaMassNormalization normType);
template void QUDA_dirac::apply<MdagM>(double *dout, double *din, QudaMassNormalization normType);
template void QUDA_dirac::apply<MMdag>(float *dout, float *din, QudaMassNormalization normType);
template void QUDA_dirac::apply<MMdag>(double *dout, double *din, QudaMassNormalization normType);


void QUDA_dirac::switchMu(double mu){
  delete D;
  D=nullptr;
  inv_param.mu = mu;
  setDiracParam(dParam, &inv_param, false);
  D = Dirac::create(dParam);
}

void QUDA_dirac::switchKappa(double kappa){
  delete D;
  D=nullptr;
  inv_param.kappa = kappa;
  setDiracParam(dParam, &inv_param, false);
  D = Dirac::create(dParam);
}

