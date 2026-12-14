// meson_2pt_3pt_flowed_point.cpp
//
// Meson two- and three-point functions from (x,y,z,t) point sources.
// For each source, solve the 12 spin-color columns. Quark Gaussian smearing
// uses spatial APE-smeared links at the source, sink and sequential source.

#include "PLEGMA_fiveD.h"
#include "PLEGMA_global.h"
#include "QUDA_wilson_flow.h"
#include "utils/PLEGMA_flow_output.h"
#include <PLEGMA.h>
#include <PLEGMA_utils.h>
#include <array>
#include <comm_quda.h>
#include <limits>
#include <memory>
#include <set>

std::vector<std::thread> threads;
using namespace plegma;
using namespace quda;

static std::vector<double> runtime;
#define TIME(fnc)                                                              \
  runtime.push_back(MPI_Wtime());                                              \
  fnc;                                                                         \
  PLEGMA_printf("TIME for " #fnc " %f sec\n", MPI_Wtime() - runtime.back());   \
  runtime.pop_back()

#define THREAD(fnc)                                                            \
  saveTuneCache(false);                                                        \
  TIME(fnc)

#include <complex>
#include <cstddef>
#include <cstdio>
#include <cstdlib>

int main(int argc, char **argv) {
  std::vector<std::string> listOpt = {"verbosity",
                                      "load-gauge",
                                      "nsmear-APE",
                                      "alpha-APE",
                                      "nsmear-gauss",
                                      "alpha-gauss",
                                      "nsrc",
                                      "src-filename",
                                      "twop-filename",
                                      "threep-filename",
                                      "corr-file-format",
                                      "corr-space",
                                      "tSinks",
                                      "Projs",
                                      "maxQsq",
                                      "max-order",
                                      "uins",
                                      "rotate"};

  initializeOptions(argc, argv, true, listOpt);

  int max_order = 6;
  HGC_options->set("max-order", "Max derivative order for fiveD patterns (1-6)",
                   verbosity, max_order);

  std::vector<int> per_source_tseps;
  HGC_options->set("test-per-source-tseps",
                   "One source-sink separation per point source (test only)",
                   verbosity, per_source_tseps);
  if (!per_source_tseps.empty())
    PLEGMA_printf("[TEST_SOURCE_TSEPS] supplied tseps=%zu\n",
                  per_source_tseps.size());

  int check_seq_residual = 0;
  HGC_options->set(
      "check-seq-residual",
      "Check stored float sequential columns with full M (0/1; default 0)",
      verbosity, check_seq_residual);
  if (check_seq_residual != 0 && check_seq_residual != 1)
    PLEGMA_error("check-seq-residual must be 0 or 1");

  std::string prOrNt = "proton";

  double flow_t0 = 2.5; // dimensionless t0 for this ensemble (in lattice units)
  HGC_options->set(
      "t0-ref", "Dimensionless Wilson-flow reference scale t0 in lattice units",
      verbosity, flow_t0);
  double flow_max_t0 = 2.5;
  double flow_save_after_t0 = -1.0;
  double flow_save_every_t0 = 0.1;
  int flow_plan_only = 0;
  bool uins = true;
  HGC_options->set(
      "flow-max-t0",
      "Maximum flow time in units of t0 (multiple of 0.1; default 2.5)",
      verbosity, flow_max_t0);
  HGC_options->set(
      "flow-save-after-t0",
      "Save 3pt only strictly after this tf/t0 (-1: no cutoff; default -1)",
      verbosity, flow_save_after_t0);
  HGC_options->set("flow-save-every-t0",
                   "3pt output spacing in units of t0 (multiple of 0.1; "
                   "default 0.1; always include final point)",
                   verbosity, flow_save_every_t0);
  HGC_options->set(
      "flow-plan-only",
      "Print the flow/output schedule and exit before GPU initialization (0/1)",
      verbosity, flow_plan_only);
  HGC_options->set(
      "uins",
      "u quark insertion",
      verbosity, uins);
  if (flow_plan_only != 0 && flow_plan_only != 1)
    PLEGMA_error("flow-plan-only must be 0 or 1");

  // ---- Run-mode flags (0/1) ----
  // int rotateQ = 1; // apply twisted-mass rotation to physical basis
  // int pionQ = 1;   // compute pion 2pt + 3pt  (needs prop_q_sl, prop_q_ss)
  // HGC_options->set("rotate",
  //                  "Apply twisted-mass rotation to physical basis (0/1)",
  //                  verbosity, rotateQ);
  // HGC_options->set("pion", "Compute pion 2pt+3pt channel (0/1)", verbosity,
  //                  pionQ);

  std::unique_ptr<FlowOutputSchedule> flow_schedule;
  try {
    flow_schedule = std::make_unique<FlowOutputSchedule>(
        flow_t0, flow_max_t0, flow_save_after_t0, flow_save_every_t0);
  } catch (const std::exception &error) {
    PLEGMA_error("Invalid flow output schedule: %s", error.what());
  }
  PLEGMA_printf(
      "[FLOW_OUTPUT_WINDOW] t0=%.12g max_tf_over_t0=%.12g save_after=%.12g "
      "save_every=%.12g epsilon=%.12g checkpoints=%d\n",
      flow_t0, flow_max_t0, flow_save_after_t0, flow_save_every_t0,
      FlowOutputSchedule::epsilon, flow_schedule->checkpoints());
  if (flow_plan_only) {
    HGC_options->close();
    for (int ic = 0; ic <= flow_schedule->checkpoints(); ++ic) {
      const int target = flow_schedule->targetStep(ic);
      const double time = target * FlowOutputSchedule::epsilon;
      PLEGMA_printf(
          "[FLOW_OUTPUT_PLAN] checkpoint=%d requested_tf_over_t0=%.12g step=%d "
          "actual_t=%.12g tau=%d save=%d\n",
          ic, flow_schedule->nominalRatio(ic), target, time,
          (int)std::lround(time / (0.1 * flow_t0)),
          (int)flow_schedule->save(ic));
    }
    delete HGC_options;
    HGC_options = nullptr;
    // Release QUDA communicators before MPI_Finalize on this preview-only path.
    quda::comm_finalize();
    finalizeComms();
    return 0;
  }
  initializePLEGMA();
  {
    if (!per_source_tseps.empty() &&
        per_source_tseps.size() != static_cast<size_t>(numSourcePositions))
      PLEGMA_error("Provide exactly one test separation for each point source");
    for (const int dt : per_source_tseps)
      if (dt <= 0 || dt >= HGC_totalL[DIM_T])
        PLEGMA_error("Invalid test separation %d", dt);

    // The four coordinates identify a point source and its output files.
    std::set<std::array<int, N_DIMS>> source_keys;
    for (int isrc = 0; isrc < numSourcePositions; ++isrc) {
      const auto &src = sourcePositions[isrc];
      std::array<int, N_DIMS> key{};
      for (int dir = 0; dir < N_DIMS; ++dir) {
        if (src[dir] < 0 || src[dir] >= HGC_totalL[dir])
          PLEGMA_error(
              "Source %d coordinate in direction %d is outside the lattice",
              isrc, dir);
        key[dir] = src[dir];
      }
      if (!source_keys.insert(key).second)
        PLEGMA_error("Duplicate point source at entry %d would overwrite its "
                     "correlators",
                     isrc);
    }

    // ---- Gauge field ----
    PLEGMA_Gauge<double> smearedGauge(BOTH);
    PLEGMA_Gauge<double> gauge(BOTH);

    gauge.readFile(latfile, LIME_FORMAT);
    initGaugeQuda(gauge, true);
    plaqQuda();

    TIME(smearedGauge.APEsmearing(gauge, nsmearAPE, alphaAPE, 3));
    PLEGMA_printf("Plaquette after APE-smearing:\n");
    smearedGauge.calculatePlaq();

    auto print_gpu_mem = [](const char *tag) {
      size_t free_bytes = 0, total_bytes = 0;
      cudaMemGetInfo(&free_bytes, &total_bytes);
      PLEGMA_printf("[GPU_MEM] %s: free=%.2f GiB  total=%.2f GiB\n", tag,
                    free_bytes / 1073741824.0, total_bytes / 1073741824.0);
    };

    const std::string twop_base = twop_filename;
    const std::string threep_base = threep_filename;
    double mu_ud = mu;
    const double mu_ud_save = mu_ud;

    struct SeqChannelData {
      std::string tag;
      bool spectator_same = false;
      std::shared_ptr<PLEGMA_Propagator<float>> fwd_backup; // HOST-only
      std::vector<std::unique_ptr<PLEGMA_Propagator<float>>>
          seq_host; // HOST-only per tsink
    };

    struct SourceSeqData {
      site src;
      std::string threep_out;
      std::vector<int> sink_separations;
      std::vector<SeqChannelData> seq_channels;
    };

    updateOptions(LIGHT);
    mu = mu_ud_save;
    mu_ud = mu_ud_save;
    TIME(resetFermionFlowSmearedGauge());
    TIME(updateGaugeQuda(gauge, true));
    auto solver_up = std::make_unique<QUDA_solver>(mu, 1);

    std::vector<SourceSeqData> all_source_seq_data;
    all_source_seq_data.reserve(numSourcePositions);

    // ---- Source loop ----
    for (int isrc = 0; isrc < numSourcePositions; ++isrc) {
      updateOptions(LIGHT);
      mu = mu_ud_save;
      mu_ud = mu_ud_save;
      solver_up->UpdateSolver();

      site &src = sourcePositions[isrc];
      PLEGMA_printf("\n=== Source %d at (%02d,%02d,%02d,%02d) ===\n", isrc,
                    src[0], src[1], src[2], src[3]);

      std::unique_ptr<PLEGMA_Gauge3D<double>> smearedGauge3D_src;
      smearedGauge3D_src = std::make_unique<PLEGMA_Gauge3D<double>>();
      smearedGauge3D_src->absorb(smearedGauge, src[DIM_T]);

      // Build the source-smeared and source+sink-smeared forward propagators.
      auto build_quark_prop = [&](PLEGMA_Propagator<float> &prop_sl,
                                  PLEGMA_Propagator<float> &prop_ss,
                                  double run_mu, WHICHFLAVOR fl,
                                  int smear_steps) {
        if (mu != run_mu) {
          updateOptions(fl);
          mu = run_mu;
          solver_up->UpdateSolver();
        }

        for (int isc = 0; isc < 12; ++isc) {
          PLEGMA_Vector<double> v4D1, v4D2;
          PLEGMA_Vector3D<double> source_3d;
          source_3d.pointSource(src, isc / 3, isc % 3, DEVICE);

          std::unique_ptr<PLEGMA_Vector3D<double>> source_smeared;
          if (smear_steps > 0) {
            source_smeared = std::make_unique<PLEGMA_Vector3D<double>>();
            TIME(source_smeared->gaussianSmearing(
                source_3d, *smearedGauge3D_src, smear_steps, alphaGauss));
            v4D2.absorb(*source_smeared, src[DIM_T]);
          } else {
            v4D2.absorb(source_3d, src[DIM_T]);
          }

            v4D1.copy(v4D2);

          TIME(solver_up->solve(v4D1, v4D1));

            v4D2.copy(v4D1);

          PLEGMA_Vector<float> v4D2_f;
          v4D2_f.copy(v4D2);
          prop_sl.absorb(v4D2_f, isc / 3, isc % 3);

          if (smear_steps > 0) {
            PLEGMA_Vector<double> v_sm;
            TIME(v_sm.gaussianSmearing(v4D2, smearedGauge, smear_steps,
                                       alphaGauss));
            PLEGMA_Vector<float> v_sm_f;
            v_sm_f.copy(v_sm);
            prop_ss.absorb(v_sm_f, isc / 3, isc % 3);
          } else {
            prop_ss.absorb(v4D2_f, isc / 3, isc % 3);
          }
        }
      };

      const std::string conf_tag = latfile.substr(latfile.length() - 4);
      char src_tag[64];
      std::snprintf(src_tag, sizeof(src_tag), "_sx%02dsy%02dsz%02dst%03d",
                    src[0], src[1], src[2], src[3]);
      const std::string twop_out = twop_base +
                                   (uins ? "_uins_conf." : "_dins_conf.") +
                                   conf_tag + src_tag;
      const std::string threep_out = threep_base + src_tag + "_chi." + conf_tag;

      SourceSeqData source_seq_data;
      source_seq_data.src = src;
      source_seq_data.threep_out = threep_out;
      source_seq_data.sink_separations = per_source_tseps.empty()
        ? tSinks : std::vector<int>{per_source_tseps[isrc]};
      if (!per_source_tseps.empty())
        PLEGMA_printf("[TEST_SOURCE_TSEP] isrc=%d dt=%d\n",
                      isrc, per_source_tseps[isrc]);

      // ---- Light sector ----
      //   prop_q_sl (+mu_ud, SL): pion || kaon_uins
      //   prop_q_ss (+mu_ud, SS): pion || kaon_uins || kaon_sins
      //     PLEGMA_Propagator<float> propUP;
      //     PLEGMA_Propagator<float> propDN;
      //     //  // Whithin this scope we keep track also of the propagator non
      //     smeared on the sink
      // PLEGMA_Propagator<float> propUP_SL(tSinks.size()>0 ? BOTH:NONE);
      // PLEGMA_Propagator<float> propDN_SL(tSinks.size()>0 ? BOTH:NONE);

      // TIME(build_quark_prop(propUP, propUP_SL, mu_ud, LIGHT, nsmearGauss));
      // TIME(build_quark_prop(propDN, propDN_SL, -mu_ud, LIGHT, nsmearGauss));
      std::unique_ptr<PLEGMA_Propagator<float>> prop_u_sl_ptr, prop_u_ss_ptr,
          prop_d_sl_ptr, prop_d_ss_ptr;
      prop_u_sl_ptr = std::make_unique<PLEGMA_Propagator<float>>(BOTH);
      prop_u_ss_ptr = std::make_unique<PLEGMA_Propagator<float>>(BOTH);
      prop_d_sl_ptr = std::make_unique<PLEGMA_Propagator<float>>(BOTH);
      prop_d_ss_ptr = std::make_unique<PLEGMA_Propagator<float>>(BOTH);
      TIME(build_quark_prop(*prop_u_sl_ptr, *prop_u_ss_ptr, +mu_ud_save, LIGHT,
                            nsmearGauss));
      TIME(build_quark_prop(*prop_d_sl_ptr, *prop_d_ss_ptr, -mu_ud_save, LIGHT,
                            nsmearGauss));

      auto solve_seq_channel =
          [&](const std::string &tag,
              std::shared_ptr<PLEGMA_Propagator<float>> fwd_backup,
              PLEGMA_Propagator<float> &fwd_up_smeared,PLEGMA_Propagator<float> &fwd_dn_smeared,  WHICHFLAVOR seq_fl,
              double seq_mu, bool spectator_same = false) -> SeqChannelData {
        PLEGMA_printf(
            "\n--- solve_seq_channel: tag='%s' seq_fl=%s seq_mu=%g ---\n",
            tag.c_str(),
            seq_fl == LIGHT ? "LIGHT"
                            : (seq_fl == STRANGE ? "STRANGE" : "CHARM"),
            seq_mu);
        updateOptions(seq_fl);
        mu = seq_mu;
        PLEGMA_printf("mu after updateOptions %f\n", mu);
        solver_up->UpdateSolver();
        // const int seq_nsmear = (seq_fl == LIGHT) ? nsmearGauss :
        // nsmearGauss_s;

        SeqChannelData cd;
        cd.tag = tag;
        cd.spectator_same = spectator_same;
        cd.fwd_backup = std::move(fwd_backup);
        if (!cd.fwd_backup)
          PLEGMA_error("Missing HOST backup for sequential channel '%s'",
                       tag.c_str());

        for (size_t its = 0; its < source_seq_data.sink_separations.size(); its++) {
          int tsinkMtsource = source_seq_data.sink_separations[its];
          if (tsinkMtsource >= HGC_totalL[3])
            PLEGMA_error("Provided tsink=%d is >= than temporal extent",
                         tsinkMtsource);
          // int signPer = (tsinkMtsource + src[3]) >= HGC_totalL[3] ? -1 : +1;
          int global_fixSinkTime = (tsinkMtsource + src[3]) % HGC_totalL[3];

          // 3D propagators at t_sink
          PLEGMA_Propagator3D<float> propUP3D;
          PLEGMA_Propagator3D<float> propDN3D;
          PLEGMA_Gauge3D<double> smearedGauge3D_sink;
          propUP3D.absorb(fwd_up_smeared, global_fixSinkTime);
          propDN3D.absorb(fwd_dn_smeared, global_fixSinkTime);
          smearedGauge3D_sink.absorb(smearedGauge, global_fixSinkTime);

          WHICHPARTICLE nucleon = get_particle(prOrNt);
          std::vector<GAMMAS> gammas = {ONE,  G1,   G2,   G3,   G4,  G5,
                                        G5G1, G5G2, G5G3, G5G4, S12, S13,
                                        S23,  S41,  S42,  S43};
          for (size_t iproj = 0; iproj < Projs.size(); iproj++) {
              auto seq_h = std::make_unique<PLEGMA_Propagator<float>>(HOST);
              for (int nu = 0; nu < 4; nu++)
                for (int c2 = 0; c2 < 3; c2++) {
                  PLEGMA_Vector<double> vectorInOut;
                  {
                    PLEGMA_Vector3D<double> vectorAuxD1, vectorAuxD2;
                    PLEGMA_Vector3D<float> vectorAuxF;
                    if (!spectator_same)
                      vectorAuxF.seqSourceNucleon(propUP3D, propDN3D,
                                                  get_projector(Projs[iproj]),
                                                  nucleon, nu, c2);
                    else
                      vectorAuxF.seqSourceNucleon(
                          propUP3D, get_projector(Projs[iproj]), nucleon, nu, c2);

                    // put a momentum in the sink later
                    vectorAuxF.conjugate();
                    vectorAuxF.apply_gamma(G5);
                    vectorAuxD1.copy(vectorAuxF);
                    TIME(vectorAuxD2.gaussianSmearing(vectorAuxD1,
                                                      smearedGauge3D_sink,
                                                      nsmearGauss, alphaGauss));
                    vectorInOut.absorb(vectorAuxD2, global_fixSinkTime);
                  }
                  double norm = vectorInOut.norm();
                  vectorInOut.scale(1 / norm);
                  TIME(solver_up->solve(vectorInOut, vectorInOut));
                  vectorInOut.scale(norm);
                  PLEGMA_Vector<float> vectorAuxF;
                  vectorAuxF.copy(vectorInOut);
                  // seqProp.absorb(vectorAuxF, nu, c2);
                  seq_h->absorbVectorToHost(vectorAuxF, nu, c2);
                }
              cd.seq_host.push_back(std::move(seq_h));
          }
        }
        return cd;
      }; // solve_seq_channel

      // Restore light options after potential STRANGE updateOptions in kaon
      // channels
      updateOptions(LIGHT);
      mu = mu_ud_save;
      mu_ud = mu_ud_save;
      solver_up->UpdateSolver();

      // ---- 2-point functions ----
      // PLEGMA_Correlator<float> corr2(corr_space, src, maxQsq);
      // TIME(corr2.contractMesonsNew(*prop_u_ss_ptr, *prop_u_ss_ptr));
      // TIME(corr2.writeFile(twop_out + "_pion", corr_file_format));

      auto make_host_prop_backup =
          [&](std::unique_ptr<PLEGMA_Propagator<float>> &prop,
              const char *label) {
            if (!prop)
              return std::shared_ptr<PLEGMA_Propagator<float>>();
            PLEGMA_printf("[MEM] backing up %s to HOST and releasing device "
                          "copy before seq solves\n",
                          label);
            prop->unload();
            auto backup = std::make_shared<PLEGMA_Propagator<float>>(HOST);
            backup->copy(*prop, HOST);
            prop.reset();
            print_gpu_mem(label);
            return backup;
          };

      // These forward lines are only needed again in the later flow/contraction
      // phase, so keep HOST backups and release their device allocations before
      // the memory-heavy sequential inversions.
      auto &sample_seq_data = source_seq_data.seq_channels;
      auto prop_u_sl_backup =
          make_host_prop_backup(prop_u_sl_ptr, "after_u_sl_backup");
      auto prop_d_sl_backup =
          make_host_prop_backup(prop_d_sl_ptr, "after_d_sl_backup");
          if (uins){
      sample_seq_data.push_back(solve_seq_channel("up",
                                               prop_u_sl_backup, *prop_u_ss_ptr,*prop_d_ss_ptr,
                                               LIGHT, -mu_ud_save, false));

          }else{
      sample_seq_data.push_back(solve_seq_channel("dn",
                                               prop_d_sl_backup, *prop_u_ss_ptr,*prop_d_ss_ptr,
                                               LIGHT, mu_ud_save, true));
          }
          // Both SS propagators are still available after the sequential solve.
          prop_u_ss_ptr->rotateToPhysicalBase_device(+1);
          prop_d_ss_ptr->rotateToPhysicalBase_device(-1);
          prop_u_ss_ptr->applyBoundaries_device(src[DIM_T]);
          prop_d_ss_ptr->applyBoundaries_device(src[DIM_T]);

          PLEGMA_Correlator<float> corr2(corr_space, src, maxQsq);
          TIME(corr2.contractBaryons(*prop_u_ss_ptr, *prop_d_ss_ptr));
          TIME(corr2.writeFile(twop_out, corr_file_format));

          all_source_seq_data.push_back(std::move(source_seq_data));
          // free(src_tag);

    } // source loop

    // Free solver (MG + clover) only after all sources and channels have
    // been solved and copied to HOST memory.

    solver_up.reset();
    print_gpu_mem("after_solver_freed");

    // Phase 2: FiveD + Wilson-flow contractions for all cached sources.
    auto contract_cached_channel = [&](const SourceSeqData &source_seq_data,
                                       const SeqChannelData &cd) {
      site src = source_seq_data.src;
      const std::string &threep_out = source_seq_data.threep_out;

      PLEGMA_printf("\n--- contract_channel: src=(%02d,%02d,%02d,%02d) "
                    "tag='%s' spectator_same=%d ---\n",
                    src[0], src[1], src[2], src[3], cd.tag.c_str(),
                    (int)cd.spectator_same);

      const double epsilon = FlowOutputSchedule::epsilon;
      const double t0 = flow_t0;
      const int n_flow_save = flow_schedule->checkpoints();

      for (size_t its = 0; its < source_seq_data.sink_separations.size(); ++its) {
        const int dt_sink = source_seq_data.sink_separations[its];
        const int signPer = (src[DIM_T] + dt_sink >= HGC_totalL[DIM_T]) ? -1 : +1;

        // Load fwd prop: HOST float -> device double
        PLEGMA_Propagator<double> prop_tmp_a(BOTH);
        prop_tmp_a.copy(*cd.fwd_backup, HOST);
        prop_tmp_a.load();

        // Load seq prop: HOST float -> float device -> double device+host
        PLEGMA_Propagator<double> seq_in_a(BOTH);
        {
          PLEGMA_Propagator<float> seq_f(BOTH);
          seq_f.copy(*cd.seq_host[its], HOST);
          seq_f.load();
          seq_in_a.copy(seq_f);
        } // seq_f freed

        PLEGMA_Propagator<double> *in = &prop_tmp_a;
        PLEGMA_Propagator<double> *seq_in = &seq_in_a;

        PLEGMA_Gauge<float> contractGauge(BOTH);
        contractGauge.copy(gauge);
        applyBoundaryConditions(contractGauge, true);

        PLEGMA_Correlator<float> corr3_oneD(corr_space, src, maxQsq);

        double t = 0.0;
        int step = 0;

        // nt=0 is omitted when a strict output lower bound is requested.
        if (flow_schedule->save(0)) {
          const std::string base =
              threep_out + "_" + cd.tag + "_dt" + std::to_string(dt_sink) + "_tau00";
          const std::string threep_name_local = base + "_local";
          const std::string threep_name_oneD = base + "_oneD";
          const std::string threep_patterns = base + "_patterns";

          PLEGMA_Propagator<float> in_f(BOTH);
          PLEGMA_Propagator<float> seq_in_f(BOTH);
          in_f.copy(*in);
          seq_in_f.copy(*seq_in);
          PLEGMA_Propagator<float> *bwd_contract = &seq_in_f;
          PLEGMA_Propagator<float> *fwd_contract = &in_f;

          seq_in_f.apply_gamma(G5);
          seq_in_f.conjugate();

          if (signPer < 0) seq_in_f.scale(-1.0f);

          // TIME(corr3.contractNucleonThrp_local(*bwd_contract, *fwd_contract,
          //                                      0, {G1,G2,G3,G4,G5G4}));
          TIME(corr3_oneD.contractNucleonThrp_oneD(*bwd_contract, *fwd_contract,
                                                   contractGauge, 0,
                                                   {G1, G2, G3, G4, G5G4}));
          TIME(contractNucleonThrp_fiveD_patterns(
              *bwd_contract, *fwd_contract, contractGauge, corr_space, src,
              maxQsq, threep_patterns, max_order));
          // TIME(corr3.writeFile(threep_name_local, corr_file_format));
          TIME(corr3_oneD.writeFile(threep_name_oneD, corr_file_format));
        }

        // Flow output buffers
        PLEGMA_Propagator<double> prop_tmp_b(BOTH);
        PLEGMA_Propagator<double> *out = &prop_tmp_b;
        PLEGMA_Propagator<double> seq_tmp_b(BOTH);
        PLEGMA_Propagator<double> *seq_out = &seq_tmp_b;
        PLEGMA_Gauge<double> gauge_flowed(BOTH);

        TIME(resetFermionFlowSmearedGauge());
        TIME(updateGaugeQuda(gauge, true));

        for (int ic = 1; ic <= n_flow_save; ++ic) {
          const int target_step = flow_schedule->targetStep(ic);
          const int chunk_steps = target_step - step;
          if (chunk_steps <= 0)
            continue;
          const bool keep_flow_gauge = (ic < n_flow_save);

          TIME(fermionFlow_PLEGMA(*out, *in, *seq_out, *seq_in, gauge_flowed,
                                  gauge, chunk_steps, epsilon, t, false, false,
                                  true, keep_flow_gauge, 1));
          std::swap(in, out);
          std::swap(seq_in, seq_out);
          step = target_step;
          t = step * epsilon;
          PLEGMA_printf("  checkpoint %d/%d: step=%d  t=%.6f\n", ic,
                        n_flow_save, step, t);

          // Always evolve through every checkpoint; skip only the expensive
          // 3pt contractions and their files outside the requested output set.
          if (!flow_schedule->save(ic)) {
            PLEGMA_printf(
                "[FLOW_OUTPUT_SKIP] checkpoint=%d requested_tf_over_t0=%.12g\n",
                ic, flow_schedule->nominalRatio(ic));
            continue;
          }
          {
            char tau_tag[32];
            snprintf(tau_tag, sizeof(tau_tag), "_tau%02d",
                     (int)std::lround(t / (0.1 * t0)));
            const std::string base =
                threep_out + "_" + cd.tag + "_dt" + std::to_string(dt_sink) + tau_tag;
            const std::string threep_name_local = base + "_local";
            const std::string threep_name_oneD = base + "_oneD";
            const std::string threep_patterns = base + "_patterns";

            contractGauge.copy(gauge_flowed);

            PLEGMA_Propagator<float> in_f(BOTH);
            PLEGMA_Propagator<float> seq_in_f(BOTH);
            in_f.copy(*in);
            seq_in_f.copy(*seq_in);
            PLEGMA_Propagator<float> *bwd_contract = &seq_in_f;
            PLEGMA_Propagator<float> *fwd_contract = &in_f;

            seq_in_f.apply_gamma(G5);
            seq_in_f.conjugate();
            if (signPer < 0) seq_in_f.scale(-1.0f);
            // TIME(corr3.contractNucleonThrp_local(*bwd_contract,
            // *fwd_contract,
            //                                      0, {G1,G2,G3,G4,G5G4}));
            TIME(corr3_oneD.contractNucleonThrp_oneD(
                *bwd_contract, *fwd_contract, contractGauge, 0,
                {G1, G2, G3, G4, G5G4}));
            TIME(contractNucleonThrp_fiveD_patterns(
                *bwd_contract, *fwd_contract, contractGauge, corr_space, src,
                maxQsq, threep_patterns, max_order));
            // TIME(corr3.writeFile(threep_name_local, corr_file_format));
            TIME(corr3_oneD.writeFile(threep_name_oneD, corr_file_format));
          }
        } // checkpoint loop
      } // tsink loop
    }; // contract_cached_channel

    for (auto &source_seq_data : all_source_seq_data) {
      for (const auto &cd : source_seq_data.seq_channels) {
        contract_cached_channel(source_seq_data, cd);
      }
    }

    all_source_seq_data.clear();
    // print_gpu_mem(pass_name);

    while (not threads.empty()) {
      threads.back().join();
      threads.pop_back();
    }
  }
  finalize();
  return 0;
}
