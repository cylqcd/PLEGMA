/*
 * Charged N -> Delta three-point functions with a fixed Delta sink.
 * whichParticle selects the three-point channels:
 *   proton (default): p(uud) -- ubar Gamma d --> Delta++(uuu)
 *   neutron:          n(ddu) -- dbar Gamma u --> Delta-(ddd)
 *   both:             run the two channels from the same forward solves
 *
 * Each source position produces four two-point datasets: NP (p), N0 (n),
 * D (Delta++) and Dminus (Delta-). An empty tSinks requests only these.
 * Each requested separation adds MprotonUbarD and/or MneutronDbarU in
 * separate files. The extra charged channel needs its own sink-sequential
 * solves, but both channels reuse the two light forward propagators.
 */
#include <cmath>
#include <PLEGMA.h>
#include <PLEGMA_utils.h>

std::vector<double> runtime;
#define TIME(fnc)  runtime.push_back(MPI_Wtime()); fnc;			\
  PLEGMA_printf("TIME for "#fnc" %f sec\n", MPI_Wtime()-runtime.back()); \
  runtime.pop_back()

std::vector<std::thread> threads;
//#define THREAD(fnc) threads.push_back(std::thread([=]() { TIME(fnc); }))
#define THREAD(fnc) saveTuneCache(false); TIME(fnc)

using namespace plegma;
using namespace quda;
static std::vector<std::string> listOpt = { "verbosity", "load-gauge", "nsmear-APE", "alpha-APE", "nsmear-gauss", 
                                            "alpha-gauss","momlist-filename","momlisttwopt-filename",
                                            "momlistthreept-filename","nsrc", "src-filename", "maxQsq",
                                            "twop-filename", "corr-file-format", "corr-space", "tSinks",
                                            "Projs", "threep-filename","confnumber"}; 
    


int main(int argc, char **argv) {
  initializeOptions(argc, argv, true, listOpt);
  //================ Add your options in this between initializeOptions and initializePLEGMA ================//
  std::vector<double> mu_s;
  std::vector<double> mu_c;
  double mu_ud = mu;
  double mu_ud_factor[QUDA_MAX_MG_LEVEL];
  for(int i=0;i<QUDA_MAX_MG_LEVEL;i++) mu_ud_factor[i] = mu_factor[i];
  int nsmearGauss_s = nsmearGauss/2;
  int nsmearGauss_c = 0;
  int startSource = 0;
  int confnumber_int;                

  std::string prOrNt = "proton";
  std::string srcInputFile = "./input.src";
  std::string outdiagramPrefix="";


  std::vector<GAMMAS_SCATT> glist_source_nucleon={CG_5};
  std::vector<GAMMAS_SCATT> glist_sink_nucleon={CG_5};

  std::vector<GAMMAS_SCATT> glist_source_delta={CG_1,CG_2,CG_3};
  std::vector<GAMMAS_SCATT> glist_sink_delta={CG_1,CG_2,CG_3};

  std::vector<GAMMAS_SCATT> glist_sink_meson={G_5};
  std::vector<GAMMAS_SCATT> glist_source_meson={G_5};

  std::vector<GAMMAS_SCATT> glist_source_nucleon_unpaired={ID};
  std::vector<GAMMAS_SCATT> glist_sink_nucleon_unpaired={ID};
  std::vector<GAMMAS_SCATT> gammas_insertion = {ID,G_1,G_2,G_3,G_4,G_5,G_5_G_1,G_5_G_2,G_5_G_3,G_5_G_4,S_12,S_13,S_23,S_41,S_42,S_43};

  std::vector<GAMMAS> gammas = {ONE,G1,G2,G3,G4,G5,G5G1,G5G2,G5G3,G5G4,S12,S13,S23,S41,S42,S43};

  auto add_options = [&](Options& options) {
    options.set("mu-s", "List of mu_s to run for the strange quark in baryons", verbosity, mu_s);
    options.set("mu-c", "List of mu_c to run for the charm quark in baryons", verbosity, mu_c);
    options.set("nsmear-gauss-s", "Number of Gaussian smearing step for the strange quark propagator", verbosity, nsmearGauss_s);
    options.set("nsmear-gauss-c", "Number of Gaussian smearing step for the charm quark propagator", verbosity, nsmearGauss_c);
    options.set("whichParticle", "Charged three-point channel: proton, neutron, or both", verbosity, prOrNt);
    options.set("src-input-file", "Use the file to update option at every source. The file searched is [src-input-file]+str(n) where n is the source (0, 1, ...)", verbosity, srcInputFile);
    options.set("start-src", "The index of the source position where to start the calculation", verbosity, startSource);
    options.set("outdiagramPrefix", "Prefix of the resulting diagrams", verbosity, outdiagramPrefix);
    options.set("confnumber", "Integer determining the index of the gauge configuration", verbosity, confnumber_int);
		     };
  add_options(*HGC_options);

  std::string outfilename;

  //=========================================================================================================//
  initializePLEGMA();

  {
    PLEGMA_Gauge<double> smearedGauge(BOTH);
    PLEGMA_Gauge<float> contractGauge(BOTH);
    {
      // Reading from Lime file and loading to device
      PLEGMA_Gauge<double> gauge;
      gauge.readFile(latfile, LIME_FORMAT);
      gauge.calculatePlaq();
      
      // QUDA receives the original links for the Dirac solves.
      initGaugeQuda(gauge, true);
      plaqQuda();
      
      // APE-smeared links are used for Gaussian quark-field smearing.
      TIME(smearedGauge.APEsmearing(gauge, nsmearAPE, alphaAPE, 3));
      PLEGMA_printf("Plaquette after smearing:\n");
      smearedGauge.calculatePlaq();

      // Boundary-conditioned copy inherited from the covariant-derivative path.
      // The local-current contractions below require no gauge-link argument.
      contractGauge.copy(gauge);
      applyBoundaryConditions(contractGauge,true);
    }

    // Initialize in the light sector. The propagator and sequential paths
    // update the solver when they change the signed twisted mass.
    updateOptions(LIGHT);
    TIME(QUDA_solver solver(mu,1));

    std::string given_twop_filename = twop_filename;
    std::string given_threep_filename = threep_filename;

    // Use a four-digit configuration number in the output filenames.
    char *ssource;
    asprintf(&ssource,"%04d", confnumber_int);
    std::string confnumber= ssource;
    free(ssource);

    //Reading the momentum lists
    PLEGMA_printf("###Momentum list read from : %s", pathListMomenta_threept.c_str());
    momList sourcemomentumList_threept(4,pathListMomenta_threept,{1,2,3,});
    PLEGMA_printf("N momenta in sourcemomentumList: %d",sourcemomentumList_threept.size());
    // The shared N-pion current format stores four momentum triplets:
    //   (pi2, pf1, pf2, pc) = (source pion, sink nucleon, sink pion, current).
    // Momentum conservation fixes the implicit source nucleon momentum
    // pi1 = pf1 + pf2 + pc - pi2 in the table's Fourier sign convention.
    // The momList total with {1,2,3} sums the stored triplets on the right before
    // subtracting pi2. A two-hadron sink at rest obeys pf1 + pf2 = 0.
    //
    // For N -> Delta we reuse the same format with pi2 = pf2 = 0.
    // The driver filters pi2 to zero. Set pf2 to zero in the input table.
    // The sequential source takes its Delta momentum from pf1, so a
    // Delta at rest requires pf1 = 0 as well. Then pi1 = pc.

    momList sourcemomentumList_twopt(3,pathListMomenta_twopt,{1,2,});
    // Two-point rows store (pi2, pf1, pf2): source pion, sink nucleon,
    // and sink pion momenta from the shared N-pion table format.
    // The total momentum is P = pf1 + pf2 (zero-based triplets 1 and 2),
    // so the implicit source nucleon momentum is pi1 = P - pi2.
    // This single-baryon driver reads pf1 directly for both N and Delta.
    // Use (0, p, 0) as the three triplets for a baryon with momentum p.

    if(sourcemomentumList_twopt.empty())
     PLEGMA_error("twopt momentumList empty");
    if(sourcemomentumList_threept.empty())
     PLEGMA_error("threept momentumList empty");



    
    for(int isource = startSource; isource < numSourcePositions; isource++){

      asprintf(&ssource,"sx%02dsy%02dsz%02dst%03d", sourcePositions[isource][0], sourcePositions[isource][1], sourcePositions[isource][2], sourcePositions[isource][3]);
      std::string sourcepositiontext= (std::string)"_" + ssource;
      free(ssource);

      auto twoPointMomenta = sourcemomentumList_twopt.uniq_p(1);
      momList list_mpf1_twopt(1, {twoPointMomenta}, {0});

      site& source = sourcePositions[isource];
      site source_reduction=site({0,0,0,sourcePositions[isource][DIM_T]});

      PLEGMA_printf("\n ### Calculations for source-position %d - %02d.%02d.%02d.%02d begin now ###\n\n",
		    isource, source[0], source[1], source[2], source[3]);
      updateOptions(srcInputFile + std::to_string(isource), listOpt, add_options);
      if (prOrNt != "proton" && prOrNt != "neutron" && prOrNt != "both")
        PLEGMA_error("Invalid whichParticle=%s (expected proton, neutron, or both)", prOrNt.c_str());
      const bool runProton = !tSinks.empty() && prOrNt != "neutron";
      const bool runNeutron = !tSinks.empty() && prOrNt != "proton";


      PLEGMA_Gauge3D<double> smearedGauge3D;
      smearedGauge3D.absorb(smearedGauge, source[DIM_T]);

      auto computePropagator = [&](PLEGMA_Propagator<float>& prop_SS, PLEGMA_Propagator<float>& prop_SL,
				   double run_mu, WHICHFLAVOR fl, int nSmear,  bool finalize) {
				 // ensuring mu value
				 if(mu != run_mu) {
				   updateOptions(fl);
				   mu = run_mu;
				   solver.UpdateSolver();
				 }
				 for(int isc = 0 ; isc < 12 ; isc++){
				   PLEGMA_Vector<double> vectorInOut;
				   { // Smearing the source
				     PLEGMA_Vector3D<double> vector1, vector2;
				     vector1.pointSource(source, isc/3, isc%3, DEVICE);
				     TIME(vector2.gaussianSmearing(vector1, smearedGauge3D, nSmear, alphaGauss));
				     vectorInOut.absorb(vector2,source[DIM_T]);
				   }
				   // Inverting
				   PLEGMA_printf("Going to invert %s for component %d\n",
						 fl==LIGHT ? "LIGHT" : (fl == STRANGE ? "STRANGE" : "CHARM"), isc);
#if 1
                                   {
                                    PLEGMA_Vector<double> vectorAuxD;
                                    TIME(vectorAuxD.rotateToPhysicalBasis(vectorInOut,run_mu/abs(run_mu)));
                                    TIME(vectorInOut.copy(vectorAuxD));
                                   }
#endif

				   TIME(solver.solve(vectorInOut, vectorInOut));
#if 1
                                   {
                                     PLEGMA_Vector<double> vectorAuxD;
                                     TIME(vectorAuxD.rotateToPhysicalBasis(vectorInOut,run_mu/abs(run_mu)));
                                     TIME(vectorInOut.copy(vectorAuxD));
                                   }
#endif

				   if(prop_SL.getAllocation() != NONE) {
				     PLEGMA_Vector<float> vectorAuxF;
				     vectorAuxF.copy(vectorInOut);
				     prop_SL.absorb(vectorAuxF, isc/3, isc%3);
				   }
				   { // Smearing the solution
				     PLEGMA_Vector<double> vectorAuxD;
				     PLEGMA_Vector<float> vectorAuxF;
				     TIME(vectorAuxD.gaussianSmearing(vectorInOut, smearedGauge, nSmear, alphaGauss));
				     vectorAuxF.copy(vectorAuxD);
				     prop_SS.absorb(vectorAuxF, isc/3, isc%3);
				   }
				 }
				 if(finalize) {
				   prop_SS.rotateToPhysicalBase_device(run_mu/abs(run_mu));
				   prop_SS.applyBoundaries_device(source[DIM_T]);
				 }
			       };

      char * src_string;
      asprintf(&src_string, "_sx%02dsy%02dsz%02dst%03d", source[0], source[1], source[2], source[3]);
      twop_filename = given_twop_filename + src_string + ".h5";
      threep_filename = given_threep_filename + src_string;
      free(src_string);
      
      PLEGMA_Propagator<float> propUP;
      PLEGMA_Propagator<float> propDN;

#if 1
      {
        // Keep the source-smeared, sink-local copy for each flavor that
        // propagates from the nucleon source to a requested current.
        PLEGMA_Propagator<float> propUP_SL(runNeutron ? BOTH : NONE);
        PLEGMA_Propagator<float> propDN_SL(runProton ? BOTH : NONE);

        TIME(computePropagator(propUP, propUP_SL, mu_ud, LIGHT, nsmearGauss, false));
        TIME(computePropagator(propDN, propDN_SL, -mu_ud, LIGHT, nsmearGauss, false));

        // Reuse the same forward solves for all four two-point functions.
        for (bool isProton : {true, false}) {
          const std::string deltaLabel = isProton ? "D" : "Dminus";
          // The two identical flavors in the nucleon are also the two
          // spectators in the charged three-point function.
          auto& majorityProp = isProton ? propUP : propDN;
          auto& minorityProp = isProton ? propDN : propUP;

          {
            PLEGMA_ScattCorrelator<float> corrN(sourcePositions[isource], list_mpf1_twopt);
            corrN.initialize_diagram(glist_source_nucleon_unpaired, glist_sink_nucleon_unpaired,
                                     glist_source_nucleon, glist_sink_nucleon, isProton ? "NP" : "N0");
            PLEGMA_ScattCorrelator<float> reductionsT1N(source_reduction, twoPointMomenta);
            PLEGMA_ScattCorrelator<float> reductionsT2N(source_reduction, twoPointMomenta);
            TIME(reductionsT1N.T1(glist_source_nucleon, glist_sink_nucleon, majorityProp, minorityProp, majorityProp));
            TIME(reductionsT2N.T2(glist_source_nucleon, glist_sink_nucleon, majorityProp, minorityProp, majorityProp));
            TIME(corrN.N_diagrams(reductionsT1N, reductionsT2N));
            TIME(corrN.apply_phase());
            TIME(corrN.apply_sign("N"));
            TIME(corrN.applyBoundaryConditions(true));
            TIME(corrN.writeHDF5(outdiagramPrefix + confnumber + sourcepositiontext + "_N"));
          }

          {
            // Three identical quarks select maximal |I3| = 3/2.
            // Keep the C*gamma_i vector-spinor components for spin projection
            // when analyzing the two-point function.
            PLEGMA_ScattCorrelator<float> corrD(sourcePositions[isource], list_mpf1_twopt);
            corrD.initialize_diagram(glist_source_nucleon_unpaired, glist_sink_nucleon_unpaired,
                                     glist_source_delta, glist_sink_delta, deltaLabel);
            PLEGMA_ScattCorrelator<float> reductionsT1(source_reduction, twoPointMomenta);
            PLEGMA_ScattCorrelator<float> reductionsT2(source_reduction, twoPointMomenta);
            TIME(reductionsT1.T1(glist_source_delta, glist_sink_delta, majorityProp, majorityProp, majorityProp));
            TIME(reductionsT2.T2(glist_source_delta, glist_sink_delta, majorityProp, majorityProp, majorityProp));
            TIME(corrD.D_diagrams(reductionsT1, reductionsT2));
            TIME(corrD.apply_phase());
            TIME(corrD.apply_sign("D"));
            TIME(corrD.applyBoundaryConditions(true));
            TIME(corrD.writeHDF5(outdiagramPrefix + confnumber + sourcepositiontext + "_" + deltaLabel));
          }
        }

        if (runProton || runNeutron) {
          // Select the rows with zero source pion momentum. The input
          // table supplies pf2 = 0 and the desired Delta momentum pf1.
          const std::vector<int> zeroMomentum = {0, 0, 0};
          momList chargedMomenta = sourcemomentumList_threept.extract(zeroMomentum, 0);
          if (chargedMomenta.empty())
            PLEGMA_error("The charged three-point momentum list has no zero spectator momentum entries");

          auto sinkMomenta = chargedMomenta.uniq_p(1);
          // Finish all separations for one channel before switching the
          // signed sequential mass, so the solver is updated at most once
          // per channel for this source.
          for (bool isProton : {true, false}) {
            if (!(isProton ? runProton : runNeutron))
              continue;
            const WHICHPARTICLE nucleon = isProton ? PROTON : NEUTRON;
            const std::string particleName = isProton ? "proton" : "neutron";
            auto& spectatorProp = isProton ? propUP : propDN;

            // Forward convention: u solves at +mu_ud and d at -mu_ud.
            // The sink-sequential solve starts at the sink. Gamma5 conjugation
            // reconstructs the reversed line with the opposite twist sign
            // (D(mu)^dagger = gamma5 D(-mu) gamma5 in the twisted basis).
            // Thus p -> Delta++ solves at -mu_ud to reconstruct an active u,
            // and n -> Delta- solves at +mu_ud to reconstruct an active d.
            const double sequentialMu = isProton ? -mu_ud : mu_ud;
            const int twistSign = sequentialMu > 0 ? 1 : -1;
            // Kernel selector 6 sums its three reduced Wick terms.
            // Sigma below selects C*gamma_i at the Delta, independently of
            // the Wick selector. This driver uses the kernel's normalization.
            constexpr int fullWickSum = 6;
            auto& forwardProp = isProton ? propDN_SL : propUP_SL;
            const std::string chargedCurrent = isProton ? "UbarD" : "DbarU";

            if (mu != sequentialMu) {
              updateOptions(LIGHT);
              mu = sequentialMu;
              solver.UpdateSolver();
            }

            for (int separation : tSinks) {
              if (separation < 0 || separation >= HGC_totalL[3])
                PLEGMA_error("Invalid source-sink separation %d", separation);
              const int sinkTime = (source[3] + separation) % HGC_totalL[3];
              // Apply the baryon antiperiodic sign if the sink crosses the
              // temporal lattice boundary relative to the source.
              const bool wraps = source[3] + separation >= HGC_totalL[3];

              PLEGMA_ScattCorrelator<float> corrCharged(source, chargedMomenta, separation + 1);
              corrCharged.initialize_diagram(glist_source_nucleon_unpaired, glist_sink_nucleon_unpaired,
                                             glist_source_nucleon, glist_sink_delta, gammas_insertion,
                                             "M" + particleName + chargedCurrent);

              PLEGMA_Propagator3D<float> spectator;
              spectator.absorb(spectatorProp, sinkTime);
              PLEGMA_Gauge3D<double> sinkGauge;
              sinkGauge.absorb(smearedGauge, sinkTime);

              for (size_t ip = 0; ip < sinkMomenta.size(); ++ip) {
                auto& sinkMomentum = sinkMomenta[ip];
                auto insertionMomenta = chargedMomenta.extract(sinkMomentum, 1).uniq_p(3);
                momList insertionList(1, {insertionMomenta}, {0});

                // Store the upper 2x2 open Dirac block via the P_ab selectors.
                // These entries are sufficient to form the standard rest-frame
                // positive-energy spin traces in this gamma basis.
                for (int alpha = 0; alpha < 2; ++alpha) {
                  for (int beta = 0; beta < 2; ++beta) {
                    const auto projector = get_projector(alpha, beta);
                    for (size_t sigma = 0; sigma < glist_sink_delta.size(); ++sigma) {
                      PLEGMA_Propagator<float> sequentialProp;
                      for (int spin = 0; spin < N_SPINS; ++spin) {
                        for (int color = 0; color < N_COLS; ++color) {
                          PLEGMA_Vector<double> solution;
                          {
                            PLEGMA_Vector3D<float> sequentialSource;
                            sequentialSource.seqSourceNucleonDelta(
                                spectator, CG_5, glist_sink_delta[sigma], projector,
                                nucleon, spin, color, fullWickSum);
                            sequentialSource.mulMomentumPhases(sinkMomentum, -1);
                            sequentialSource.conjugate();
                            sequentialSource.apply_gamma(G5);

                            PLEGMA_Vector3D<double> sourceDouble, smearedSource;
                            sourceDouble.copy(sequentialSource);
                            TIME(smearedSource.gaussianSmearing(sourceDouble, sinkGauge, nsmearGauss, alphaGauss));
                            solution.absorb(smearedSource, sinkTime);
                          }

                          const double norm = solution.norm();
                          if (!std::isfinite(norm) || norm < 0)
                            PLEGMA_error("Invalid sequential source norm for spin %d and color %d", spin, color);
                          // Restore the original source norm after the solve.
                          // A zero right-hand side gives a zero column and
                          // can go directly into the sequential propagator.
                          if (norm > 0) {
                            solution.scale(1 / norm);
                            if (projector > 7) {
                              PLEGMA_Vector<double> rotated;
                              TIME(rotated.rotateToPhysicalBasis(solution, twistSign));
                              TIME(solution.copy(rotated));
                            }
                            TIME(solver.solve(solution, solution));
                            if (projector > 7) {
                              PLEGMA_Vector<double> rotated;
                              TIME(rotated.rotateToPhysicalBasis(solution, twistSign));
                              TIME(solution.copy(rotated));
                            }
                            solution.scale(norm);
                          }

                          PLEGMA_Vector<float> column;
                          column.copy(solution);
                          sequentialProp.absorb(column, spin, color);
                        }
                      }

                      // Complete the gamma5/conjugation convention for the
                      // backward line, then contract with the forward line.
                      // The local contraction uses rotation mode 0 because
                      // the propagators for these open projectors were rotated
                      // on the inversion path.
                      sequentialProp.apply_gamma(G5);
                      sequentialProp.conjugate();
                      PLEGMA_ScattCorrelator<float> corr(source, insertionList, separation + 1);
                      TIME(corr.contractNucleonThrp_local(sequentialProp, forwardProp, 0, gammas));
                      if (wraps)
                        for (size_t iv = 0; iv < corr.getTotalSize() * 2; ++iv)
                          corr.H_elem()[iv] *= -1;
                      // ip indexes the unique sink momenta of chargedMomenta,
                      // the same table used to initialize the HDF5 correlator.
                      corrCharged.absorbSourceSinkSpinMom(corr, alpha, beta, sigma, ip);
                    }
                  }
                }
              }

              const std::string prefix = outdiagramPrefix + confnumber + sourcepositiontext
                                         + "_dt" + std::to_string(separation) + "_" + particleName;
              TIME(corrCharged.writeHDF5(prefix + (isProton ? "ubardn" : "dbarup")));
            }
          }
        }
      }
#endif
    }
    while(not threads.empty()) {threads.back().join(); threads.pop_back();}
  }

  finalize();
  return 0;
}
