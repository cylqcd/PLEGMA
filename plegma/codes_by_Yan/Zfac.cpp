/*
Compute the momentum-space propagator and connected unamputated vertices
for one gauge configuration at each momentum in the input list.

Run on Cyclone (cC32 test):
    bash ~/code/glwc3/project2/10_RCs/codex/submit_cC32.sh

Output per momentum in --output-path
------------------------------------
Example tag: px4py4pz4pt11_conf_0300.
    GpropMom_<tag>.dat   (144, 7) text table
    Vloc_<tag>.h5        Local/threep  (T, 1, 4, 4, 3, 3,     16, 2)
    VoneD_<tag>.h5       OneD/threep   (T, 1, 4, 4, 3, 3,  4, 16, 2)
    VtwoD_<tag>.h5       TwoD/threep   (T, 1, 4, 4, 3, 3, 12, 16, 2)  --enable-2D true
    VthreeD_<tag>.h5     ThreeD/threep (T, 1, 4, 4, 3, 3, 24, 16, 2)  --enable-3D true

File details
------------
GpropMom columns: element, time (0), nx, ny, nz, real, imag. The time
coordinate has been Fourier transformed; the nt label is in the filename.
Each HDF5 path above starts at /sx00sy00sz00st00. The same operator group
has mvec (3,), the spatial momentum transfer.
The threep axes are insertion time, transfer (one slot at zero transfer),
left/right spin, left/right colour, derivative tuple (when present),
gamma insertion, and real/imaginary part.

Conventions
-----------
Q(x,p) = sum_y S_+(x,y) exp(+i p.y), with positive twisted mass.
GpropMom(p) = sum_x exp(-i p.x) Q(x,p), without a volume normalization.
Vloc(t,p) = sum_{x spatial} [gamma5 Q(x,p)^dagger gamma5] gamma Q(x,p).
The data use the native twisted basis. The sink FT uses nt + 1/2, and the
default antiperiodic setting applies the matching phase at the source.
Use QUDA_ENABLE_DEVICE_MEMORY_POOL=0 with the current solver wrapper.
*/

#include <PLEGMA.h>
#include <PLEGMA_utils.h>

using namespace plegma;
using namespace quda;

std::vector<double> runtime;
#define TIME(fnc)                                                         \
    runtime.push_back(MPI_Wtime());                                       \
    fnc;                                                                 \
    PLEGMA_printf("TIME for " #fnc " %f sec\n", MPI_Wtime() - runtime.back()); \
    runtime.pop_back()

static std::vector<std::string> listOpt = {"verbosity", "load-gauge", "nsrc", "src-filename"};

int main(int argc, char **argv)
{
    //==================================
    // Initialization
    //==================================
    initializeOptions(argc, argv, true, listOpt);

    std::string boundaryCond = "antiperiodic";
    std::string filesPrefix = "./";
    bool isTwoD = false;
    bool isThreeD = false;
    HGC_options->set("boundary-condition", "Temporal boundary condition: periodic or antiperiodic", verbosity, boundaryCond);
    HGC_options->set("output-path", "Output directory, including the trailing slash", verbosity, filesPrefix);
    HGC_options->set("enable-2D", "Calculate two-derivative vertices", verbosity, isTwoD);
    HGC_options->set("enable-3D", "Calculate three-derivative vertices", verbosity, isThreeD);

    initializePLEGMA();

    {
        //==================================
        // Gauge field and solver
        //==================================
        // The input configuration must already be Landau gauge fixed.
        plegma::PLEGMA_Gauge<double> gauge(BOTH, FIRST_VERTEX);
        TIME(gauge.readFile(latfile, LIME_FORMAT));
        gauge.calculatePlaq();
        initGaugeQuda(gauge, boundaryCond == "antiperiodic");
        plaqQuda();
        if (boundaryCond == "antiperiodic") applyBoundaryConditions(gauge, true);

        std::string confStr = splitStrFwd(latfile, '.');
        if (mu < 0) mu = -mu;
        quda::QUDA_solver solver(mu);

        //==================================
        // Momentum-source propagator
        //==================================
        plegma::PLEGMA_Vector<double> vecIn, vecOut;
        auto setupMomentumPropagator = [&](plegma::PLEGMA_Propagator<double> &out, std::vector<int> mom)
        {
            // A plane wave for each source spin/colour column: isc = 3*spin + colour.
            for (int isc = 0; isc < 12; isc++)
            {
                vecIn.setUnit(std::vector<int>{isc});
                vecIn.mulMomentumPhases(mom, +1);
                if (boundaryCond == "antiperiodic") vecIn.mulThetaPhase(1., true);
                solver.solve(vecOut, vecIn);
                out.absorb(vecOut, isc / 3, isc % 3);
            }
        };

        // Keep the insertion order: it is the gamma axis of the output datasets.
        std::vector<plegma::GAMMAS> gammas = {
            ONE, G1, G2, G3, G4, G5, G5G1, G5G2, G5G3, G5G4,
            S12, S13, S23, S41, S42, S43};
        const int signProps = 0; // No physical-basis projector rotation.
        const bool isZfac = true; // Keep all external spin/colour indices open.

        //==================================
        // Momentum loop
        //==================================
        plegma::PLEGMA_Propagator<double> propR(BOTH, FIRST_VERTEX);
        plegma::PLEGMA_Propagator<double> propL(BOTH, FIRST_VERTEX);
        for (int imom = 0; imom < numSourcePositions; imom++)
        {
            site &s = sourcePositions[imom];
            std::vector<int> mom = {s[0], s[1], s[2], s[3]};
            std::string momStr = "px" + std::to_string(s[0]) + "py" + std::to_string(s[1]) +
                                 "pz" + std::to_string(s[2]) + "pt" + std::to_string(s[3]);
            std::string suffix = "_" + momStr + "_conf_" + confStr;
            PLEGMA_printf("Momentum %d/%d: %s\n", imom + 1, numSourcePositions, momStr.c_str());

            TIME(setupMomentumPropagator(propR, mom));

            // Fourier transform all four sink coordinates for the propagator.
            // FT reads propR; the coordinate-space field remains available below.
            plegma::PLEGMA_FT<double> ft(std::vector<double>{double(mom[0]), double(mom[1]),
                                                           double(mom[2]), mom[3] + 0.5}, 4, false);
            TIME(ft.apply(propR, FT_GEMV, -1));
            ft.writeASCII(filesPrefix + "GpropMom" + suffix + ".dat", 0);

            // gamma5 Hermiticity supplies the opposite-mass backward line.
            // Store its conjugate here; the contraction kernel supplies the transpose.
            propL.copy(propR);
            propL.apply_gamma(G5, LEFT);
            propL.apply_gamma(G5, RIGHT);
            propL.conjugate();

            // Vertices retain every time slice and use zero spatial momentum transfer.
            site source({0, 0, 0, 0});
            plegma::PLEGMA_Correlator<double> corr(MOMENTUM_SPACE, source, 0, HGC_totalL[3]);
            TIME(corr.contractNucleonThrp_local(propL, propR, signProps, gammas, isZfac));
            corr.writeFile(filesPrefix + "Vloc" + suffix, HDF5_FORMAT);

            TIME(corr.contractNucleonThrp_oneD(propL, propR, gauge, signProps, gammas, isZfac));
            corr.writeFile(filesPrefix + "VoneD" + suffix, HDF5_FORMAT);

            if (isTwoD)
            {
                TIME(corr.contractNucleonThrp_twoD(propL, propR, gauge, signProps, gammas, isZfac));
                corr.writeFile(filesPrefix + "VtwoD" + suffix, HDF5_FORMAT);
            }
            if (isThreeD)
            {
                TIME(corr.contractNucleonThrp_threeD(propL, propR, gauge, signProps, gammas, isZfac));
                corr.writeFile(filesPrefix + "VthreeD" + suffix, HDF5_FORMAT);
            }
        }
    } // Release propagators, solver and gauge while MPI/QUDA are still initialized.

    finalize();
    return 0;
}
