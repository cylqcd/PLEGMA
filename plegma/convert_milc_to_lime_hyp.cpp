#include <PLEGMA.h>
#include <PLEGMA_utils.h>

#include <cerrno>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>
#include <sys/stat.h>
#include <vector>

using namespace plegma;
using namespace quda;

namespace {

constexpr std::uint32_t milcMagic = 20103;
constexpr std::streamoff payloadOffset = 4 + 4 * 4 + 64 + 4 + 2 * 4;
constexpr int wordsPerSite = 4 * 3 * 3 * 2;

std::uint32_t swapWord(std::uint32_t word)
{
  return (word >> 24) | ((word >> 8) & 0x0000ff00u)
       | ((word << 8) & 0x00ff0000u) | (word << 24);
}

void readMilcGauge(const std::string &filename, PLEGMA_Gauge<double> &gauge)
{
  static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559,
                "MILC gauge input requires IEEE binary32");

  // MILC v5 stores magic, four extents, a 64-byte timestamp, the site
  // ordering flag, and two checksum words followed by the single-precision
  // links. This reader supports natural site order and checks file length.
  std::ifstream input(filename, std::ios::binary);
  if (!input) PLEGMA_error("Cannot open MILC gauge file %s\n", filename.c_str());

  std::uint32_t magic = 0;
  input.read(reinterpret_cast<char *>(&magic), sizeof(magic));
  const bool swapped = magic != milcMagic && swapWord(magic) == milcMagic;
  if (!input || (magic != milcMagic && !swapped))
    PLEGMA_error("Expected MILC binary gauge magic %u in %s\n", milcMagic, filename.c_str());

  std::uint32_t extents[4] = {};
  std::uint32_t ordering = 0;
  input.read(reinterpret_cast<char *>(extents), sizeof(extents));
  input.ignore(64);
  input.read(reinterpret_cast<char *>(&ordering), sizeof(ordering));
  if (!input) PLEGMA_error("Incomplete MILC header in %s\n", filename.c_str());
  if ((swapped ? swapWord(ordering) : ordering) != 0)
    PLEGMA_error("Expected natural MILC site order (order flag 0) in %s\n", filename.c_str());

  for (int d = 0; d < 4; ++d) {
    const auto extent = swapped ? swapWord(extents[d]) : extents[d];
    if (extent != static_cast<std::uint32_t>(HGC_totalL[d]))
      PLEGMA_error("MILC extent %u in direction %d differs from configured global extent %d\n",
                   extent, d, HGC_totalL[d]);
  }

  constexpr std::streamoff bytesPerSite = wordsPerSite * sizeof(std::uint32_t);
  input.seekg(0, std::ios::end);
  if (input.tellg() != payloadOffset + bytesPerSite * HGC_totalVolume)
    PLEGMA_error("Unexpected MILC file size in %s\n", filename.c_str());

  // Read only this rank's x-lines. Global and local site indices both run
  // x fastest. MILC stores all four links together at each site, whereas
  // PLEGMA stores each link component across all local sites.
  const int lx = HGC_localL[0];
  const int ly = HGC_localL[1];
  const int lz = HGC_localL[2];
  const int lt = HGC_localL[3];
  const int x0 = HGC_procPosition[0] * lx;
  const int y0 = HGC_procPosition[1] * ly;
  const int z0 = HGC_procPosition[2] * lz;
  const int t0 = HGC_procPosition[3] * lt;
  const std::streamoff nx = HGC_totalL[0];
  const std::streamoff ny = HGC_totalL[1];
  const std::streamoff nz = HGC_totalL[2];
  const std::size_t volume = gauge.Total_length();
  std::vector<std::uint32_t> row(lx * wordsPerSite);
  auto *links = gauge.H_elem();

  std::size_t localSite = 0;
  for (int t = 0; t < lt; ++t)
    for (int z = 0; z < lz; ++z)
      for (int y = 0; y < ly; ++y) {
        const auto firstSite = x0 + nx * ((y0 + y) + ny * ((z0 + z) + nz * (t0 + t)));
        const auto offset = payloadOffset + firstSite * bytesPerSite;
        input.seekg(offset);
        if (!input.read(reinterpret_cast<char *>(row.data()), lx * bytesPerSite))
          PLEGMA_error("Cannot read MILC gauge links at byte %lld in %s\n",
                       static_cast<long long>(offset), filename.c_str());

        for (int x = 0; x < lx; ++x, ++localSite)
          for (int word = 0; word < wordsPerSite; ++word) {
            const auto raw = row[x * wordsPerSite + word];
            const auto bits = swapped ? swapWord(raw) : raw;
            float value;
            std::memcpy(&value, &bits, sizeof(value));
            links[2 * ((word / 2) * volume + localSite) + word % 2] = value;
          }
      }

  gauge.load();
}

} // namespace

int main(int argc, char **argv)
{
  initializeOptions(argc, argv, true, {"verbosity", "load-gauge"});
  std::string outputPath;
  HGC_options->set("output-lime", "Output filename for the HYP-smeared gauge links",
                   verbosity, outputPath);
  initializePLEGMA();

  if (latfile.empty() || outputPath.empty())
    PLEGMA_error("Supply both --load-gauge and --output-lime\n");

  // The QUDA helper exchanges host buffers of type double. Check the
  // precision before handing those buffers to QUDA.
  QudaGaugeParam gaugeParam = newQudaGaugeParam();
  setGaugeParam(gaugeParam);
  if (gaugeParam.cpu_prec != QUDA_DOUBLE_PRECISION)
    PLEGMA_error("This converter requires --Q-prec double\n");

  // Refuse to overwrite any existing path, including a symlink to the input.
  struct stat outputInfo;
  if (lstat(outputPath.c_str(), &outputInfo) == 0 || errno != ENOENT)
    PLEGMA_error("Expected a new output path for the LIME file: %s\n", outputPath.c_str());

  {
    PLEGMA_Gauge<double> inputGauge(BOTH);
    PLEGMA_Gauge<double> smearedGauge(BOTH);
    readMilcGauge(latfile, inputGauge);
    PLEGMA_printf("Input MILC plaquette:\n");
    inputGauge.calculatePlaq();

    // gSmear_QUDA uploads the input with periodic gauge links and applies
    // one HYP step with alpha1=0.75, alpha2=0.60 and alpha3=0.30. It also
    // reports the smeared plaquette and returns the links on host and device.
    PLEGMA_printf("Applying one HYP step (0.75, 0.60, 0.30):\n");
    gSmear_QUDA(smearedGauge, inputGauge, false);
    smearedGauge.writeLIME(outputPath, false);
    PLEGMA_printf("Wrote HYP-smeared gauge links to %s\n", outputPath.c_str());
  }

  finalize();
  return 0;
}
