// Own work (MIT). Package P4 provides CreateHipEngine (src/muse_glimmer/hip/)
// and its build block defines MUSE_GLIMMER_HAVE_HIP_ENGINE; until then the
// factory fails with a clear message.
#include "engine_factory.hpp"

#if defined(MUSE_GLIMMER_HAVE_HIP_ENGINE)
#include "hip/hip_engine.hpp"
#endif

namespace muse_glimmer {

std::unique_ptr<Engine> CreateEngine(const ModelFiles& files,
                                     std::size_t context, std::string* error) {
#if defined(MUSE_GLIMMER_HAVE_HIP_ENGINE)
  return CreateHipEngine(files, context, error);
#else
  (void)files;
  (void)context;
  if (error)
    *error =
        "Muse-Glimmer needs its HIP engine, which this build does not "
        "include; there is no CPU serving path";
  return nullptr;
#endif
}

}  // namespace muse_glimmer
