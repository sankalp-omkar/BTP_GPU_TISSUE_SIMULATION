#pragma once

// Shared flag for the scoped exit fast-path (see CleanupGuard.cpp): set by the
// engine when a TriangularBendingSprings is bound in the scene node, consumed
// by the atexit handler that avoids the crashing CUDA-spring teardown.
namespace sofa::component::tearing
{

void noteSpringsBoundForTeardown();
bool springsBoundForTeardown();

} // namespace sofa::component::tearing