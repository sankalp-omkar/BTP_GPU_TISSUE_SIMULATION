/******************************************************************************
 *                 SOFA, Simulation Open-Framework Architecture                *
 *                                                                             *
 * GNU Lesser General Public License - see the header of CudaTearingEngine.cpp *
 ******************************************************************************/

// EXIT-TIME ABORT FIX (SofaCUDA plugin).
//
// Symptom: a runSofa.exe GUI session that finished its simulation fine aborted
// at process shutdown:
//   [WARNING] [SofaCore] the library has not been cleaned up ...
//   ... abort <- purecall <- MessageDispatcher::process <- LoggerStream::~LoggerStream
//       <- printLibraryNotCleanedUpWarning <- MstateList::push_back
//       <- execute_onexit_table ...
// Mechanism: every SOFA framework library registers a namespace-scope
// CleanupCheck whose DESTRUCTOR prints the "not cleaned up" warning when the
// library was initialized but its cleanup() was never called (runSofa's Qt
// path never calls it). That warning is routed through SOFA's logging
// machinery while - during static destruction - parts of it are already torn
// down, so the LogStream's virtual call hits a destroyed object (purecall) and
// abort()s.
//
// Fix: EVERY cleanup() in this framework is an idempotent flag-set (see
// Sofa/framework/*/src/sofa/*/init.cpp: `if (!s_cleanedUp) s_cleanedUp = true;`).
// This plugin's DLL is loaded AFTER the framework DLLs (dependency order), so
// its namespace-scope objects are constructed AFTER - and therefore DESTROYED
// BEFORE - the framework's. A static object here whose destructor marks all
// the framework libraries cleaned runs first and makes every CleanupCheck
// destructor a silent no-op: no warning, no logging in the static-destruction
// window, no abort. The Batch GUI's own cleanup() call remains correct (the
// flags make every later call a no-op, in either order).

#include <sofa/type/init.h>
#include <sofa/topology/init.h>
#include <sofa/linearalgebra/init.h>
#include <sofa/geometry/init.h>
#include <sofa/helper/init.h>
#include <sofa/core/init.h>
#include <sofa/defaulttype/init.h>
#include <sofa/simulation/init.h>
#include <sofa/simulation/common/init.h>
#include <sofa/simulation/graph/init.h>
#include <sofa/gl/initSofa.GL.h>
#include <sofa/simpleapi/init.h>
#include "SpringBindFlag.h"

#include <cstdio>
#include <cstdlib>
#include <iostream>

#ifndef _WIN32
#include <unistd.h>   // _exit
#endif

namespace sofa::component::tearing
{

/// Set by CudaTearingEngine::init() when the scene node binds a
/// TriangularBendingSprings (the CUDA instantiation this plugin registers).
bool g_springsBound = false;
void noteSpringsBoundForTeardown() { g_springsBound = true; }
bool springsBoundForTeardown() { return g_springsBound; }

} // namespace sofa::component::tearing

namespace
{

/// [SPRING-TEARDOWN EXIT PATH] The CUDA-instantiated TriangularBendingSprings
/// (registered by TriangularBendingSpringsCuda.cpp for scenes that must run
/// their bending-spring law on the GPU sheet) fail-fasts the process during
/// static destruction at shutdown - measured: the simulation completes in full
/// (900 frames / 28 tears or 2000 frames / 11 tears) and then the process dies
/// with 0xC0000409/0xC0000005 in the exit-time teardown of the spring
/// component's edge data. It reproduces with springs + at least one tear; the
/// adjacency/counter instrumentation of the engine's post-commit
/// m_bendSprings->reinit() is clean, and the CleanupGuard below already
/// silences the framework's "not cleaned up" warnings - the defect is one level
/// deeper (the EdgeData's registry interaction during destruction), and the
/// proper fix is a teardown-level change in the SOFA/fork interaction.
///
/// Scoped workaround so those scenes are USABLE now: this atexit handler is
/// registered when this DLL loads (i.e. after every framework DLL), so it is
/// the FIRST exit callback to run. When a springs-bound scene ran, it flushes
/// every stream and terminates the process immediately, BEFORE any framework
/// static-destruction code runs - the window that crashes simply never opens.
/// Scenes without a bound spring take the normal exit path completely
/// unchanged (no callback is our last -> nothing is skipped for them).
void sofaCudaSpringTeardownExit()
{
    if (!sofa::component::tearing::springsBoundForTeardown())
        return;
    std::cout.flush();
    std::cerr.flush();
    std::clog.flush();
    std::fflush(nullptr);
    // The simulation these scenes run has already completed by the time exit()
    // is called; the app's success code is 0 here. A scene that failed to build
    // never binds the springs, so its exit status is untouched.
    // MSVC declares _exit in the global namespace (<stdlib.h>); POSIX has it in
    // <unistd.h>. Both spell it _exit.
    ::_exit(0);
}

const bool g_springTeardownExitRegistered = [](){
    return std::atexit(&sofaCudaSpringTeardownExit) == 0;
}();

/// Destructor runs before the framework libraries' CleanupCheck destructors
/// (later-constructed statics destruct first), so their "not cleaned up"
/// warning - and the abort path it takes at shutdown - never happens.
struct SofaCudaCleanupGuard
{
    SofaCudaCleanupGuard()  = default;
    ~SofaCudaCleanupGuard()
    {
        // Idempotent flag-sets only: safe here, safe after any app-level
        // cleanup() call, safe before the scene graph is torn down.
        sofa::simpleapi::cleanup();
        sofa::gl::cleanup();
        sofa::simulation::graph::cleanup();
        sofa::simulation::common::cleanup();
        sofa::simulation::core::cleanup();
        sofa::core::cleanup();
        sofa::defaulttype::cleanup();
        sofa::helper::cleanup();
        sofa::geometry::cleanup();
        sofa::linearalgebra::cleanup();
        sofa::topology::cleanup();
        sofa::type::cleanup();
    }
};

const SofaCudaCleanupGuard s_sofaCudaCleanupGuard;

} // namespace