# GPU Simulation Call Flow: Initialization Through One Combined SOFA Timestep

> **Scenes covered:** Sections 1–12 trace the earlier `validation/tearing/gpu_fem_collision_tearing.scn` penalty-response path. Section 13 traces the newer `validation/integration/triangle_gpu_fem_constraint_tearing_reduced.scn` path, which combines Puru's triangular CUDA FEM, Arfin's GPU collision detection and constraint response, and Akshit's updated tearer. The 100x100 scene is a separate benchmark.
>
> **2026-12-08 update:** the earlier penalty scene remains a separate path. The newer constraint scene uses `contactFilter="reduced"` for a nonredundant manifold with VF, FV, and EE feature paths, and refreshes Optim FEM stress from the response-corrected position at `AnimateEndEvent` without adding FEM force a second time. The mass-index replay fixes direct GPU topology commits. A follow-up activated `inciseOnlyTear`: GPU crack detection/marching hands the path to SOFA's CPU `InciseAlongEdgeList`, with repeated-edge and disconnected-path cleanup. The main scene committed one 4-edge cut (3 seam vertices) followed by 27 active-contact samples with converged CPU references. The reduced-contact scene committed one 15-edge cut (14 seam vertices); its maximum seam gap reached 0.6104 scene units and the following 18 active-contact samples had converged CPU references. See section 13 and the updated verification documents. GUI appearance and repeated-tear robustness remain to validate.
>
> **Reading signatures:** C++ formal arguments are named and typed in section 3. The physical meaning is beside the signature. `()` means no explicit arguments; the function reads SOFA links, component data, or member/device buffers. `void` means no returned value; the function can still change state through references, pointers, events, or device writes.

## 1. Scene, data, and physical terms

The combined demo uses a 101x71 CUDA tissue sheet (14,000 triangles), a moving CUDA blade, `CudaVec3f` mechanical states, GPU collision, penalty contact, triangular FEM, and tearing. It is a synthetic membrane demonstration, not an anatomical brain or haptic validation.

- `VecCoord`: one 3D position `(x,y,z)` per mesh vertex. `VecDeriv` represents velocity, force, or displacement increment depending on the call.
- Triangle connectivity: integer vertex IDs grouped in threes. A model pair names two entire collision surfaces; a contact record names local triangle features and their closest points/weights.
- `addForce` accumulates force. `addDForce(dx, df)` applies a force-field tangent to a trial displacement for the implicit solve.
- Stretching produces tensile strain and restoring force toward rest shape. Compression produces compressive strain and force in the opposite direction, also tending toward rest shape.
- Shared memory is block-local scratch; registers hold per-thread temporaries. Most mesh/work arrays reside in GPU global memory.

## 2. Initialization: process start to ready scene


**What the initialized data mean:** initialization wires references to the scene graph, mechanical states, mesh topology, material properties and backend buffers. It does not calculate deformation or contact yet. Every no-argument `init()` reads those linked objects/configuration and prepares caches/device storage; section 3 gives the complete timestep trace and physical meanings.


This section starts from the executable and follows the project-specific path. SOFA's generic object construction machinery has many callbacks; only calls that establish this scene and these components are listed.

### 2.1 Executable and scene load

1. `int main(int argc, char** argv)` in `applications/projects/runSofa/Main.cpp`
   - **C++ inputs and meaning:** `argc: int` is the number of command-line tokens; `argv: char**` points to the array of null-terminated command-line strings. Those strings contain GUI selection, plugin options, and the scene path.
   - **C++ return:** `int`, the process exit code (the scene run's status).
   - **Side effect/data flow:** parses arguments into `fileName`, GUI selection, and plugin-loading configuration; later initializes and passes the root node.
   - The `main` function processes plugin/GUI options and delegates scene loading to the selected GUI/scene loader path.

2. `sofa::simulation::NodeSPtr sofa::simulation::node::load(const std::string& filename, bool reload, const std::vector<std::string>& sceneArgs)` in `runSofa::main`; this forwards through `sofa::simulation::SceneLoader::load(const std::string& filename, bool reload, const std::vector<std::string>& sceneArgs)` to the concrete XML loader selected for `.scn`.
   - **C++ inputs and meaning:** `filename: const std::string&` is the scene file path; `reload: bool` requests reloading an already-loaded scene; `sceneArgs: const std::vector<std::string>&` supplies scene-specific string arguments. The XML text is read from `filename` by the loader; it is not a separate argument to these APIs.
   - **C++ return:** `sofa::simulation::NodeSPtr`, a shared pointer to the populated root node (the concrete XML loader's parsing helpers are loader-specific).
   - **Side effect/data flow:** populates that node with the requested components and data links.
   - XML `<RequiredPlugin>` declarations trigger loading/availability checks for referenced plugins before the corresponding scene components can be instantiated.

3. `void sofa::simulation::node::initRoot(sofa::simulation::Node* root)` in `runSofa::main`
   - **C++ input and meaning:** `root: sofa::simulation::Node*` is the raw pointer obtained from `groot.get()`, the scene loader's root graph.
   - **C++ return:** `void`.
   - **Side effect/data flow:** initializes the graph, component states, links, and simulation pipeline.
   - SOFA initializes scene objects and their components; constructors establish `Data` defaults, then each object's `init()` resolves/validates links and prepares state.

4. `int sofa::gui::common::GUIManager::MainLoop(sofa::simulation::NodeSPtr groot, const char* filename)` (called after scene initialization in `Main.cpp`)
   - **C++ inputs and meaning:** `groot: NodeSPtr` is the shared pointer to the initialized SOFA root graph; `filename: const char*` is the null-terminated path of the scene being run.
   - **C++ return:** `int` GUI loop status/error code.
   - **Side effect/data flow:** runs GUI loop; animation ticks call the animation loop's `step` method when animation is enabled.

### 2.2 Plugin registration and component creation

For `SofaGpuCollision`:

1. Plugin loader calls `void SofaGpuCollision::initExternalModule()` from `applications/plugins/SofaGpuCollision/src/SofaGpuCollision/init.cpp`.
   - **C++ inputs:** none (`()`).
   - **C++ return:** `void`.
   - **Side effect/data flow:** registers plugin name `SofaGpuCollision` with SOFA's `PluginManager`.

2. Plugin loader calls `void SofaGpuCollision::registerObjects(sofa::core::ObjectFactory* factory)`.
   - **C++ input and meaning:** `factory: sofa::core::ObjectFactory*` is SOFA's mutable registry to which the plugin adds component constructors.
   - **C++ return:** `void`.
   - **Side effect/data flow:** adds factory registrations for `GpuCollisionBroadPhase`, `GpuCollisionNarrowPhase`, `GpuCollisionPipeline`, and `CudaContactPenaltyForceField`.
   - Exact registration sequence: `registerGpuCollisionBroadPhase` -> `registerGpuCollisionNarrowPhase` -> `registerGpuCollisionPipeline` -> `registerCudaContactPenaltyForceField`.
   - Each helper has signature `void SofaGpuCollision::registerGpuCollisionBroadPhase(sofa::core::ObjectFactory* factory)`, `void SofaGpuCollision::registerGpuCollisionNarrowPhase(sofa::core::ObjectFactory* factory)`, `void SofaGpuCollision::registerGpuCollisionPipeline(sofa::core::ObjectFactory* factory)`, and `void SofaGpuCollision::registerCudaContactPenaltyForceField(sofa::core::ObjectFactory* factory)`. In every case `factory` is the destination component registry; the helpers return `void`.

3. XML object factory calls `sofa::core::objectmodel::BaseObject::SPtr sofa::core::ObjectFactory::createObject(sofa::core::objectmodel::BaseContext* context, sofa::core::objectmodel::BaseObjectDescription* description)` for each component.
   - **C++ inputs and meaning:** `context` points to the SOFA node/context where the component will be attached; `description` points to the parsed XML element containing its class name, attributes, and links. Class name and XML `Data` are fields in the description, not separate arguments to this overload.
   - **C++ return:** `sofa::core::objectmodel::BaseObject::SPtr`, a shared pointer to the created component (or an empty pointer on failure).
   - **Side effect/data flow:** component instances are attached to the root or child node.
   - Constructors set defaults; XML values override them. The solver, FEM force field, collision components, and mechanical states also come from their SOFA component plugins.

### 2.3 Custom pipeline initialization chain

1. `void SofaGpuCollision::GpuCollisionPipeline::init()` in `GpuCollisionPipeline.cpp`
   - **C++ inputs:** none (`()`). The scene context and `skipGpuBoundingTrees` are component members populated from the graph/XML; they are not formal parameters.
   - **Work:** finds collision models, `Intersection`, broad phase, and narrow phase below the context; creates a `GpuSubCollisionPipeline`; links those objects and depth; calls its `init()`; adds it as a slave; then calls `CompositeCollisionPipeline::init()`.
   - **Return:** `void`.
   - **Side effect/data flow:** creates and attaches a composite pipeline with one subpipeline referencing the scene's collision models and algorithms.

2. `void SofaGpuCollision::GpuSubCollisionPipeline::doInit()`
   - **C++ inputs:** none (`()`). It reads the linked collision-model list, intersection method, broad phase, and narrow phase from its SOFA component links.
   - **C++ return:** `void`.
   - **Side effect/data flow:** sets its component state to `Valid` only if all required references exist; otherwise marks it invalid and logs an error.

3. `void SofaGpuCollision::GpuCollisionBroadPhase::init()`
   - **C++ inputs:** none (`()`). It reads configured `enableGPU`, `allowCPUFallback`, and logging fields from component `Data` members.
   - **Calls:** `void sofa::component::collision::detection::algorithm::BruteForceBroadPhase::init()` -> `SofaGpuCollision::backend::BackendStatus SofaGpuCollision::backend::probe()`; each takes no explicit arguments. `BackendStatus` reports backend availability and diagnostic text.
   - **Return:** `void` from `GpuCollisionBroadPhase::init`; nested `backend::probe()` returns `BackendStatus`.
   - **Side effect/data flow:** stores `BackendStatus.available` in `m_backendAvailable` and may log the diagnostic. This probes availability; it does not compute pairs yet.

4. `void SofaGpuCollision::GpuCollisionNarrowPhase::init()`
   - **C++ inputs:** none (`()`). It reads GPU, dense-grid, and proximity options from component `Data` members.
   - **Calls:** `void sofa::component::collision::detection::algorithm::BVHNarrowPhase::init()` -> `void SofaGpuCollision::backend::clearRecordedContactHandles()` -> `SofaGpuCollision::backend::BackendStatus SofaGpuCollision::backend::probe()`; each takes no explicit arguments. The clear operation resets the host registry; probe returns availability/diagnostic status.
   - **Return:** `void` from `GpuCollisionNarrowPhase::init`; nested `backend::clearRecordedContactHandles()` returns `void`, and `backend::probe()` returns `BackendStatus`.
   - **Side effect/data flow:** clears the process-wide contact registry and caches backend availability.

5. `void SofaGpuCollision::CudaContactPenaltyForceField::init()`
   - **C++ inputs:** none (`()`). It reads the two linked CUDA mechanical states, optional surface-ID overrides, and force parameters from object links and `Data` members.
   - **Calls:** `PairInteractionForceField::init()` -> `std::uint64_t CudaContactPenaltyForceField::resolveSurfaceId(const sofa::core::behavior::MechanicalState<DataTypes>* state, bool first)` for `(mstate1, true)` and `(mstate2, false)`. `state` is the mechanical state whose collision surface ID is being resolved; `first` selects first-side versus second-side override/context lookup.
   - Each `resolveSurfaceId` either returns the explicit override or searches the state context downward for the associated `CudaTriangleCollisionModel`, using the same collision-model-pointer-derived ID as the narrow phase.
   - **Return:** `void` from `CudaContactPenaltyForceField::init`; each `resolveSurfaceId(const sofa::core::behavior::MechanicalState<DataTypes>* state, bool first)` returns `std::uint64_t`.
   - **Side effect/data flow:** stores the two returned IDs in `m_firstSurfaceId` and `m_secondSurfaceId`. If either is zero, it warns and later `addForce()` returns early.

6. CUDA FEM component initialization (SOFA component init chain)
   - **C++ inputs:** component `init()`/`reinit()` callbacks take no explicit arguments (`void init()` / `void reinit()`). They read CUDA positions, triangle topology, and material parameters from linked SOFA state and `Data` members.
   - **C++ return:** setup/initialization methods return `void`.
   - **Side effect/data flow:** prepares FEM per-triangle rest/material information and GPU triangle metadata for the kernels. Concrete setup methods live in `TriangularFEMForceFieldOptim.cpp/.inl/.cu`; `addForce` uses the prepared arrays.

## 3. Per-step call flow: function inputs, outputs, and physical meaning

The scene is initially paused (`animate="0"`). After the user starts animation or batch steps are requested, the current combined scene follows this call order. A return value is distinguished from data written through references/pointers or mutations.

### Scene and type aliases

The current scene instantiates `CudaVec3fTypes` (single-precision CUDA 3-vectors), a 101×71 tissue grid, one CUDA blade, the custom GPU collision pipeline, CUDA penalty force field, CUDA triangular FEM, and `CudaTearingEngine`. Type spellings used below are C++ typedefs from these files: `SReal` is SOFA's scalar type; `core::ExecParams` is `sofa::core::ExecParams`; `MechanicalParams` is `sofa::core::MechanicalParams`; `DataVecCoord` and `DataVecDeriv` are `sofa::core::objectmodel::Data<CudaVec3fTypes::VecCoord>` and `Data<CudaVec3fTypes::VecDeriv>`; `VecCoord`/`VecDeriv` are the corresponding CUDA vectors. `CollisionModelPair` means `std::pair<sofa::core::CollisionModel*, sofa::core::CollisionModel*>`. Backend record/config types below are in `SofaGpuCollision::backend`; CUDA backend-internal kernel types in anonymous namespaces are the concrete struct types declared in the cited `.cuh` files. Where a function has no arguments, `()` is its complete signature. The CPU retains scene graph, topology metadata, model-pair list, solver control, and contact-handle registry; CUDA vector/device workspaces hold positions and computational arrays.

### Per-step calls and data flow

**Flow entry 1 - function(s) in call order:** `void DefaultAnimationLoop::step(const core::ExecParams* params, SReal dt)`
- **Arguments, outputs, and data flow:** Parameters and timestep (scene `dt=0.01`) → no return; executes events, animation, context/mapping/bounds updates.
- **What the data represent physically:** Advances the whole scene by one simulated interval. `dt` is elapsed simulated time; the method changes the simulation timeline and orchestrates updates, but it does not itself move a particular vertex.
- **Where it runs and memory used:** CPU orchestration.

**Flow entry 2 - function(s) in call order:** `void DefaultAnimationLoop::propagateAnimateBeginEvent(const sofa::core::ExecParams* params, sofa::SReal dt) const`
- **Arguments, outputs, and data flow:** `params: const sofa::core::ExecParams*`, `dt: sofa::SReal` → constructs `sofa::simulation::AnimateBeginEvent(dt)`, propagates to components.
- **What the data represent physically:** An animation-begin notification carries the timestep to components. It is a control event, not a force or geometry payload; listeners such as the blade driver use it to update their own state.
- **Where it runs and memory used:** CPU visitor.

**Flow entry 3 - function(s) in call order:** `void sofa::component::tearing::BladeDriver::handleEvent(sofa::core::objectmodel::Event* event)`
- **Arguments, outputs, and data flow:** `event: sofa::core::objectmodel::Event*` → on begin calls `drive(double time)`; on end may synchronize state for visualization.
- **What the data represent physically:** The event identifies whether this is the beginning or end of the step. The driver reads event time and its linked blade objects; it may change blade coordinates in place.
- **Where it runs and memory used:** CPU control; synchronization may copy.

**Flow entry 4 - function(s) in call order:** `void sofa::component::tearing::BladeDriver::drive(double time)`
- **Arguments, outputs, and data flow:** `time: double` → computes trajectory, edits blade `sofa::component::statecontainer::MechanicalObject<sofa::gpu::cuda::CudaVec3fTypes>::DataTypes::VecCoord` (and optional `MechanicalObject<sofa::defaulttype::Vec3Types>::DataTypes::VecCoord`) through SOFA edit APIs; returns `void`, with pose written in place.
- **What the data represent physically:** `time` is the current simulation time. The trajectory maps it to a tool pose, then writes one 3D coordinate per blade vertex into the blade mechanical state; it does not return a new mesh.
- **Where it runs and memory used:** Pose calculation on CPU; CUDA vector host/device authority may cause H2D synchronization.

**Flow entry 5 - function(s) in call order:** `void DefaultAnimationLoop::animate(const sofa::core::ExecParams* params, sofa::SReal dt) const`
- **Arguments, outputs, and data flow:** `params: const sofa::core::ExecParams*`, `dt: sofa::SReal` → calls behavior position update, internal-data update, collision detection, integration, and state projection.
- **What the data represent physically:** Runs the behavior and collision work for the current `dt`, then enters mechanical integration. Its state is the whole scene graph and its linked mechanical objects.
- **Where it runs and memory used:** CPU orchestration.

**Flow entry 6 - function(s) in call order:** `void DefaultAnimationLoop::behaviorUpdatePosition(const core::ExecParams* params, SReal dt) const` then `void DefaultAnimationLoop::updateInternalData(const core::ExecParams* params) const`
- **Arguments, outputs, and data flow:** Graph/timestep → update mapped position and component internal data in place.
- **What the data represent physically:** Mapped positions are dependent coordinates derived from their parent mechanical state; internal-data updates refresh component caches such as geometry or collision data for the current configuration.
- **Where it runs and memory used:** CPU visitor dispatch; component implementation may be CUDA.

**Flow entry 7 - function(s) in call order:** `void DefaultAnimationLoop::collisionDetection(const sofa::core::ExecParams* params) const` → `void DefaultAnimationLoop::propagateCollisionBeginEvent(const sofa::core::ExecParams* params) const` → `CollisionVisitor` → `void DefaultAnimationLoop::propagateCollisionEndEvent(const sofa::core::ExecParams* params) const`
- **Arguments, outputs, and data flow:** `params: const sofa::core::ExecParams*` → collision reset/detection/response and begin/end events.
- **What the data represent physically:** Collision events bracket the collision pass. The physical data being examined are current tool/tissue geometry and collision-model settings; the event itself carries no contact force.
- **Where it runs and memory used:** CPU orchestration.

**Flow entry 8 - function(s) in call order:** `sofa::simulation::Visitor::Result sofa::simulation::CollisionVisitor::processNodeTopDown(sofa::simulation::Node* node)` → `void sofa::simulation::BaseCollisionVisitor::processCollisionPipeline(sofa::simulation::Node* node, sofa::core::collision::Pipeline* obj)`
- **Arguments, outputs, and data flow:** `Node*`, `Pipeline*` → calls `computeCollisionReset()`, `computeCollisionDetection()`, then `computeCollisionResponse()`; node visitor returns `Visitor::Result`.
- **What the data represent physically:** `node` is the scene-graph node being visited and `obj` is its collision pipeline. This dispatch sequence resets the pipeline, detects candidate/contact geometry, and invokes the response hook; the visitor result only controls traversal.
- **Where it runs and memory used:** CPU visitor/control.

**Flow entry 9 - function(s) in call order:** `void SofaGpuCollision::GpuSubCollisionPipeline::computeCollisionReset()`
- **Arguments, outputs, and data flow:** No explicit arguments → calls `setIntersectionMethod(sofa::core::collision::IntersectionMethod*)` on linked broad and narrow components.
- **What the data represent physically:** Refreshes which intersection algorithm the broad/narrow components should use. It changes component configuration pointers, not tissue positions or contact forces.
- **Where it runs and memory used:** CPU pointer/config update.

**Flow entry 10 - function(s) in call order:** `void sofa::component::collision::detection::algorithm::CompositeCollisionPipeline::computeCollisionDetection()` → `void CompositeCollisionPipeline::doCollisionDetection(const sofa::type::vector<sofa::core::CollisionModel*>& collisionModels)`
- **Arguments, outputs, and data flow:** No input to public entry; internal model vector is `const sofa::type::vector<CollisionModel*>&` → iterates registered subpipelines and calls each subpipeline's `computeCollisionDetection()`.
- **What the data represent physically:** The collision-model vector contains pointers to geometric models (for example, the tissue surface and tool surface), not a list of colliding particles. It dispatches each subpipeline over those registered models.
- **Where it runs and memory used:** CPU dispatch.

**Flow entry 11 - function(s) in call order:** `void SofaGpuCollision::GpuSubCollisionPipeline::computeCollisionDetection()`
- **Arguments, outputs, and data flow:** No explicit arguments; reads `sofa::type::vector<sofa::core::CollisionModel*>`, `sofa::SReal dt`, and integer tree-depth settings from linked state → skips rebuild for already-built CUDA model trees when configured; gathers first model volumes; invokes broad then narrow phases.
- **What the data represent physically:** Uses registered collision models and current positions to run candidate generation and contact geometry. Tree depth and timestep are control/cache inputs; the physical quantities come from the model vertices and topology.
- **Where it runs and memory used:** Host list/pointer work; possible tree implementation work.

**Flow entry 12 - function(s) in call order:** `void GpuCollisionBroadPhase::beginBroadPhase()`
- **Arguments, outputs, and data flow:** No arguments → clears pending models and base state.
- **What the data represent physically:** Starts a broad-phase pass by clearing last pass's temporary model list and results. No geometry is tested yet.
- **Where it runs and memory used:** Host metadata.

**Flow entry 13 - function(s) in call order:** `void GpuCollisionBroadPhase::addCollisionModel(sofa::core::CollisionModel* cm)`
- **Arguments, outputs, and data flow:** One model pointer → appends to pending list in GPU mode.
- **What the data represent physically:** `cm` identifies one collision surface/model in the scene. The method queues that model for bounds calculation; it is a pointer/handle, not the model's vertex data copied by value.
- **Where it runs and memory used:** Host metadata.

**Flow entry 14 - function(s) in call order:** `void GpuCollisionBroadPhase::endBroadPhase()`
- **Arguments, outputs, and data flow:** Pending model pointers and `aabbPadding` → obtains CUDA position pointers/counts, calls backend, maps returned index pairs to SOFA model pairs and filters with intersection rules.
- **What the data represent physically:** For each model, obtains its device vertices and computes axis-aligned minimum/maximum bounds. It overlaps bounds to find possible model-vs-model pairs; the resulting pair list is metadata for later precise testing.
- **Where it runs and memory used:** CUDA bounds/pair calculation; final SOFA model-pair list is CPU-side.

**Flow entry 15 - function(s) in call order:** `bool backend::computeBroadPhasePairsFromDevicePositions(const std::vector<DevicePositionRange>& ranges, float padding, std::vector<BroadPhaseIndexPair>& pairs, std::string& diagnostic, BackendExecutionStats* executionStats)`
- **Arguments, outputs, and data flow:** Device ranges and padding → returns success; writes `pairs`, `diagnostic`, optional stats. CUDA path uploads range descriptors, launches kernels, downloads compact pair count/indices.
- **What the data represent physically:** Each `DevicePositionRange` describes a model's device vertex array and count; `padding` expands bounds; each `BroadPhaseIndexPair` is two model indices whose AABBs overlap. The boolean reports backend success, while the vector receives candidates.
- **Where it runs and memory used:** GPU data in device global memory; small metadata D2H.

**Flow entry 16 - function(s) in call order:** `__global__ void computeObjectAabbsKernel(const DevicePositionRange* ranges, std::uint32_t count, float padding, DeviceAabb* aabbs)`
- **Arguments, outputs, and data flow:** Device position descriptors and coordinates → writes one AABB/object.
- **What the data represent physically:** For each collision object, reduces all 3D vertex coordinates to `[xmin,xmax,ymin,ymax,zmin,zmax]`, expanded by padding. This is an object-level bounding box, not a per-particle contact.
- **Where it runs and memory used:** One block/object; explicitly uses `__shared__ float values[6][256]` (6 KiB/block); per-thread extrema in registers; output global memory. Nsight: 150 launches.

**Flow entry 17 - function(s) in call order:** `__global__ void broadPhaseCompactKernel(const DeviceAabb* aabbs, std::uint32_t count, DeviceIndexPair* pairs, std::uint32_t* pairCount)`
- **Arguments, outputs, and data flow:** AABBs → atomically appends overlapping object-index pairs and increments device count.
- **What the data represent physically:** Tests pairs of object AABBs for interval overlap in x, y, and z. Every output pair means only "these two whole models might touch"; narrow phase must inspect triangles to decide actual proximity.
- **Where it runs and memory used:** Parallel pair tests, global buffers/atomics, no explicit shared array. Nsight: 150 launches.

**Flow entry 18 - function(s) in call order:** `void sofa::core::collision::IntersectionMethod::beginBroadPhase()` / `endBroadPhase()`; inherited `addCollisionModels(const sofa::type::vector<sofa::core::CollisionModel*>& collisionModels)`
- **Arguments, outputs, and data flow:** Host vector of model pointers → calls `addCollisionModel(sofa::core::CollisionModel*)` for each, then `endBroadPhase()`.
- **What the data represent physically:** The intersection method brackets broad-phase model collection. `collisionModels` is a collection of model pointers; iteration forwards each pointer so the broad-phase implementation can collect its bounds.
- **Where it runs and memory used:** Host-side bookkeeping.

**Flow entry 19 - function(s) in call order:** `void GpuCollisionNarrowPhase::beginNarrowPhase()`
- **Arguments, outputs, and data flow:** No explicit arguments → clears pending pair state, calls `backend::beginContactFrame() -> void`, marks cache records unused.
- **What the data represent physically:** Begins a fresh frame's narrow phase: old candidate model pairs/contact handles are marked stale or cleared so force evaluation cannot accidentally use last frame's contact set.
- **Where it runs and memory used:** CPU registry metadata.

**Flow entry 20 - function(s) in call order:** Inherited `addCollisionPairs(const std::vector<std::pair<sofa::core::CollisionModel*, sofa::core::CollisionModel*>>& pairs)` → `void GpuCollisionNarrowPhase::addCollisionPair(const std::pair<sofa::core::CollisionModel*, sofa::core::CollisionModel*>& cmPair)`
- **Arguments, outputs, and data flow:** Host model-pair vector → queues supported pairs.
- **What the data represent physically:** Each `std::pair<CollisionModel*,CollisionModel*>` identifies two surfaces selected by broad phase, such as tissue and blade. These are model pairs, not individual vertex pairs; they are queued for triangle-level testing.
- **Where it runs and memory used:** CPU pointers/list.

**Flow entry 21 - function(s) in call order:** `void GpuCollisionNarrowPhase::endNarrowPhase()`
- **Arguments, outputs, and data flow:** Queued pairs/configuration → extracts supported CUDA surfaces, runs configured dense-grid/feature route, optionally publishes host DetectionOutputs.
- **What the data represent physically:** Consumes queued model pairs, resolves each surface's vertex coordinates and triangle connectivity, builds spatial-grid candidates, then computes close feature pairs and contact records. `copyContactsToHost=false` keeps the detailed contact payload on device for the penalty force field.
- **Where it runs and memory used:** CPU dispatch + GPU kernels. Scene selects `copyContactsToHost=false`, `proximityKeepContactsOnDevice=true`, `allowCPUFallback=false`.

**Flow entry 22 - function(s) in call order:** `bool SofaGpuCollision::GpuCollisionNarrowPhase::extractCudaIndexedSurface(sofa::core::CollisionModel* collisionModel, sofa::core::CollisionModel*& outModel, SofaGpuCollision::backend::TriangleIndexedSurface& outSurface)`
- **Arguments, outputs, and data flow:** `collisionModel: sofa::core::CollisionModel*` → returns success `bool`; writes `outModel: sofa::core::CollisionModel*` and `outSurface: SofaGpuCollision::backend::TriangleIndexedSurface` (device position pointer, indices/counts, surface ID and topology version).
- **What the data represent physically:** `collisionModel` selects one surface; `outModel` returns its model pointer; `outSurface` describes its device position buffer, triangle index buffer/counts, stable surface ID, and topology version. The bool says whether that surface can be represented by this CUDA indexed-surface path.
- **Where it runs and memory used:** Device coordinates; host topology/cache metadata and cached/uploaded index data.

**Flow entry 23 - function(s) in call order:** `bool backend::computeFeatureBasedProximityContacts(const TriangleIndexedSurface& first, const TriangleIndexedSurface& second, const DenseGridConfig& grid, const FeatureBasedProximityConfig& config, std::vector<ProximityContact>& contacts, FeatureBasedProximityStats* stats, std::string& diagnostic, BackendExecutionStats* executionStats)`
- **Arguments, outputs, and data flow:** `first/second` carry indexed geometry and device position pointers; `grid/config` control candidate and proximity rules; contacts/stats/diagnostic/executionStats are output arguments; returns success `bool`. Calls `bool computeDenseGridIndexedTriangleContacts(const TriangleIndexedSurface&, const TriangleIndexedSurface&, const DenseGridConfig&, std::vector<ExactContact>&, std::string&, BackendExecutionStats*)` for candidate pairs, then launches exact proximity kernel.
- **What the data represent physically:** `first` and `second` are the two triangle meshes; `grid` controls spatial partitioning; `config` controls the contact distance and feature rules. Candidate triangle pairs are refined into closest vertex-face, face-vertex, or edge-edge features; output contacts encode feature IDs, closest-point weights/barycentrics, separation/normal and distance.
- **Where it runs and memory used:** Grid buckets, triangle indexes, candidate pairs, contact records/counters are GPU global buffers; host config/cache descriptors are CPU.

**Flow entry 23a - function(s) in call order:** `bool computeDenseGridIndexedTriangleContacts(const TriangleIndexedSurface& tissueSurface, const TriangleIndexedSurface& toolSurface, const DenseGridConfig& config, std::vector<ExactContact>& contacts, std::string& diagnostic, BackendExecutionStats* executionStats)`
- **Arguments, outputs, and data flow:** Indexed surfaces and grid config → success bool, optional host contacts, diagnostics/stats. In the active FBP route this function generates CUDA dense-grid candidates and skips legacy CPU contact production.
- **What the data represent physically:** The two indexed triangle surfaces and grid settings produce coarse triangle-pair candidates and optional exact-contact outputs. A candidate means triangles share a grid cell and may be near; it is not yet necessarily an active physical contact.
- **Where it runs and memory used:** Device triangle/grid/candidate arrays in global memory; host surface descriptors/config.

**Flow entry 23b - function(s) in call order:** `__global__ void triangleAabbKernel(const DeviceTriangle* triangles, std::uint32_t triangleCount, float contactDistance, DeviceAabb* aabbs)`
- **Arguments, outputs, and data flow:** Packed triangles → expanded device AABBs.
- **What the data represent physically:** For each triangle, computes a padded 3D AABB from its three vertex coordinates. These boxes accelerate spatial insertion and do not themselves calculate a contact force.
- **Where it runs and memory used:** Per-triangle threads, global buffers and thread temporaries.

**Flow entry 23c - function(s) in call order:** `__global__ void insertIndexedTrianglesKernel(const BackendTriangleVertex* positions, const std::uint32_t* triangleIndices, std::uint32_t triangleCount, bool insertTissue, DeviceDenseGridConfig config, DeviceCellBucket* grid, std::uint32_t* cellIds, std::uint32_t* overflowCount, DeviceDenseGridStats* denseGridStats, bool buildToolActiveList=false, std::uint32_t* activeCellIds=nullptr, std::uint32_t* activeCellCount=nullptr)`
- **Arguments, outputs, and data flow:** Surface vertices/triangle indices → inserts triangle coverage into device grid buckets and optional tool active-cell list.
- **What the data represent physically:** `positions` are surface vertices and `triangleIndices` map each triangle to three vertex IDs. The kernel inserts triangle IDs into every overlapped grid cell; optional active-cell outputs mark cells touched by tool triangles.
- **Where it runs and memory used:** Parallel triangle insertion; global atomics/buffers. Nsight observed 268 launches (17.787 ms cumulative).

**Flow entry 23d - function(s) in call order:** `__global__ void generateActiveDenseGridUniqueCandidatePairsKernel(const DeviceCellBucket* grid, const std::uint32_t* activeCellIds, const std::uint32_t* activeCellCount, const std::uint32_t* cellTissueIds, const std::uint32_t* cellToolIds, DeviceDenseGridConfig config, std::uint64_t* candidatePairs, unsigned long long* pairHashKeys, std::uint32_t* rawCandidateCount, std::uint32_t* candidateCount, std::uint32_t* overflowCount, DeviceDenseGridStats* denseGridStats)`
- **Arguments, outputs, and data flow:** Active mixed cells and memberships → unique candidate triangle-pair keys/counts.
- **What the data represent physically:** For each active grid cell containing both tissue and tool triangles, forms unique `(tissueTriangleID, toolTriangleID)` candidate keys. Hash keys/counts remove duplicates because the same triangle pair may share several cells.
- **Where it runs and memory used:** Global arrays/hash atomics; each block handles active cells and threads candidate products. Nsight observed 134 launches.

**Flow entry 24 - function(s) in call order:** `__global__ void featureBasedProximityKernel(const BackendTriangleVertex* firstPositions, const std::uint32_t* firstIndices, const BackendTriangleVertex* secondPositions, const std::uint32_t* secondIndices, const std::uint64_t* candidatePairs64, const std::uint32_t* candidatePairs32, const std::uint32_t* candidatePairCount, bool useCompactCandidatePairs, DeviceProximityContact* contacts, std::uint32_t* contactCount, std::uint32_t* overflowCount, std::uint32_t* vfCount, std::uint32_t* fvCount, std::uint32_t* eeCount, std::uint32_t maxContacts, float contactDistance, bool computeBarycentrics)`
- **Arguments, outputs, and data flow:** Geometry/candidate IDs/config → writes closest VF/FV/EE proximity contacts and counters.
- **What the data represent physically:** For each candidate triangle pair, finds closest geometric features within `contactDistance`: vertex-to-face (VF), face-to-vertex (FV), or edge-to-edge (EE). A contact record stores which features meet and interpolation weights so forces can be distributed to mesh vertices.
- **Where it runs and memory used:** Grid-stride CUDA threads, global arrays, per-thread registers/local temporaries; no explicit `__shared__`. Nsight: 134 launches.

**Flow entry 25 - function(s) in call order:** `void recordContactHandle(const void* contacts, const std::uint32_t* countDevice, std::uint32_t capacity, const std::uint32_t* firstIndices, const std::uint32_t* secondIndices, std::uint64_t firstSurfaceId, std::uint64_t secondSurfaceId, std::uint32_t firstTriangleCount, std::uint32_t secondTriangleCount)`
- **Arguments, outputs, and data flow:** Device pointers/count/capacity/IDs → stores a host registry entry; no return.
- **What the data represent physically:** Stores a host registry entry containing IDs and device addresses/counts for the current contact arrays. It records where contact data live; the `void` return means it returns no handle value.
- **Where it runs and memory used:** Registry stores pointers and IDs only; contact payload stays in GPU global memory. This is not a returned handle object.

**Flow entry 26 - function(s) in call order:** `void sofa::core::collision::IntersectionMethod::endNarrowPhase()` → `void SofaGpuCollision::GpuSubCollisionPipeline::computeCollisionResponse()`
- **Arguments, outputs, and data flow:** Both take no explicit arguments and return `void`; ends narrow phase then invokes response hook.
- **What the data represent physically:** Ends narrow-phase bookkeeping and calls the pipeline response hook. In this implementation that hook is empty: no response force is calculated here. Contact forces are evaluated later by `CudaContactPenaltyForceField::addForce` in the solver force pass.
- **Where it runs and memory used:** The custom `computeCollisionResponse()` body is empty. Penalty response is not computed here.

**Flow entry 27a - function(s) in call order:** `void DefaultAnimationLoop::beginIntegration(const core::ExecParams* params, SReal dt) const` → `void DefaultAnimationLoop::propagateIntegrateBeginEvent(const core::ExecParams* params) const` and `MechanicalBeginIntegrationVisitor(const core::ExecParams* params, SReal dt)` → `void DefaultAnimationLoop::accumulateMatrixDeriv(const core::ConstraintParams cparams) const` → `void DefaultAnimationLoop::solve(const core::ExecParams* params, SReal dt) const`
- **Arguments, outputs, and data flow:** Propagates integration-begin, runs begin visitor, accumulates constraint Jacobian, then invokes solve visitor.
- **What the data represent physically:** Begins the mechanical solve: emits integration-begin events and prepares constraint/matrix terms. `dt` is the timestep; matrix derivative means the constraint/Jacobian contribution, not a physical tissue force by itself.
- **Where it runs and memory used:** CPU scheduling.

**Flow entry 27b - function(s) in call order:** `void sofa::simulation::SolveVisitor::processSolver(sofa::simulation::Node* node, sofa::core::behavior::OdeSolver* solver)`; `sofa::simulation::Visitor::Result sofa::simulation::SolveVisitor::processNodeTopDown(sofa::simulation::Node* node)`; `void sofa::simulation::SolveVisitor::sequentialSolve(sofa::simulation::Node* node)`
- **Arguments, outputs, and data flow:** Node/solver pointers → calls solver's `solve`; visitor result controls traversal.
- **What the data represent physically:** `node` identifies the graph region and `solver` the ODE solver attached there. The visitor invokes solvers in scene order; return values manage traversal rather than carry physical state.
- **Where it runs and memory used:** CPU visitor/control.

**Flow entry 27c - function(s) in call order:** `void EulerImplicitSolver::solve(const core::ExecParams*, SReal dt, sofa::core::MultiVecCoordId xResult, sofa::core::MultiVecDerivId vResult)`
- **Arguments, outputs, and data flow:** State IDs/timestep → calls `MechanicalOperations::computeForce` and performs implicit solve, mutating the state vectors.
- **What the data represent physically:** `xResult` and `vResult` are IDs for the coordinate and velocity vectors to update. The solver uses force and tangent responses to calculate a new velocity/position state over `dt`.
- **Where it runs and memory used:** CPU solver control and CUDA operations.

**Flow entry 27d - function(s) in call order:** `void sofa::simulation::common::MechanicalOperations::computeForce(sofa::core::MultiVecDerivId result, bool clear, bool accumulate)` → `sofa::simulation::Visitor::Result sofa::simulation::mechanicalvisitor::MechanicalComputeForceVisitor::fwdForceField(sofa::simulation::Node* node, sofa::core::behavior::BaseForceField* ff)`
- **Arguments, outputs, and data flow:** Force-vector ID → dispatches component `addForce`; callback returns `RESULT_CONTINUE`.
- **What the data represent physically:** `result` names the force accumulator; `clear` and `accumulate` control whether it is reset or combined. The visitor walks force fields, each of which adds its contribution to that vector.
- **Where it runs and memory used:** CPU visitor dispatch.

**Flow entry 29 - function(s) in call order:** `void sofa::component::solidmechanics::fem::elastic::TriangularFEMForceFieldOptim<sofa::gpu::cuda::CudaVec3fTypes>::addForce(const sofa::core::MechanicalParams* mparams, DataVecDeriv& f, const DataVecCoord& x, const DataVecDeriv& v)`
- **Arguments, outputs, and data flow:** `mparams`, force Data, position Data, velocity Data → calls CUDA wrapper; mutates force and triangle-state Data. `DataVecDeriv = sofa::core::objectmodel::Data<CudaVec3fTypes::VecDeriv>`; `DataVecCoord = Data<CudaVec3fTypes::VecCoord>`.
- **What the data represent physically:** `x` is current 3D vertex position, `v` velocity, `f` the accumulated nodal force vector, and `mparams` contains solver coefficients such as stiffness/damping factors. FEM computes internal elastic restoring forces from triangle deformation and updates per-triangle stress/state; it returns no vector, mutating `f`.
- **Where it runs and memory used:** Device read/write accessors; no function return.

**Flow entry 30 - function(s) in call order:** `extern "C" void sofa::gpu::cuda::TriangularFEMForceFieldOptimCuda3f_addForce(unsigned int size, void* f, const void* x, const void* v, void* triangleState, const void* triangleInfo, unsigned int nbTriangles, const void* gpuTriangleInfo, float gamma, float mu)`
- **Arguments, outputs, and data flow:** `unsigned int`, five opaque device pointers, `unsigned int`, one opaque device pointer, two `float`s → launches FEM force kernel.
- **What the data represent physically:** This ABI wrapper receives raw pointers to device arrays: nodal force accumulator `f`, current coordinates `x`, velocities `v`, per-triangle deformation/stress state, rest/material data, connectivity metadata, and material coefficients `gamma`/`mu`. It launches the typed CUDA kernel; raw `void*` erases compile-time element type, not physical meaning.
- **Where it runs and memory used:** Host launch wrapper; buffers are device allocations.

**Flow entry 31 - function(s) in call order:** `__global__ void sofa::gpu::cuda::TriangularFEMForceFieldOptimCudaVec3_addForce_kernel<float>(int size, sofa::gpu::cuda::CudaVec3<float>* f, const sofa::gpu::cuda::CudaVec3<float>* x, const sofa::gpu::cuda::CudaVec3<float>* v, sofa::gpu::cuda::TriangleState<float>* triangleState, const sofa::gpu::cuda::TriangleInfo<float>* triangleInfo, unsigned int nbTriangles, const sofa::gpu::cuda::GPUTriangleInfo* gpuTriangleInfo, float gamma, float mu)`
- **Arguments, outputs, and data flow:** Typed mesh coordinates/velocities, material/state/connectivity arrays and material scalars → internal elastic nodal force and updated triangle state.
- **What the data represent physically:** For each triangle, compares current edge geometry with its rest/material state to derive strain/stress and distributes elastic internal force to the triangle's three vertices. `f` is additive nodal force; atomics combine contributions from triangles sharing a vertex.
- **Where it runs and memory used:** One thread/triangle; global buffers, atomics, thread registers; no explicit shared memory. Nsight: 150 launches; NCU: 30 registers/thread for sampled launch.

**Flow entry 32 - function(s) in call order:** `void sofa::gpu::cuda::SetFEMTriangleStateDevicePtr(const void* p)` → `const void* sofa::gpu::cuda::GetFEMTriangleStateDevicePtr()`
- **Arguments, outputs, and data flow:** FEM publishes its current device triangle-state address; tearing getter returns opaque address.
- **What the data represent physically:** Publishes and reads a pointer to the FEM per-triangle deformation/stress state so tearing can inspect the same state on the GPU. These calls hand off an address only; they do not copy the matrix/state contents.
- **Where it runs and memory used:** Pointer handoff only; does not copy triangle-state data.

**Flow entry 33 - function(s) in call order:** `void SofaGpuCollision::CudaContactPenaltyForceField::addForce(const sofa::core::MechanicalParams* mparams, DataVecDeriv& f1, DataVecDeriv& f2, const DataVecCoord& x1, const DataVecCoord& x2, const DataVecDeriv& v1, const DataVecDeriv& v2)`
- **Arguments, outputs, and data flow:** Mechanical parameters, two force Data vectors, two coordinate Data vectors, two derivative/velocity Data vectors → builds config, refreshes weights, invokes backend; mutates `f1/f2`. Data aliases are defined above.
- **What the data represent physically:** `f1/f2` are the two tissue/tool-side force accumulators; `x1/x2` are current vertex positions; `v1/v2` are velocities; `mparams` gives solver scaling. The current contact features and penalty law add equal-and-opposite nodal loads to the two sides.
- **Where it runs and memory used:** `deviceRead()` positions and `deviceWrite()` force buffers. No host force-vector readback in this path.

**Flow entry 34 - function(s) in call order:** `const float* SofaGpuCollision::CudaContactPenaltyForceField::refreshContactWeights()`
- **Arguments, outputs, and data flow:** No explicit arguments; reads `CudaTriangleSetTopologyContainer*` and `CudaVec3fTypes::VecCoord` rest positions through component links → returns `const float*` device weights or `nullptr`.
- **What the data represent physically:** Reads the tissue rest mesh (triangle-to-vertex connectivity and rest coordinates) and computes a per-vertex area share/weight. The returned float array scales contact load by represented surface area; it is cached/uploaded and is not a force vector.
- **Where it runs and memory used:** CPU computes rest-area weights when topology counts change; `hostWrite()`/`deviceRead()` uploads them to global memory. Scene has `contactAreaWeighting=true`.

**Flow entry 35 - function(s) in call order:** `bool currentContactsFor(std::uint64_t firstSurfaceId, std::uint64_t secondSurfaceId, const RecordedContactHandle*& out, bool& outSwapped, std::string& diagnostic)` (internal function in `SofaGpuCollision::backend` anonymous namespace)
- **Arguments, outputs, and data flow:** Two `std::uint64_t` IDs → returns `bool`; writes `const RecordedContactHandle*`, `bool`, and `std::string` output arguments.
- **What the data represent physically:** The two 64-bit IDs name the surface order in the registry. The bool says whether a matching contact set exists; `out` points to the registry record and `outSwapped` says whether caller order is reversed, so forces can be assigned to the correct side.
- **Where it runs and memory used:** CPU registry lookup; registry entry points to GPU arrays.

**Flow entry 36 - function(s) in call order:** `bool SofaGpuCollision::backend::accumulateContactPenaltyForces(const ContactPenaltyConfig& config, std::uint64_t firstSurfaceId, std::uint64_t secondSurfaceId, void* deviceFirstForces, void* deviceSecondForces, const void* deviceFirstVelocities, const void* deviceSecondVelocities, const void* deviceFirstPositions, const void* deviceSecondPositions, ContactPenaltyStats* stats, std::string& diagnostic)`
- **Arguments, outputs, and data flow:** Typed config, surface IDs, opaque CUDA pointers, optional stats pointer, diagnostic ref → returns success `bool`; launches kernel and writes optional stats/diagnostic.
- **What the data represent physically:** `config` carries penalty stiffness/damping/contact-distance settings; surface IDs select the contact set; device pointers address per-vertex force, velocity, and position arrays. The function launches accumulation and returns only success/failure, with the nodal force vectors mutated in place.
- **Where it runs and memory used:** GPU contact, positions, weights, forces and optional velocities in global memory.

**Flow entry 37 - function(s) in call order:** `__global__ void accumulateContactPenaltyForcesKernel(const DeviceProximityContact* contacts, const std::uint32_t* contactCount, std::uint32_t capacity, const std::uint32_t* firstIndices, const std::uint32_t* secondIndices, const float* firstVertexScale, const float* secondVertexScale, const float* firstPositions, const float* secondPositions, float* firstForces, float* secondForces, const float* firstVelocities, const float* secondVelocities, float stiffness, float damping, float contactDistance, bool planarXYForce, std::uint32_t* activeCount)`
- **Arguments, outputs, and data flow:** Exact parameter types are shown in the signature: contact records/count/capacity, per-side indices/scales/positions/forces/velocities, scalar material/contact settings, and writable active counter → kernel writes penalty force additions and active count; CUDA kernels return `void`.
- **What the data represent physically:** Each thread processes a contact feature record, computes penetration from the closest-point gap relative to `contactDistance` (and optional relative-velocity damping), then distributes the penalty reaction across participating vertices using barycentric/edge weights and area scales. The two force arrays receive opposing loads; the active counter counts processed contacts.
- **Where it runs and memory used:** Grid-stride parallel work; global arrays + registers; no explicit shared memory. Nsight: 134 launches. NCU sample: 48 registers/thread, achieved occupancy 73.7%.

**Flow entry 38 - function(s) in call order:** `void sofa::component::odesolver::backward::EulerImplicitSolver::solve(const sofa::core::ExecParams* params, sofa::SReal dt, sofa::core::MultiVecCoordId xResult, sofa::core::MultiVecDerivId vResult)`
- **Arguments, outputs, and data flow:** Exact arguments are `const sofa::core::ExecParams*`, `sofa::SReal`, `sofa::core::MultiVecCoordId`, `sofa::core::MultiVecDerivId` → assembles force/RHS and solves; mutates coordinate/velocity vectors.
- **What the data represent physically:** The result IDs select new coordinate/velocity state. The implicit Euler solver combines inertia, internal FEM forces, contact loads, damping, and force differentials over `dt`; it mutates state through the linear solve.
- **Where it runs and memory used:** CPU solver control; vector and force operations can dispatch CUDA.

**Flow entry 39 - function(s) in call order:** `void sofa::simulation::common::MechanicalOperations::addMBKdx(sofa::core::MultiVecDerivId df, sofa::core::MatricesFactors::M m, sofa::core::MatricesFactors::B b, sofa::core::MatricesFactors::K k, bool clear, bool accumulate)`; `sofa::simulation::Visitor::Result sofa::simulation::mechanicalvisitor::MechanicalComputeDfVisitor::fwdForceField(sofa::simulation::Node* node, sofa::core::behavior::BaseForceField* ff)`; `sofa::simulation::Visitor::Result sofa::simulation::mechanicalvisitor::MechanicalAddMBKdxVisitor::fwdForceField(sofa::simulation::Node* node, sofa::core::behavior::BaseForceField* ff)`
- **Arguments, outputs, and data flow:** CG differential and M/B/K factors → accumulates `df`; visitor callbacks return traversal result.
- **What the data represent physically:** `df` is the differential-force/RHS vector used by conjugate gradients; M, B, K select mass, damping, and stiffness contributions. Visitors route this operator action to each force field; `dx`-dependent responses approximate the system tangent used to find a stable implicit update.
- **Where it runs and memory used:** CPU dispatch; CUDA field operations write device vectors.

**Flow entry 40 - function(s) in call order:** `void TriangularFEMForceFieldOptim<CudaVec3fTypes>::addDForce(const sofa::core::MechanicalParams* mparams, DataVecDeriv& df, const DataVecDeriv& dx)` → `extern "C" void TriangularFEMForceFieldOptimCuda3f_addDForce(unsigned int size, void* df, const void* dx, float kFactor, const void* triangleState, const void* triangleInfo, unsigned int nbTriangles, const void* gpuTriangleInfo, float gamma, float mu)` → `__global__ void TriangularFEMForceFieldOptimCudaVec3_addDForce_kernel<float>(int size, CudaVec3<float>* df, const CudaVec3<float>* dx, float kFactor, const TriangleState<float>* triangleState, const TriangleInfo<float>* triangleInfo, unsigned int nbTriangles, const GPUTriangleInfo* gpuTriangleInfo, float gamma, float mu)`
- **Arguments, outputs, and data flow:** Typed displacement increment and FEM state/material → mutates differential-force vector `df`; each method returns `void`.
- **What the data represent physically:** `dx` is a trial displacement increment from the current CG iteration; `df` is the corresponding change in internal elastic force. This is the FEM stiffness/tangent action for the implicit solve, not a second direct application of contact force.
- **Where it runs and memory used:** One thread/triangle, global arrays, atomics/registers, no explicit shared memory. Nsight: 4,557 launches.

**Flow entry 41 - function(s) in call order:** `void SofaGpuCollision::CudaContactPenaltyForceField::addDForce(const sofa::core::MechanicalParams* mparams, DataVecDeriv& df1, DataVecDeriv& df2, const DataVecDeriv& dx1, const DataVecDeriv& dx2)` → `bool SofaGpuCollision::backend::accumulateContactPenaltyDForces(const ContactPenaltyConfig& config, std::uint64_t firstSurfaceId, std::uint64_t secondSurfaceId, float kFactor, void* deviceFirstDForces, void* deviceSecondDForces, const void* deviceFirstDx, const void* deviceSecondDx, const void* deviceFirstPositions, const void* deviceSecondPositions, std::string& diagnostic)` → `__global__ void accumulateContactPenaltyDForcesKernel(const DeviceProximityContact* contacts, const std::uint32_t* contactCount, std::uint32_t capacity, const std::uint32_t* firstIndices, const std::uint32_t* secondIndices, const float* firstVertexScale, const float* secondVertexScale, const float* firstPositions, const float* secondPositions, float* firstDForces, float* secondDForces, const float* firstDx, const float* secondDx, float stiffness, float contactDistance, bool planarXYForce, float kFactor)`
- **Arguments, outputs, and data flow:** CG increments and current contact set → mutates `df1/df2`; backend returns success `bool`; forcefield and CUDA kernel return `void`. Each backend/kernel input's C++ type and name is explicit in the signature.
- **What the data represent physically:** `dx1/dx2` are trial displacement increments for both contact surfaces; `df1/df2` receive the linearized contact-force changes. The kernel uses the same current feature geometry and penalty stiffness to provide the contact tangent seen by CG.
- **Where it runs and memory used:** Device arrays. Nsight: contact dforce kernel ran 4,523 times.

**Flow entry 42 - function(s) in call order:** `void sofa::component::linearsolver::iterative::CGLinearSolver<TMatrix, TVector>::solve(Matrix& A, Vector& x, Vector& b)`
- **Arguments, outputs, and data flow:** `Matrix&`, `Vector&`, `Vector&` (the solver's template aliases for `TMatrix`/`TVector`) → mutates iterative solution `x`; CG products trigger the mechanical differential operations above.
- **What the data represent physically:** `A` is the linearized implicit system operator, `b` its residual/right-hand side, and `x` the unknown increment/solution. CG repeatedly applies `A` (which triggers `addDForce`) until the residual tolerance or iteration limit is reached.
- **Where it runs and memory used:** CPU controls convergence; CUDA operations are evidenced, but not every scalar/reduction is proven device-only.

**Flow entry 43 - function(s) in call order:** `void DefaultAnimationLoop::projectPositionAndVelocity(sofa::SReal nextTime, const sofa::core::MechanicalParams& mparams) const` → `void DefaultAnimationLoop::propagateOnlyPositionAndVelocity(sofa::SReal nextTime, const sofa::core::MechanicalParams& mparams) const` → `void DefaultAnimationLoop::endIntegration(const sofa::core::ExecParams* params, sofa::SReal dt) const` → `void DefaultAnimationLoop::propagateIntegrateEndEvent(const sofa::core::ExecParams* params) const`
- **Arguments, outputs, and data flow:** Solver-updated state → applies constraints, propagation, end-integration visitor/event.
- **What the data represent physically:** Projects the solved coordinates/velocities through constraints and mappings, then closes integration. These operations turn the solved increment into the next mechanical state and update dependent points; they do not create a separate contact set.
- **Where it runs and memory used:** Mixed SOFA/CUDA state updates. Nsight observed `MechanicalObjectCudaVec_vDot_kernel` 8,964 launches.

**Flow entry 44 - function(s) in call order:** `void sofa::component::solidmechanics::fem::elastic::CudaTearingEngine<sofa::gpu::cuda::CudaVec3fTypes>::addForce(const sofa::core::MechanicalParams* mparams, DataVecDeriv& f, const DataVecCoord& x, const DataVecDeriv& v)` → `void CudaTearingEngine<DataTypes>::addForceImpl(const sofa::core::MechanicalParams* mparams, DataVecDeriv& f, const DataVecCoord& x, const DataVecDeriv& v)` → `bool CudaTearingEngine<DataTypes>::runGPUPhase1(const DataVecCoord& x, const DataVecDeriv& v)`
- **Arguments, outputs, and data flow:** Typed FEM/mechanical Data arguments → reads device FEM `TriangleState<float>*`, tissue coordinates/topology and thresholds; phase method returns eligibility/success `bool` (not a mesh) and writes selected seed through an `int*` output.
- **What the data represent physically:** `x/v` expose tissue positions/velocities and `f` the force accumulator to the tearing component. It reads FEM stress plus topology to decide whether a triangle is eligible to start a crack; it is a trigger/detection stage, not the FEM deformation update.
- **Where it runs and memory used:** CPU gating/metadata plus CUDA K1–K3 work. K4/K5 include host work; optional audit performs host references/copies.

**Flow entry 45 - function(s) in call order:** `void sofa::gpu::cuda::runTearingPhase1_K1_K5(sofa::gpu::cuda::TearingBuffers& buffers, float ruptureStress, int vertexSelectionMethod, cudaStream_t stream, bool scoreSingleThread, int* h_triangleIndexToBreak)`
- **Arguments, outputs, and data flow:** Exact inputs: tearing-buffer reference, `float`, `int`, CUDA stream handle (`cudaStream_t`), `bool`, `int*` output. Returns `void`; mutates `buffers` and writes selected triangle index through the pointer.
- **What the data represent physically:** `buffers` contains per-triangle stress/scores, adjacency, candidate and selection work arrays; `ruptureStress` is the failure threshold; `vertexSelectionMethod` chooses the seed-selection rule; `stream` orders GPU work; the output pointer receives a selected triangle index. It does not itself return a crack mesh.
- **Where it runs and memory used:** CUDA kernels for parallel stages; host work for selection/direction in this implementation. `crackMarch2Kernel` later is one-thread serial.

**Flow entry 45a - function(s) in call order:** `__global__ void computeTriangleToSkipKernel(const int* vtxTriOff, const int* vtxTri, const int* fixedVerts, int nFixed, int numTriangles, int* ignoreFlag)`
- **Arguments, outputs, and data flow:** Three `const int*` device arrays, two `int` counts, one writable `int*` device output → writes ignore flags for incident triangles.
- **What the data represent physically:** `vtxTriOff/vtxTri` are CSR-style vertex-to-triangle adjacency arrays; `fixedVerts` lists constrained vertex IDs. The output flag marks triangles incident to fixed vertices so the crack detector can exclude or treat them specially.
- **Where it runs and memory used:** Parallel fixed-vertex work, global buffers. Nsight observed 43 launches in this 150-step audit-enabled capture.

**Flow entry 45b (audit-enabled capture) - function(s) in call order:** `void runTearingStageAudit(TearingBuffers& buffers, float ruptureStress, int vertexSelectionMethod, int hTriangleIndexToBreak, long frameNo, long trisNow, long vertsNow, long edgesNow)` → `void runTearingStageAuditSummary(TearingBuffers&, long frameNo, long trisNow, long vertsNow, long edgesNow, bool force)`
- **Arguments, outputs, and data flow:** Same-frame GPU stages and host reference inputs → mutates verification counters/timings and prints summaries; no simulation output.
- **What the data represent physically:** The audit checks GPU stress/score and seed-selection intermediates against CPU reference values. It only reads/copies data for diagnostics; it does not change the physical simulation result.
- **Where it runs and memory used:** Diagnostic path: performs D2H snapshots and CPU reference calculations. Enabled in the paired numerical run; audit off for the separate faster batch run.

**Flow entry 46 - function(s) in call order:** `void DefaultAnimationLoop::updateSimulationContext(const sofa::core::ExecParams* params, sofa::SReal dt, sofa::SReal startTime) const` → `void DefaultAnimationLoop::propagateAnimateEndEvent(const sofa::core::ExecParams* params, sofa::SReal dt) const`
- **Arguments, outputs, and data flow:** Typed execution parameters and two `sofa::SReal` values → updates simulation time and propagates AnimateEnd.
- **What the data represent physically:** `dt` and `startTime` update the scene clock; AnimateEnd tells listeners that solver state for this frame is ready. The event is when the tearing engine queues/processes the crack after integration.
- **Where it runs and memory used:** CPU event visitor.

**Flow entry 47 - function(s) in call order:** `void sofa::component::solidmechanics::fem::elastic::CudaTearingEngine<sofa::gpu::cuda::CudaVec3fTypes>::handleEvent(sofa::core::objectmodel::Event* event)`
- **Arguments, outputs, and data flow:** `sofa::core::objectmodel::Event*` → on AnimateEnd processes queued tear after solver integration.
- **What the data represent physically:** `event` identifies the event type and frame timing. On AnimateEnd the engine consumes the selected tear seed/path and performs crack splitting/incision using the current tissue topology and state.
- **Where it runs and memory used:** Host control plus CUDA crack/topology kernels.

**Flow entry 48 - function(s) in call order:** `int CudaTearingEngine<CudaVec3fTypes>::splitAlongPathOnGPU()`
- **Arguments, outputs, and data flow:** No explicit arguments; reads engine members (`TearingBuffers`, crack path, CUDA state and SOFA topology) → returns split-status `int`; prepares split and calls stage-13 incise when gates pass.
- **What the data represent physically:** No explicit parameters: the engine reads its stored tear buffers, selected seed/path, current vertex positions/velocities/rest positions, triangle connectivity and adjacency. The integer status reports whether the topology-split operation succeeded; outputs are mutations to prepared buffers/topology.
- **Where it runs and memory used:** Mixed: serial and parallel CUDA kernels, host path assembly/checks/readbacks.

**Flow entry 48a - function(s) in call order:** `__global__ void crackMarch2Kernel(const CudaVec3f* x, const int* tri, const int* nbr, const int* vtxTriOff, const int* vtxTri, int numTris, CudaVec3f Pa, int indexA, CudaVec3f endC, CudaVec3f endB, CudaVec3f rayDirC, CudaVec3f rayDirB, CrackStepGPU* steps, int* nOut, int capacity, const int* nmRec, const EndPointsDev* epBuf, const CudaVec3f* paBuf, const CudaVec3f* dirBuf, const int* idxBuf, int startTriFwd, int startTriBwd, int traceTri)`
- **Arguments, outputs, and data flow:** Mesh adjacency/endpoints/directions → ordered crack path steps/count.
- **What the data represent physically:** `x` gives current vertex locations; `tri/nbr` encode triangle connectivity and neighboring triangles; vertex-to-triangle CSR supports walking. Seed endpoints/directions define the intended crack; `steps/nOut` receive an ordered sequence of crossed edges/triangles.
- **Where it runs and memory used:** `<<<1,1>>>`; sequential walk, not a parallel path algorithm. Nsight observed 2 launches.

**Flow entry 48b - function(s) in call order:** `__global__ void crackSplitKernel(const SplitPathElemGPU* path, int L, const int* oldConn, int numTriangles, int numVertices, const int* vtxTriOff, const int* vtxTri, const CudaVec3f* pos, const CudaVec3f* vel, const CudaVec3f* rest, int* outConn, int connTriCapacity, int* newEdges, int maxNewEdges, CudaVec3f* outPos, CudaVec3f* outVel, CudaVec3f* outRest, int vertexCapacity, int* d_counts)`
- **Arguments, outputs, and data flow:** Path + mesh/state → split connectivity/edges/state/counts.
- **What the data represent physically:** `path` is the ordered crack-edge sequence; `oldConn` is each triangle's vertex IDs; adjacency locates both sides. Positions, velocities and rest coordinates are copied/split into output arrays so duplicated crack vertices can separate while preserving state.
- **Where it runs and memory used:** `<<<1,1>>>`, serial; large thread-local arrays can spill to local memory. Nsight observed 2 launches.

**Flow entry 48c - function(s) in call order:** `__global__ void crackInciseKernel(const int* chainData, int nPairs, const int* oldConn, int numTriangles, int numVertices, const int* nbr, const int* vtxTriOff, const int* vtxTri, int* newConn, int* d_counts, int traceSplit, CudaVec3f* tgtPos, CudaVec3f* tgtVel, CudaVec3f* tgtRest)`
- **Arguments, outputs, and data flow:** Incise chain and post-split mesh → new connectivity/state and count/status array.
- **What the data represent physically:** `chainData` is the crack edge/vertex chain and `oldConn` is original triangle connectivity. It rewrites triangle-to-vertex connectivity and writes post-tear positions, velocities, and rest positions; `d_counts` reports resulting sizes/status.
- **Where it runs and memory used:** `<<<1,256>>>`; explicit shared arrays `s_init[1026]`, `s_split[1026]`, `s_upd[2048]`, plus scalar state: about 16.1 KiB shared/block. Nsight observed 2 launches.

**Flow entry 49 - function(s) in call order:** `double CudaTearingEngine<CudaVec3fTypes>::runIncise13OnDevice(const int* chainBase, int effPairs, int numTriPost, int numVtxPost, sofa::gpu::cuda::CudaVec3f* tgtPos, sofa::gpu::cuda::CudaVec3f* tgtVel, sofa::gpu::cuda::CudaVec3f* tgtRest, int counts13[4], bool& inciseRan)`
- **Arguments, outputs, and data flow:** `const int*`, three `int`s, three `CudaVec3f*`, `int[4]` output, `bool&` output → returns elapsed milliseconds as `double`; writes counts/status and launch flag.
- **What the data represent physically:** `chainBase` and `effPairs` describe the selected crack chain; `numTriPost/numVtxPost` size the target mesh; target arrays receive post-incision positions, velocities and rest coordinates. `counts13[4]` reports topology counts and `inciseRan` whether the kernel ran; return is elapsed milliseconds.
- **Where it runs and memory used:** Initializes counters H2D, launches `crackInciseKernel`, copies four counts D2H.

**Flow entry 50 - function(s) in call order:** `void CudaTearingEngine<CudaVec3fTypes>::commitGPUTopologyChange(int newNumTriangles, int newNumVertices, const int* vertexNewIndex, const int* sourceConn)`
- **Arguments, outputs, and data flow:** Two `int` counts and two `const int*` arguments (both nullable under documented defaults) → updates SOFA topology, adjacency, FEM and visual/topology caches.
- **What the data represent physically:** The new vertex/triangle counts and connectivity arrays describe the split mesh after a crack. This copies the device result into SOFA's CPU topology representation, then invalidates/rebuilds adjacency, FEM and rendering caches so future steps use the new mesh.
- **Where it runs and memory used:** Host topology commit with explicit connectivity D2H and changed topology H2D/rebuild.

**Flow entry 51 - function(s) in call order:** `void DefaultAnimationLoop::updateSimulationContext(const sofa::core::ExecParams* params, sofa::SReal dt, sofa::SReal startTime) const` → `void DefaultAnimationLoop::propagateAnimateEndEvent(const sofa::core::ExecParams* params, sofa::SReal dt) const` → `void DefaultAnimationLoop::updateMapping(const sofa::core::ExecParams* params, sofa::SReal dt) const` → `void DefaultAnimationLoop::computeBoundingBox(const sofa::core::ExecParams* params) const`
- **Arguments, outputs, and data flow:** Typed execution parameters and times → AnimateEnd event/tearing, mappings, then bounds for next frame/render.
- **What the data represent physically:** Updates simulation time, dispatches the end-of-frame event, recomputes mapped/dependent coordinates, and refreshes scene bounds for visualization/culling. Bounding boxes summarize geometry extents; they are not collision contacts.
- **Where it runs and memory used:** CPU orchestration; visual components may synchronize/read host mirrors. Nsight capture used batch mode, so it did not profile GUI rendering.

## 4. Return values versus state changes

- A `void` force-field call returns no force object: `addForce` writes contributions into the supplied `DataVecDeriv` force accumulator; kernels write output arrays/counters in device memory.
- A `bool` backend result reports success/failure. For example, `computeFeatureBasedProximityContacts(...)` returns success; the contact records are written to its output argument or retained in device workspace.
- IDs, pointer arguments, SOFA `Data`, registry entries, and output references are not return values. Section 3 names their types, data flow, and what each represents.
- `addDForce` writes the linearized response into `df`; it does not directly move vertices. The solver uses that response to compute the next state.

## 5. Compact dataflow ledger

Physically, the main payload changes form across this path: vertex coordinates and triangle IDs become object bounds; bounds become candidate pairs of whole models; triangle-level proximity creates local feature contacts; those contacts distribute penalty loads to vertices; FEM and contact loads are summed into a force vector; the solver converts that force response into a new state.

Each producer/consumer name below refers to the C++ method described with its exact formal parameter types and input meanings in §§2.1–2.3 and §3. This ledger tracks values between calls; it does not redefine their function signatures.

| Producer/call | Side effect/output parameter written | Consumer/call | Data consumed |
|---|---|---|---|
| `GpuSubCollisionPipeline::computeCollisionDetection` | current model bounding volumes | `GpuCollisionBroadPhase::addCollisionModel/endBroadPhase` | model references and bounds/device position pointers |
| `backend::computeBroadPhasePairsFromDevicePositions` or `computeBroadPhasePairs` | bool success return plus model-index pairs written through the gpuPairs reference (consumed on CPU) | `appendPotentialPair`, `cmPairs` | indices mapped back to SOFA model pointers; eligible pairs retained |
| `BroadPhaseDetection::getCollisionModelPairs` | host model-pair list | `GpuCollisionNarrowPhase::addCollisionPairs` / `addCollisionPair` | pair pointers queued for processing |
| CUDA indexed-surface extraction/cache | topology indices + device position pointers + surface IDs | `computeFeatureBasedProximityContacts` | geometry/topology input for candidate/contact generation |
| dense-grid candidate kernels | candidate triangle pairs in device workspace | `featureBasedProximityKernel` | candidate list, triangle indices, position buffers, contact distance |
| `featureBasedProximityKernel` | device proximity contacts + count | `recordContactHandle` | pointers/count/capacity tied to surface IDs |
| `CudaContactPenaltyForceField::init` | cached surface IDs | force backend `currentContactsFor` | ID lookup to this step's device contact handle |
| CUDA FEM and contact force `addForce` | internal + contact forces in SOFA force accumulator | `EulerImplicitSolver::solve` RHS build | total force vector |
| FEM/contact `addDForce` | tangent response in `df` | CG `q=A*p` / mechanical matrix product | operator action used by iterative solve |
| implicit solver update | next `x`, `v` | project/mapping/update visual visitors | constrained next state and render state |

## 6. What does and does not happen on the CPU

The CPU-side objects here are chiefly identifiers and orchestration: scene nodes, component links, topology metadata, model pointers, candidate model-pair dispatch, solver iteration and tear commit. These are distinct from the bulk arrays of vertex coordinates, forces, triangle state and contact records, which CUDA kernels access on the device in the measured direct path.

Methods mentioned in this placement summary use the signatures and typed parameter descriptions in §§2.1–2.3 and §3.

- CPU functions orchestrate SOFA visitors, component calls, model-pair bookkeeping, scene metadata, solver loop/convergence, and portions of configuration/topology preparation.
- Broad-phase GPU result pair indices are consumed by CPU code to form SOFA model pairs.
- The narrow phase can keep the contact records on the GPU (`proximityKeepContactsOnDevice=true`, `copyContactsToHost=false`); the penalty force field then reads that handle on the GPU.
- The GPU FEM and contact force fields explicitly use `deviceRead()`/`deviceWrite()` on their main vectors. Optional diagnostics such as `reportStats` and `SOFA_CUDA_FEM_FORCE_DEBUG_DUMP` can trigger CPU readbacks.
- This is a chain of multiple CUDA kernel launches called during a single SOFA timestep, not one fused kernel.
- A source-level device accessor does not prove there are no transfers elsewhere (collision model construction, topology/index preparation, matrix assembly/reductions, rendering/readback). A Nsight Systems trace is required to quantify transfers and CPU/GPU timeline.

## 7. Where simulation data lives, and when it moves

The words "device pointer" refer to an address for an array in GPU global memory. They do not mean shared memory. Shared memory is block-local scratch explicitly declared inside a kernel; registers/local storage hold each thread's temporary values. Each row below names the physical quantity represented by the array as well as its residency and transfer caveat.

For the exact C++ method inputs and their meanings in the transfers listed here, see the corresponding broad/narrow/force signatures in §3.3–3.5.

This section describes the selected `gpu_fem_collision_tearing.scn` path. “GPU memory” below means device global memory unless it explicitly says shared memory, registers, or local memory. GPU-global arrays are not the same thing as CUDA shared memory.

### 7.1 Memory spaces used by the active kernels

| Data / stage | Main storage during the operation | Details |
|---|---|---|
| SOFA scene graph, component settings, topology objects, collision-model pointers and `cmPairs` | CPU host memory | SOFA controls traversal and model-pair bookkeeping on the CPU. |
| Tissue/tool positions, velocities, forces and solver vectors with `CudaVec3f` | CUDA device global memory when accessed through `deviceRead()` / `deviceWrite()` | These are device pointers into SOFA CUDA vectors. The vectors may also have a host-side mirror; an accessor keeps the requested side current as needed. `deviceRead()` does not itself mean “always copy”: it can return an already-valid device allocation, or synchronize/upload if the host copy is newer. `deviceWrite()` marks device data as written; it does not download it. |
| Broad-phase input descriptors, object AABBs and pair list | Descriptors/AABBs/pairs in CUDA device global allocations; model-pair list in host `std::vector`s after readback | `computeObjectAabbsKernel` reads CUDA position pointers. Its per-thread min/max values are scalar temporaries; the 6×256 reduction array is explicitly CUDA shared memory. The output AABBs and pair list are global-memory buffers. |
| Narrow-phase triangle indices, dense-grid buckets, candidate pairs, proximity contact records and counters | CUDA device global memory for working/output buffers; topology indices also have a CPU cached copy | The indexed-surface path takes positions directly from the CUDA vector. Triangle index topology is uploaded to backend device workspace when the surface/topology cache key changes. Dense-grid insertion and feature-proximity kernels read/write global buffers. In the active FBP kernels there is no source-declared `__shared__` array; per-thread scalar/vector intermediates are compiler-managed, normally registers, with possible compiler spills to device local memory. |
| Penalty contact response | CUDA device global memory for contact records, positions, optional velocities and force accumulators | `accumulateContactPenaltyForcesKernel` has one thread per contact/entry and atomically updates the device force arrays. There is no explicit shared-memory array in this kernel. Nsight Compute measured 48 registers/thread for the profiled contact kernel. |
| CUDA FEM force and differential force | CUDA device global memory for positions, velocities, triangle state/metadata, `f` and `df` | The FEM kernels calculate per-triangle quantities in thread-local scalar/vector temporaries and use atomics to accumulate into global force arrays. No explicit shared memory is declared in these FEM kernels. Nsight Compute measured 30 registers/thread for the profiled add-force kernel. Compiler register spills, if any, would use device local memory; the source does not manually allocate a local-memory array. |
| Rendering / output | Depends on the visual model and GUI | The profiling scene was run in batch mode, so its Nsight transfer totals do not include GUI rendering. A visual run may add its own synchronization or readback paths. |

The active broad-phase reduction is one concrete example of shared memory: `BroadPhaseLegacy.cuh::computeObjectAabbsKernel` declares `__shared__ float values[6][256]`, stores each thread's extrema there, reduces them within the block, and writes one AABB to global memory. It is inaccurate to say all GPU data is in shared memory: shared memory is small and block-local; most mesh/state/workspace data is in device global memory. Thread-local values are usually in registers, not a separately allocated “thread-local GPU RAM” pool; register spills can use CUDA local memory, which is physically backed by device memory.

### 7.2 Source-visible transfers in this scene/path

| Direction / timing | Source function(s) and data | What moves, and why |
|---|---|---|
| CPU → GPU, initialization or whenever host is the newest copy | SOFA `CudaVector` coherence invoked by `deviceRead()` / `deviceWrite()` in the CUDA FEM, contact force field, broad phase and narrow phase | The scene initially provides many values on the CPU (XML positions, topology and component data). The first device access must make the GPU copy valid. Later accesses do not need to re-upload if the device copy remains current. The copy implementation is in SOFA's CUDA vector layer, not an explicit `cudaMemcpy` at each accessor call. |
| CPU → GPU, each broad-phase call | `void GpuCollisionBroadPhase::endBroadPhase()` → `bool SofaGpuCollision::backend::computeBroadPhasePairsFromDevicePositions(const std::vector<DevicePositionRange>& ranges, float padding, std::vector<BroadPhaseIndexPair>& pairs, std::string& diagnostic, BackendExecutionStats* executionStats)` | Copies the small `DevicePositionRange` descriptor array (`cudaMemcpyHostToDevice`). Position coordinates themselves are passed as pointers into existing CUDA vectors, not repacked/uploaded here. |
| GPU → CPU, each broad-phase call | `bool SofaGpuCollision::backend::computeBroadPhasePairsFromDevicePositions(const std::vector<DevicePositionRange>& ranges, float padding, std::vector<BroadPhaseIndexPair>& pairs, std::string& diagnostic, BackendExecutionStats* executionStats)` | Copies the device pair count and then any emitted `DeviceIndexPair`s to host vectors (`cudaMemcpyDeviceToHost`). `GpuCollisionBroadPhase::endBroadPhase()` maps those integer pairs to SOFA collision-model pointers and builds host `cmPairs`; this is an intentional GPU broad-phase → CPU orchestration boundary every step. |
| CPU → GPU, first use or topology change | `bool GpuCollisionNarrowPhase::extractCudaIndexedSurface(sofa::core::CollisionModel* collisionModel, sofa::core::CollisionModel*& outModel, TriangleIndexedSurface& outSurface)` builds host cached triangle indices; `bool computeDenseGridIndexedTriangleContacts(const TriangleIndexedSurface& tissueSurface, const TriangleIndexedSurface& toolSurface, const DenseGridConfig& config, std::vector<ExactContact>& contacts, std::string& diagnostic, BackendExecutionStats* executionStats)` in `DenseGrid.cuh` uploads indices through `cudaError_t copyHostArrayToDeviceAsync<T>(T* deviceDestination, const T* hostSource, T* pinnedStaging, const std::size_t elementCount, bool usePinnedStaging)`; the pointers identify target/device source/staging arrays, count is elements, and the bool selects pinned staging. | For `CudaVec3f` indexed surfaces with `useDirectDevicePositions=true`, this path does not upload the position arrays. It uploads triangle-index arrays when surface IDs/topology versions change. If direct device positions are disabled/unavailable, the fallback packs positions on CPU and uploads them too. Pinned host staging can be used for sufficiently large uploads. |
| CPU → GPU, per narrow-phase pair call | `computeDenseGridIndexedTriangleContacts(const TriangleIndexedSurface&, const TriangleIndexedSurface&, const DenseGridConfig&, std::vector<ExactContact>&, std::string&, BackendExecutionStats*)` and `computeFeatureBasedProximityContacts(const TriangleIndexedSurface&, const TriangleIndexedSurface&, const DenseGridConfig&, const FeatureBasedProximityConfig&, std::vector<ProximityContact>&, FeatureBasedProximityStats*, std::string&, BackendExecutionStats*)` | Each call refreshes/clears device workspaces and may upload topology only on cache miss/change. Grid/candidate/contact workspaces are allocated on device and reused; `cudaMemset`/kernels update them in device memory and are not host-to-device data copies. |
| GPU → CPU, per narrow-phase step when broad-phase pairs are needed | `GpuCollisionBroadPhase::endBroadPhase()` as above | Pair count and pair IDs are returned to SOFA host bookkeeping before the narrow phase is dispatched. This transfer is independent of whether contact records stay on the GPU. |
| GPU → CPU, only if `copyContactsToHost=true` or contacts are not kept on device | `void downloadDeviceProximityContacts(const DeviceProximityContact* deviceContacts, std::uint32_t hostContactCount, std::uint32_t maxContacts, std::vector<ProximityContact>& contacts, BackendExecutionStats* executionStats)` in `FbpKernels.cuh`, or exact-contact download in `DenseGrid.cuh`; then `void publishCudaTriangleContacts(sofa::core::collision::NarrowPhaseDetection* narrowPhase, CudaTriangleCollisionModel* firstModel, CudaTriangleCollisionModel* secondModel, const std::vector<ExactContact>& contacts)` | Device pointer/count/capacity supply contact records; the host vector and optional stats are output arguments. Copies the contact count and records into host vectors and publishes SOFA `DetectionOutput`. This is disabled in the selected scene (`copyContactsToHost=false`, `proximityKeepContactsOnDevice=true`), so it is not the intended force-field contact path here. |
| GPU → CPU, optional counter/diagnostic readback | `bool computeFeatureBasedProximityContacts(const TriangleIndexedSurface&, const TriangleIndexedSurface&, const DenseGridConfig&, const FeatureBasedProximityConfig&, std::vector<ProximityContact>&, FeatureBasedProximityStats*, std::string&, BackendExecutionStats*)` in `FbpKernels.cuh`; dense-grid candidate/contact-counter reads in `DenseGrid.cuh` | FBP counters are copied if `proximityReadContactCounter=true`, a readback interval selects the frame, detailed profiling is enabled, or contacts must be downloaded. Dense-grid stats/counters are copied under its counter/contact/profiling conditions. The selected scene leaves these diagnostic settings at their false/zero defaults and disables contact download. |
| GPU → CPU, only with contact diagnostics enabled | `void CudaContactPenaltyForceField::addForce(const MechanicalParams*, DataVecDeriv&, DataVecDeriv&, const DataVecCoord&, const DataVecCoord&, const DataVecDeriv&, const DataVecDeriv&)` → `bool accumulateContactPenaltyForces(const ContactPenaltyConfig&, std::uint64_t, std::uint64_t, void*, void*, const void*, const void*, const void*, const void*, ContactPenaltyStats*, std::string&)` / `ContactForces.cuh` | `reportStats=true` reads contact/active counts back to host for logging. The selected scene omits `reportStats` (default false), so this diagnostic readback should not run. |
| GPU → CPU, only with FEM debug dumping compiled in | `TriangularFEMForceFieldOptim<CudaVec3f>::addForce()` in `CudaTriangularFEMForceFieldOptim.inl` | `SOFA_CUDA_FEM_FORCE_DEBUG_DUMP` calls `f.hostRead()` and writes the full force vector to a text file. This is explicitly optional and should be off for normal profiling. |
| GPU → CPU, whenever host code requests current state/force data | SOFA CUDA-vector `hostRead()` / host accessors; possible consumers include CPU diagnostics, CPU mappings/components, and output/rendering paths | A host accessor synchronizes/downloads a device-newer vector. This occurs outside the explicit plugin `cudaMemcpy` call sites and depends on the scene and consumers. It is one reason source inspection alone cannot enumerate every transfer in an entire SOFA run. |

### 7.3 Does data return to the CPU after each timestep?

**Some data does return to the CPU during every timestep:** the GPU broad phase downloads model-pair count/indices so SOFA can build and dispatch its host-side collision-model pairs. Thus, “collision detection has no GPU→CPU transfer” is false even while the contact records themselves stay device-resident.

**The main tissue state and force arrays are not explicitly downloaded by the CUDA FEM or penalty-force code at the end of each step.** They are updated/read through CUDA device accessors and can remain device-current for the next GPU operation. A later CPU host accessor, diagnostic, CPU-only component, or visual/output consumer can trigger a readback. The selected batch scene has no GUI renderer, but the Nsight profile still observed transfers beyond the explicit broad-phase readback.

For the 100-step batch capture in `validation/penalty-response/results/nsight_gpu_profile_report.md`, Nsight Systems counted 4,403 D2H copies totaling 16,095,236 bytes, 112 H2D copies totaling 2,990,784 bytes, and 307 D2D copies totaling 36,480,108 bytes. **Those are whole-process CUDA runtime totals, not an exact per-function ledger.** The captured trace did not include successful CUDA API call stacks, so it cannot map every copy to its source function or payload. The table above lists source-visible transfers and their conditions; it must not be presented as attribution of all 4,403 D2H copies. D2D copies are device-memory operations, not CPU↔GPU transfers.

To attribute every observed copy, a new Nsight Systems capture must successfully collect CUDA API backtraces (or the copy sites must be wrapped with NVTX ranges); then correlate the captured call stacks/ranges with these source paths. Until then, the correct claim is: contact records and FEM/contact force work stay on device in the configured component path, but CPU model-pair orchestration and measured CPU↔GPU transfers remain.

## 8. Exact project source files to inspect

Use this file list together with section 3: the narrow-phase sources operate on triangle connectivity and closest features; the contact force field reads those records and mutates nodal force vectors; FEM computes restoring forces from deformed triangles; tearing reads stress/topology and duplicates/reconnects vertices to create a crack.

Function names in this source map point to the calls whose exact C++ input types and parameter meanings are given in §§2.1–2.3 and §3.

### Custom integration plugin

- `applications/plugins/SofaGpuCollision/src/SofaGpuCollision/init.cpp`
  - `initExternalModule`, `registerObjects`, component registration functions.
- `.../GpuCollisionPipeline.cpp`
  - `GpuCollisionPipeline::init`, `GpuSubCollisionPipeline::doInit`, `computeCollisionReset`, `computeCollisionDetection`; empty `computeCollisionResponse` override.
- `.../GpuCollisionBroadPhase.cpp`
  - `GpuCollisionBroadPhase::init`, `beginBroadPhase`, `addCollisionModel`, `endBroadPhase`, local `appendPotentialPair`.
- `.../GpuCollisionNarrowPhase.cpp`
  - `GpuCollisionNarrowPhase::init`, `beginNarrowPhase`, `addCollisionPair`, `endNarrowPhase`, `extractCudaIndexedSurface`, `publishCudaTriangleContacts`.
- `.../cuda/GpuCollisionBackend.cu`
  - CUDA translation-unit umbrella that includes the backend modules.
- `.../cuda/detail/DenseGrid.cuh`, `FbpKernels.cuh`
  - dense-grid candidate generation, feature-based contact generation, contact handle recording.
- `.../cuda/detail/ContactForces.cuh`
  - contact penalty force and dforce kernels/drivers.
- `.../CudaContactPenaltyForceField.cpp`
  - `resolveSurfaceId`, `init`, `addForce`, `addDForce`.

### Existing SOFA scheduling and solver

- `Sofa/framework/Simulation/Core/src/sofa/simulation/DefaultAnimationLoop.cpp`
  - `step`, `animate`, `collisionDetection`, integration/event/mapping calls.
- `Sofa/framework/Simulation/Core/src/sofa/simulation/CollisionVisitor.cpp`
  - collision reset -> detection -> response dispatch order.
- `Sofa/Component/Collision/Detection/Algorithm/src/sofa/component/collision/detection/algorithm/CompositeCollisionPipeline.cpp`
  - delegates each phase to subpipelines.
- `Sofa/framework/Simulation/Core/src/sofa/simulation/SolveVisitor.cpp`
  - finds each `OdeSolver`, calls `solve`.
- `Sofa/framework/Simulation/Core/src/sofa/simulation/MechanicalOperations.cpp`
  - force and differential-force visitor dispatch.
- `Sofa/framework/Simulation/Core/src/sofa/simulation/mechanicalvisitor/MechanicalComputeForceVisitor.cpp`
  - calls each force field's `addForce`.
- `Sofa/framework/Simulation/Core/src/sofa/simulation/mechanicalvisitor/MechanicalComputeDfVisitor.cpp` and `MechanicalAddMBKdxVisitor.cpp`
  - calls force-field differential/matrix operations.
- `Sofa/Component/ODESolver/Backward/src/sofa/component/odesolver/backward/EulerImplicitSolver.cpp`
  - `EulerImplicitSolver::solve` force/RHS/matrix solve/state update.
- `Sofa/Component/LinearSolver/Iterative/src/sofa/component/linearsolver/iterative/CGLinearSolver.inl`
  - `CGLinearSolver::solve`, CG loop and matrix-vector products.
- `applications/plugins/SofaCUDA/Component/src/SofaCUDA/component/solidmechanics/fem/elastic/CudaTriangularFEMForceFieldOptim.inl` and `.cu`
  - CUDA FEM `addForce`/`addDForce` wrappers and kernels.

## 9. Limits and correct claims

- The combined scene and Nsight capture prove that the named CUDA collision, contact, FEM, mechanical-vector, and tearing kernels execute in one process. They do not prove all inputs or algorithms are correct.
- Contact response is the integrated `CudaContactPenaltyForceField`; it does not consume Arfin's separate iterative-response output. `GpuSubCollisionPipeline::computeCollisionResponse()` is empty because the penalty field runs later during solver force evaluation.
- CPU work remains in SOFA scheduling, model-pair dispatch, solver control, metadata, tear decisions/commit, and rendering. The profile measured transfers; this is neither GPU-only nor zero-copy.
- Tearing uses CUDA stages but is hybrid. In particular, crack walking and crack splitting each use a one-thread kernel; SOFA topology/state work is host-side.
- The audit's 630,044 comparisons with zero mismatches cover only exercised comparisons against implementation reference calculations. This is not an independent physical oracle; rows marked `not checked` are unvalidated.
- The demonstrated membrane does not establish anatomical realism, robust 3D bending, haptic latency, or 60 FPS on a representative workload.

## 10. Short summary

One SOFA timestep updates the blade, finds candidate surface pairs, creates GPU contact records, adds CUDA penalty and FEM forces, solves for tissue motion, then processes a stress-triggered crack and updates topology. CPU orchestration and some host/device transfers remain.

## 11. Combined scene and numerical run

`validation/tearing/gpu_fem_collision_tearing.scn` instantiates the GPU broad/narrow phases, device-resident proximity contacts, `CudaContactPenaltyForceField`, `TriangularFEMForceFieldOptim<CudaVec3f>`, and `CudaTearingEngine<CudaVec3f>` on the same animated tissue/tool scene. The configured response is penalty-based; the tear consumes FEM triangle stress and topology.

A 150-step audit-enabled batch run exited successfully and produced one tear at frame 43. Its stage audit reported 630,044 checked comparisons and zero mismatches, with other stages explicitly `not checked`. The separate audit-off run completed 150 steps in 0.492099 s (304.817 reported batch steps/s); this synthetic batch rate is not interactive FPS or a production guarantee. Details and logs are in `validation/tearing/results/numerical_integrated_150*.log` and `GPU_INTEGRATION_SUMMARY.md`.

## 12. GPU execution, memory, and measured evidence

**Nsight Systems, combined scene, 150 batch steps (2026-11-17; RTX 4050 Laptop GPU):**

| Kernel family / kernel | Launches | What the launch proves |
|---|---:|---|
| `computeObjectAabbsKernel`, `broadPhaseCompactKernel` | 150 each | GPU computes object bounds and candidate model pairs. |
| Dense-grid candidate generation, feature proximity, contact force | 134 each | GPU candidate triangles, closest features, and penalty forces for active pair frames. |
| FEM `addForce` | 150 | CUDA computes triangle elastic forces each step. |
| FEM `addDForce`, contact `addDForce` | 4,557; 4,523 | CUDA tangent-force work inside iterative solver passes. |
| `MechanicalObjectCudaVec_vDot_kernel` | 8,964 | CUDA mechanical-vector operations/reductions. |
| `crackMarch2Kernel`; crack split; crack incise | 2; 2; 2 | CUDA tearing kernels ran; crack marching itself is serial (`<<<1,1>>>`). |

Run-wide Nsight transfer totals: **33.576 MB D2H**, **24.453 MB H2D**, **39.875 MB D2D**. These include initialization and topology change and are not attributed byte-for-byte to a C++ owner. The profile does not measure whole-run GPU busy percentage, CPU-core utilization, GUI rendering, or 60-FPS performance.

Nsight Compute sampled the contact force kernel at 256x256 threads, 48 registers/thread, 73.7% achieved occupancy; the FEM force sample used 219x64 threads, 30 registers/thread, 40.7% achieved occupancy. Per-kernel samples are not whole-run utilization or a proof of optimal efficiency.

The separate 100x100 contact/FEM benchmark ran 5,000 steps in 118.428 s on CPU and 10.2371 s on CUDA (11.57x scene-level batch speedup). This is a different scene and does not measure the integrated tearing workload. Full methods, commands, transfer caveats, and raw traces: [`validation/tearing/results/nsight_integrated_tearing_report.md`](validation/tearing/results/nsight_integrated_tearing_report.md) and [`validation/penalty-response/results/cpu_gpu_comparison_report.md`](validation/penalty-response/results/cpu_gpu_comparison_report.md).

**Memory layout:** positions, velocities, force vectors, topology indices, AABBs, contacts, FEM state, and tear workspaces are primarily device-global arrays. The broad-phase AABB kernel uses 6 KiB shared memory per block. The incise kernel uses about 16.1 KiB shared memory per block. Most contact/FEM intermediates are registers; split-kernel thread-local arrays can spill to CUDA local memory (device-backed). CPU holds the scene graph, SOFA topology, model pointers, and solver orchestration. H2D/D2H transfers occur for initialization, broad-phase pair dispatch, selected tear data, and topology rebuild; contact records normally remain on-device for the configured penalty path.

## 13. Constraint response + post-response stress + tearing scene

This is the current integrated path in `validation/integration/triangle_gpu_fem_constraint_tearing_reduced.scn`. It uses one `CudaVec3d` tissue mechanical state for Optim FEM and updated tearing; the collision surface is a mapped CUDA surface used by `SofaGpuCollision`. Scene setting `contactFilter="reduced"` is required to include edge-edge contacts. The numerical no-tear scene is `triangle_gpu_constraint_reduced_no_tear.scn`.

### Per-timestep sequence and data handoff

1. **Free-motion/FEM solve.** SOFA's `FreeMotionAnimationLoop` advances the timestep. Optim FEM's `addForce(...)` reads the tissue `DataVecCoord` positions, velocity, triangle rest/material data and writes elastic contributions into the solver force vector. Its `addDForce(...)` uses each solver trial displacement to produce tangent-force contributions. CUDA kernels write triangle stress/frame state and nodal force/differential-force arrays; CG/ODE solver work advances the free-motion state.
2. **GPU collision detection.** `GpuCollisionBroadPhase::endBroadPhase()` passes device position ranges to `computeBroadPhasePairsFromDevicePositions(...)`; CUDA reduces vertices into per-model AABBs, generates candidate model pairs, and copies pair IDs/count to host SOFA bookkeeping. `GpuCollisionNarrowPhase::endNarrowPhase()` calls the feature-proximity backend with device positions and cached triangle indices. Its output is a device array of `DeviceProximityContact` records (feature kind, feature vertex/edge indices, closest-point parameters, separation/normal and surface IDs); a recorded contact handle lets the constraint solver access these records without downloading them.
3. **Constraint row construction.** SOFA calls `GpuContactConstraintSolver::prepareStates(const sofa::core::ConstraintParams*, sofa::core::MultiVecId, sofa::core::MultiVecId)`, which clears the multiplier (`lambda`) and correction (`dx`) vectors. It then calls `buildSystem(const sofa::core::ConstraintParams*, sofa::core::MultiVecId, sofa::core::MultiVecId)`. `buildSystem` reads device collision-surface positions, free-motion positions, DOF masks, contact distance, friction and filter, then creates `ConstraintBuildInput` and calls `bool buildContactConstraints(ConstraintWorkspace*, const ConstraintBuildInput&, ConstraintBuildStats*, ConstraintTimings*, std::string&)`. The selected scene maps `contactFilter="reduced"` to `ConstraintContactFilter::Reduced`. GPU selection kernels remove redundant contacts while retaining VF, FV and EE feature types. For EE selection, the record is assigned to a nearest deformable-edge endpoint for deterministic duplicate reduction; the generated row still uses both edges' closest-point/barycentric weights. The output is compact rows/Jacobians in the constraint workspace plus CPU-side row/contact counts; it is not a downloaded contact list.
4. **Constraint solve and correction.** SOFA calls `solveSystem(const sofa::core::ConstraintParams*, sofa::core::MultiVecId, sofa::core::MultiVecId)`, which calls `solveContactConstraints(...)`; the GPU solver updates contact multipliers, iteration count and residual. Then `applyCorrection(const sofa::core::ConstraintParams*, sofa::core::MultiVecId, sofa::core::MultiVecId)` calls `computeContactCorrection(...)` and `applyMotion(...)`, producing corrected position/velocity state. **This triangular `CudaVec3d` route is hybrid:** `buildSystem` reads free tissue positions and the FEM system matrix on the host and uploads inputs to CUDA; `applyCorrection` downloads the deformable correction and applies it through the CUDA vector's host view. A later `x.deviceRead()` for post-response FEM refresh makes the corrected state current on the device again. So the contact row selection/iterative solve is GPU work, but the full tissue state is not resident on GPU across every response operation.
5. **Post-response FEM stress refresh.** `CudaTearingEngineUpdated<DataTypes>::handleEvent(sofa::core::objectmodel::Event*)` handles `AnimateEndEvent` after its `dampCoasters()` pass, reads corrected `DataVecCoord* x` and `DataVecDeriv* v`, then calls virtual `void TriangularFEMForceFieldOptim<DataTypes>::computeStressAtState(const DataVecCoord&, const DataVecDeriv&)` when `stressSource="optimFEM"`. For `CudaVec3d`, that specialization invokes the CUDA wrapper with exact signature `void TriangularFEMForceFieldOptimCuda3d_updateStress(unsigned int size, const void* x, const void* v, void* triangleState, const void* triangleInfo, unsigned int nbTriangles, const void* gpuTriangleInfo, double gamma, double mu)`. The wrapper launches the FEM constitutive kernel over triangles, updates stress/frame state from corrected positions, and uses null force output plus `accumulateForces=false`; it does not add another FEM force to the solver vector. `v` is unused for this position-derived stress. The refreshed device triangle-state pointer is republished for the tearer.
6. **Tear detection and topology edit.** Still in `AnimateEndEvent`, the tearer calls `runGPUPhase1(const DataVecCoord&, const DataVecDeriv&)` to select a tear candidate and produce GPU march data. In this validation scene `inciseOnlyTear=true`: it skips the failing GPU split/incise commit, converts the marched triangle path to edge IDs on the host, removes disconnected/repeated-edge loops, selects the longest simple connected segment, and calls SOFA's CPU `TriangleSetGeometryAlgorithms::InciseAlongEdgeList(...)`. That call mutates the triangle topology and duplicates seam vertices; FEM `reinit()` and visual refresh then consume the updated topology. This tested path does not call `commitGPUTopologyChange`. The alternative `inciseOnlyTear=false` GPU-commit branch uses `commitGPUTopologyChange(int, int, const int*, const int*)`, which replays UniformMass point creation by appending each new vertex ID to `d_indices` and updating `d_vertexMass` or `d_totalMass` according to `d_preserveTotalMass`. `UniformMass::addMToMatrix()` assembles diagonal blocks only for IDs in `d_indices`; without replay, new DOFs can create empty rows on the next system assembly.

### New-path function signatures and data handoffs

| Call, in order | Exact C++ input types and physical meaning | Return/output |
|---|---|---|
| `GpuContactConstraintSolver::prepareStates` | `const sofa::core::ConstraintParams* cParams` (constraint-order/context); `sofa::core::MultiVecId res1, res2` (SOFA result-coordinate and result-derivative vector IDs) | `bool`; clears/allocates solver-owned `MultiVecDeriv` vectors for multipliers `lambda` and correction `dx`. |
| `GpuContactConstraintSolver::buildSystem` | Same typed arguments; reads free positions, contact handles, mapped surface positions, masks, FEM system matrix, friction and contact distance from links/data | `bool`; creates device constraint rows/Jacobians/compliance inputs and updates CPU `Data<int>` contact/row counters. Its `true` return means the callback completed; diagnostic state can still report a failed stage. |
| `backend::buildContactConstraints` | `ConstraintWorkspace* ws` (scratch/output arrays), `const ConstraintBuildInput& input` (surface IDs/pointers, free positions, counts, masks, filter/friction), `ConstraintBuildStats* stats`, `ConstraintTimings* timings`, `std::string& diagnostic` | `bool`; writes selected contact IDs, compact constraint rows/Jacobians and counts into workspace/stats; error text goes through `diagnostic`. |
| `GpuContactConstraintSolver::solveSystem` | `const sofa::core::ConstraintParams*`, `sofa::core::MultiVecId`, `sofa::core::MultiVecId` | `bool`; GPU `solveContactConstraints` updates workspace multipliers/impulses; solver `Data<int>` iteration count and `Data<SReal>` residual are updated. |
| `GpuContactConstraintSolver::applyCorrection` | `const sofa::core::ConstraintParams* cParams`, `sofa::core::MultiVecId res1`, `sofa::core::MultiVecId res2` | `bool`; retrieves per-vertex correction/rigid impulses, then mutates result position/velocity vectors through `applyMotion`; the return is callback status, not the correction value. |
| `CudaTearingEngineUpdated<DataTypes>::handleEvent` | `sofa::core::objectmodel::Event* event` (SOFA animation event; this branch checks `AnimateEndEvent`) | `void`; after `dampCoasters`, reads corrected position/velocity, calls stress refresh, tear detector and possible deferred topology commit. |
| `TriangularFEMForceFieldOptim<DataTypes>::computeStressAtState` | `const DataVecCoord& x` (corrected vertex-position array), `const DataVecDeriv& v` (velocity array; unused by this CUDA stress specialization) | `void`; mutates FEM triangle stress/frame `Data`/device array; does not return a force vector. |
| `TriangularFEMForceFieldOptimCuda3d_updateStress` | `unsigned int size` (vertex count); `const void* x` (device CudaVec3d positions); `const void* v` (unused here); `void* triangleState` (device per-triangle outputs); `const void* triangleInfo` (device triangle material/rest data); `unsigned int nbTriangles`; `const void* gpuTriangleInfo` (device triangle index/material metadata); `double gamma, double mu` (Lamé parameters) | `void`; launches one CUDA thread per triangle; writes the updated triangle stress/frame, with force output null and force accumulation disabled. |
| `CudaTearingEngineUpdated<DataTypes>::runGPUPhase1` | `const DataVecCoord& x` (corrected vertex positions), `const DataVecDeriv& v` (velocity; unused in current implementation) | `bool`; selects/advances tear candidates and fills internal tear buffers; no physical force is returned. The later event branch consumes pending split state and updates topology. |
| `CudaTriangleSetGeometryAlgorithms<DataTypes>::InciseAlongEdgeList` (override of SOFA's triangle geometry algorithm) | `const sofa::type::vector<sofa::core::topology::BaseMeshTopology::EdgeID>& edges` (ordered cut edges); `sofa::type::vector<sofa::core::topology::BaseMeshTopology::PointID>& new_points` (output IDs of duplicated seam vertices); `sofa::type::vector<sofa::core::topology::BaseMeshTopology::PointID>& end_points` (output IDs at cut endpoints); `bool& reachBorder` (output boundary-reach flag) | `bool`; on success mutates CPU SOFA topology and fills the output point lists. This is the selected `inciseOnlyTear` route used in the latest verification runs. |
| `CudaTearingEngineUpdated<DataTypes>::commitGPUTopologyChange` | `int newNumTriangles` (triangle count after rewrite); `int newNumVertices` (vertex count after split); `const int* vertexNewIndex` (old-to-new vertex remap, nullable on supported paths); `const int* sourceConn` (rewritten triangle vertex IDs) | `void`; commits topology/FEM and dependent component state in the alternate GPU topology route. It appends new IDs to matching `UniformMass<DataTypes>::d_indices`, then mirrors SOFA's resize policy: preserve total mass by recalculating per-vertex mass, or preserve per-vertex mass by updating total mass. |

### CPU/GPU boundaries in the constraint route

| Handoff | What crosses | Code path and meaning |
|---|---|---|
| GPU collision → CPU SOFA | Broad-phase candidate model-pair count and integer IDs | `GpuCollisionBroadPhase::endBroadPhase()` receives the compact pair array so SOFA can dispatch its model objects to narrow phase. Detailed feature contacts remain in a device handle. |
| CPU → GPU, response build | Free-motion tissue positions (`CudaVec3d` read through host view), deformable matrix data, and masks/configuration | `GpuContactConstraintSolver::buildSystem()` uses `readDeformableMatrix()` and `cParams->readX(...)->getValue()`; `buildContactConstraints()` uploads the float free-position array and the backend factorization uploads matrix arrays. GPU mapped collision surface positions are passed by device pointer. |
| GPU → CPU, response correction | Per-vertex correction vector | `computeContactCorrection()` writes host correction data; `applyMotion()` combines it with free position/velocity and updates the `CudaVec3d` state through host accessors. |
| CPU → GPU, post-response stress | Corrected tissue positions | `computeStressAtState()` calls `x.deviceRead()`; because response just wrote the host view, this synchronizes the corrected position array to the GPU before the stress-only kernel. |
| GPU → CPU, tearing/topology | Crack candidate/march counts and triangle/edge path IDs; then topology bookkeeping | `inciseOnlyTear=true` uses the GPU march result to build a short host edge list and SOFA commits the seam on CPU via `InciseAlongEdgeList`; the alternate GPU topology route reads back changed connectivity and commits via `commitGPUTopologyChange`. |

The 10-step Nsight totals (2.696 MB H2D, 2.650 MB D2H, 0.285 MB D2D) are whole-process totals and are not byte-attributed to these rows. This route proves connected same-step execution, but it has material host/device synchronization in constraint response and does **not** yet meet the stronger goal that bulk positions stay on the GPU continuously through detection, response, FEM and tearing.

**Memory for this route:** CUDA collision contacts, selected constraint rows/Jacobians, solver multipliers/compliance, and FEM triangle stress/frame arrays reside in GPU global memory while CUDA kernels use them. The `CudaVec3d` mechanical vector has coherent host/device views; this constraint route writes the response-corrected state through the host view, then `deviceRead()` syncs positions back for the post-response FEM kernel. Host `std::vector<float>` free positions, host CSR matrix extraction, and host correction arrays are staging data. The tiled Gauss-Seidel kernel uses dynamic shared memory; each CUDA thread also uses registers for local row/contact values. No per-kernel shared-memory byte count was extracted for this capture.

### Verification and limits

- The 60-step no-tear run produced 26 active-contact checks with CPU-reference convergence; maximum GPU residual was 0.910223 of tolerance and maximum GPU/reference correction distance was `3.42029e-5 m`.
- A 10-step verbose run emitted ten `[post-response-FEM]` markers at `t=0.005` through `0.050 s`, and exited 0. The log is [`validation/integration/triangle_gpu_constraint_reduced_poststress_verbose.log`](validation/integration/triangle_gpu_constraint_reduced_poststress_verbose.log).
- Nsight Systems saw 20 `TriangularFEMForceFieldOptimCudaVec3_addForce_kernel<double>` launches in 10 steps: 10 normal force passes plus 10 stress-only refreshes. It also saw 10 each of `featureBasedProximityKernel`, `computeObjectAabbsKernel`, and `broadPhaseCompactKernel`, and 3 `constraintTiledGaussSeidelKernel` launches when contacts were active. The full-process copy totals were 2.696 MB H2D (181 calls), 2.650 MB D2H (371), and 0.285 MB D2D (39); these include initialization/teardown and are not phase-attributed.
- The initial EE-only raw set had 11 records; reduced selection kept 2 EE contacts and built 6 friction rows. The next active sample included VF/FV and EE contacts, producing 9 rows. Thus the path exercises every feature category but deliberately does not keep every raw record. `contactFilter="all"` did not converge on the initial redundant EE set.
- The earlier GPU-topology low-threshold run completed 60 steps with 41 mass-index replays but all 41 GPU incise diagnostics failed. The follow-up runs use `inciseOnlyTear=true` and succeed through SOFA's CPU `InciseAlongEdgeList`. In the main scene, 4 connected edges duplicate 3 vertices; 27 post-cut active-contact response samples had converged CPU references. In the reduced scene, a 30-edge out-and-back input is sanitized to 15 simple connected edges and duplicates 14 seam vertices. The maximum new-to-original separation grows from 0.0323 at the first post-cut sample to 0.6104 scene units at sample 50. After that cut, 18 active-contact response samples were recorded from `t=0.065` to `0.150 s`; each CPU reference converged, total normal impulse was positive, and maximum GPU correction error was 0.26791 of tolerance. Both runs exited 0 without sparse-matrix warnings, Cholesky failures, or SOFA errors. This proves successful topology incision, seam opening, and active response in these tests; GUI appearance and general repeated-tear stability remain unverified. See [`validation/integration/triangle_gpu_fem_constraint_tearing_incise_only.log`](validation/integration/triangle_gpu_fem_constraint_tearing_incise_only.log), [`validation/integration/triangle_gpu_constraint_incise_only_verify.csv`](validation/integration/triangle_gpu_constraint_incise_only_verify.csv), [`validation/integration/triangle_gpu_fem_constraint_tearing_reduced_incise_only.log`](validation/integration/triangle_gpu_fem_constraint_tearing_reduced_incise_only.log), and [`validation/integration/triangle_gpu_constraint_reduced_verify.csv`](validation/integration/triangle_gpu_constraint_reduced_verify.csv).

Detailed artifacts and commands are in [`validation/integration/triangle_pipeline_verification.md`](validation/integration/triangle_pipeline_verification.md) and [`validation/integration/SOURCE_INTEGRATION_AND_RESPONSE_COMPARISON.md`](validation/integration/SOURCE_INTEGRATION_AND_RESPONSE_COMPARISON.md).
