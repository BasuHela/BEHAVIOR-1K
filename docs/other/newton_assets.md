# Newton asset import and object lifetimes

By default, objects and sensors still inherit from `BasePrim`. To select the native hierarchy,
set these variables in a fresh process before importing OmniGibson.

```bash
export OMNIGIBSON_PHYSICS_BACKEND=newton
export OMNIGIBSON_RENDER_BACKEND=none
export OMNIGIBSON_HEADLESS=1
export OMNIGIBSON_NEWTON_NATIVE_ASSETS=1
```

For rendering or another physics backend, unset the native flag and start a new process.
Both paths keep the public `DatasetObject` and `Robot` interfaces. The flag selects the binding
and the lifetime of editable handles. Both paths use the shared operations below. When running
Newton, both also use the model index and controller rows.

The native path separates four responsibilities.

1. `omnigibson.entities` implements the operations on bodies, joints and articulations.
2. `omnigibson.usd` reads the composed stage, applies the required edits and provides editable handles on demand.
3. `omnigibson.objects.newton_entity` binds public objects to the imported asset and its physics views.
4. `og_newton_runtime.entities` indexes the model topology. Physics views use the index to address current state and control arrays.

The physics backend still builds the model from the stage. No offline asset conversion or changes to
the Newton packages are required. The native path keeps a Python object for each link and movable
joint so callers can use `obj.links` and `obj.joints`. Those objects share operations with the legacy
classes. Mesh queries can use imported data without creating an editable USD handle for every shape.

See the [compatibility removal checklist](newton_compatibility.md) before retiring a backend,
changing a fallback or dropping support for a saved format.

## Finding the implementation

Public imports under `omnigibson.prims` still resolve old class names. Use this map when tracing
a call that previously entered through one of those modules.

| Public entry point | Shared implementation | What the native path owns |
| --- | --- | --- |
| `BasePrim` | `entities/state.py` handles initialization and serialization. `usd/stage.py` supplies edit operations. | Entity state and an address on the owning stage |
| `XFormPrim` | `usd/transform.py` and `usd/authoring.py` | Pose access or an authored frame |
| `EntityPrim`, `JointPrim` | `entities/articulation.py` and `entities/joint.py` | Ordered links, a view and the joint layout |
| `RigidPrim`, `RigidDynamicPrim`, `RigidKinematicPrim` | `entities/rigid.py`, `entities/dynamic.py` and `entities/kinematic.py` | A link and its backend binding |
| `GeomPrim`, `ClothPrim` | `usd/geometry.py`, `usd/rigid.py` and `usd/cloth.py` | Imported shapes or a cloth particle range |
| `MaterialPrim` and its subclasses | `usd/surface.py` reads preset inputs. `usd/material.py` implements editable materials. | Material inputs for headless fluid color |

`EntityState` has no USD reference or load and removal callbacks. The legacy `BasePrim` also
uses it. Only the legacy class keeps a persistent prim and handles loading and removal through
that reference. See `usd/entity.py` for the native import and explicit edit path.

## Checking object types

Keep using `DatasetObject` and `Robot` for high-level type checks. When the native path is enabled,
these objects, rigid and cloth links, joints and sensors are independent of `BasePrim`. Code that checks a
concrete Prim class can use the shared interfaces below with either setting of the native flag.

| What the caller needs to identify | Shared type |
| --- | --- |
| An entity with the articulation interface | `omnigibson.entities.articulation.ArticulationAPI` |
| A rigid link | `omnigibson.entities.rigid.RigidBodyAPI` |
| A dynamic link | `omnigibson.entities.dynamic.DynamicBodyAPI` |
| A kinematic link | `omnigibson.entities.kinematic.KinematicBodyAPI` |
| A cloth link | `omnigibson.usd.cloth.ClothAPI` |
| A joint | `omnigibson.entities.joint.JointAPI` |

For example, `isinstance(link, RigidDynamicPrim)` will return false for a native dynamic link.
Import `DynamicBodyAPI` from `omnigibson.entities.dynamic` and use `isinstance(link, DynamicBodyAPI)`.
An entity with a single rigid link also implements `ArticulationAPI`. Use the object's joint
information to determine whether it has movable joints.

## Where the data lives

| Lifetime | Owner | Contents |
| --- | --- | --- |
| One native object, link, joint or sensor | `omnigibson.entities.state.EntityState` | Name, scene, initialization and serialized size |
| Import of one composed object | `og_newton_runtime.assets.read_topology` | Link order, root, joints and attachment metadata |
| One movable joint in a live view | `omnigibson.entities.joint.JointLayout` | Name, path, view index, DOF offset and count |
| One link, until its next `update_meshes()` | `omnigibson.usd.rigid.LinkGeometry` | Collision and visual geometry, edit targets and publication state |
| One physics context | `og_newton_runtime.geometry.CollisionGeometryPool` | Immutable source triangles and processed local geometry |
| One finalized model | `og_newton_runtime.entities.NewtonEntityIndex` | Body and joint paths, parent and child rows, shape ownership, free joints and coordinate offsets |
| One controller view on that model | `_NewtonBatchArticulationView` | Device indices for the controlled bodies, joint coordinates and velocities |
| One simulation step | `NewtonBackend` | Active state, controls and contact data |

The USD stage owns the authored assets. A source file and its composed scene instance can have different
joints. Read each at its own import boundary. Apply the same schema edits and validate transforms in the
same order as the existing loader. Pass the composed stage to Newton for the actual mass, inertia and
shape import. No precompiled scene is required.

`omnigibson.usd.entity.import_entity` lends the object its composed USD node for the duration of the
authoring callbacks and drops the reference even if a callback raises. `EntityEdits` resolves later edits
from a weak reference to the stage and an absolute path. Only the owning stage can service the edit.
A holonomic base resolves its world anchor while setting its pose. Assisted grasping keeps the opaque handle returned by the physics backend for each arm. Newton
uses an attachment slot and returns a path without creating a USD joint. Release the handle through
the same backend. Saving and restoring a grasp uses its constraint parameters.

Native body, joint and articulation operations also check the owning stage before using a physics view.
A stale object cannot apply a joint effort or write body mass, gravity or velocity to a replacement with
the same path. Switching back to the original live stage restores access. Removal and explicit refresh
permanently retire the corresponding bindings.

The controller registry can reuse a group and slot. After removing a robot, reacquire the active robot
before sending actions or changing controllers. A saved (group, slot) pair does not identify an owner.

## Model and controller indices

After Newton finalizes a model, the backend copies the builder's structural arrays into a
`NewtonEntityIndex`. The two terminal offsets come from the builder's coordinate and velocity
counts. The index includes joints without USD paths. It preserves path aliases, reverse lookup
order and the original joint traversal. It owns no USD nodes, object callbacks or live tensors.

Each rigid body view checks which index it was bound to. A replacement can reuse both a row and a
path. The old view must reject access until it is initialized against the new model. A build that
drops the body retains the previous weak reference. Otherwise, a removed body could look like a
new body waiting for its first binding and read the replacement's authored pose. Controller
views refresh their device indices after a rebuild. Uniform groups gather positions, velocities
and targets using these rows. Groups with different DOF counts still pad the individual results.
Position targets use coordinate rows. Velocity targets and forces use DOF rows. Writes retain
the requested row order. Always read the current state and control buffers because Newton can
swap buffers between steps.

A frame attached to a body uses its authored scale and local offset together with the current
Newton pose. A USD change or model rebuild discards the stored attachment. Stopped simulations and
model construction read the stage directly. The native path can also reuse a confirmed disabled
emitter flag while the simulator tracks the same stage revision. An active emitter still follows
the link each step. A stage change or a disabled listener forces a fresh check.

## Joint order, reset and saved state

The importer reads movable joints in the order provided by the articulation view. A fixed
joint can have the same DOF offset as the next movable joint. Skip the fixed row and use the
movable row's index directly. Native joints read authored drive properties during binding and
on explicit refresh without running a second generic load callback. A lookup by path is still needed when a separately constructed
joint has no row or the view has changed.

During `keep_still()`, the native path validates each range before writing joint velocities
and efforts once per articulation. A Newton velocity write runs forward kinematics for the
whole model. Only driven joints receive a zero velocity target. The legacy path still invokes
the individual joints. Neither path changes the order in which the model is built.

Native rigid links and individual joints have fixed serialized sizes. A kinematic pose uses
seven values. A dynamic link adds six velocity values. An individual joint stores position,
velocity and both targets for each DOF. Initialization can calculate these lengths without
serializing live buffers. Variable layouts still measure the serialized state.

An articulation archive stores position and velocity vectors in the view's DOF order. Older
dictionaries can instead identify joints by name. Reordering the model can give a valid index
a new owner. A future importer that changes this order must also translate the saved vectors
and controller indices. Check ordered labels and contact records together. Identical numeric
shape pairs alone can describe different bodies.

## Refreshing an edited asset

After editing a loaded asset, refresh the affected data and reacquire any handles you kept.
Ordinary pose or velocity updates do not require a topology refresh.

| Change | Refresh | What to read again |
| --- | --- | --- |
| Mesh vertices or child shapes | `link.update_meshes()` | Mesh handles, hull points, volumes and collision buffers |
| Added or removed links | `obj.update_links()` | Link paths, the root, the articulation tree and attachment metadata |
| Rebuilt articulation view | `obj.update_joints()` with physics running | Joint handles and limits in the current joint order |

A backend can refresh an articulation view in place. Before using a joint's degree-of-freedom
range, the joint checks that the live view still maps the same name and path to the same index,
offset and count. An unchanged mapping remains usable. A stale mapping raises `RuntimeError` before any
state or target write. If `joint.update_handles()` fails, the previous range stays unavailable.
Refresh the owning object's joints after rebuilding the model and look up the joint again by name.

The physics backend still owns model rebuilds. Refreshing the Python bindings alone cannot add a
body to the running model. If mesh import raises before installation, the link retains its previous
geometry and cached queries. This does not roll back edits already authored on the USD stage.

Dynamic bodies and articulations accept world and scene poses. Kinematic links also accept poses
relative to the USD parent. During play the backend uses the resulting world pose.

## Geometry reads and edits

Use `link.geometry(visual=True)` or `link.geometry(visual=False)` for internal read-only queries.
The iterable preserves the link's shape order. Read it again after a link refresh. Mesh triangulation,
volume queries and container tests share the same implementation as the public mesh interface.

Use `link.visual_meshes` or `link.collision_meshes` to obtain editable public objects. The first access
publishes one group and preserves its dictionary and object identities on subsequent accesses.
Public handles created before link initialization receive their normal initialization callback.
For an initialized link, an editable handle adopts the imported scale, runs its usual initialization
and measures its serialized state without authoring the pose again. Refreshing a link starts a new generation, even on an initialized link.
Reacquire geometry after a refresh, removal or stage replacement. On the native path, a link shares
one weak stage reference across the shapes from a single import. Refreshing or removing the link
invalidates that reference. Removing one shape only releases that shape's reference. Discard old public
handles too, even if a replacement object has the same path.

### Collision data

During stopped imports, a closed triangle mesh can share immutable geometry within a physics context.
The cache compares point and face bytes in USD order. Volume queries retain the processed Trimesh
topology separately. Edited data, unsupported shapes, live imports and capacity limits fall back to
the normal calculation. Each object keeps its own tensors for user edits. Creating a new physics
context starts with an empty pool.

## Object states and visual particles

The headless importer still authors the stage used for physics rebuilds. Steam and fire anchors use
the same transform edits as scene roots. Toggle sensors read the current marker scale and extent
before the editable `marker` or `visual_markers` properties are requested. Color changes still update
the authored attributes, including material bindings.

Visual particle groups preserve the saved insertion order. During restore the system can operate on
the underlying mesh data. Reading `particles` publishes existing handles into the same dictionary,
updates group references and keeps subsequent additions editable. Calling `add_particle` directly
always returns an editable particle. Use `particle_aabb_extent` for a size query so it reflects any
edits to the template without forcing publication.

The public getters work on both bindings. `get_property(name)` now returns the USD value it
reads. `get_xy_orientation()` uses the projected forward axis to compute yaw. The previous
implementations discarded the property value and called a missing rotation helper, respectively.
See `tests/test_newton_stage_access.py` for the corresponding checks.

## Saved records and optional features

User requests for editable handles and explicit reconstruction of saved low-level objects can still
create USD handles. `omnigibson.usd.records` maps each historical module and class name to its
implementation, and saves the historical names on the next write. A normal native import skips
the compatibility classes in `omnigibson.usd.legacy` and `omnigibson.usd.legacy_base`.

A headless camera retains its pose, intrinsics and serialized state. Capturing images requires a
renderer. The lidar implementation still calls Kit.
The native path also uses USD for import, edits, model rebuilds and some geometry queries.
World transforms can still involve a transfer from the current physics buffer to the host.

### Per-link physics materials

`link_physics_materials` maps a link name to any combination of `static_friction`,
`dynamic_friction` and `restitution`. Kit keeps the Isaac Sim material class. Without Kit,
the existing USD material implementation also used by particle systems authors the same physics
attributes. Unspecified values retain their authored value or schema default. All collision
meshes on a link share its material. Reading a public mesh returns the existing binding.

The constructor dictionary is part of the scene archive. Keep runtime material handles separate
from that dictionary. When modifying the material directly, group its setters in a single
`with og.sim.editing_usd():` block. Do not nest edit blocks or step the simulator inside one.
The backend controls when a change to USD reaches the live physics model.

## Regression checks

Run the CPU checks from the OmniGibson directory with the Newton dependencies active.
Each binding needs its own interpreter.

```bash
for native in 0 1; do
  OMNIGIBSON_HEADLESS=1 OMNIGIBSON_DEVICE=cpu OMNIGIBSON_PHYSICS_BACKEND=newton \
    OMNIGIBSON_RENDER_BACKEND=none OMNIGIBSON_NEWTON_NATIVE_ASSETS="$native" \
    python -m pytest -q tests/test_newton_*.py tests/test_deferred_geom.py tests/test_geom_extent.py \
    tests/test_kit_asset_edits.py::test_physx_scene_view_considers_children_of_kinematic_roots \
    tests/test_controllers.py::test_unbounded_commands_use_controller_device || exit 1
done
```

The native import test runs in a fresh interpreter.
It rejects imports of the entire `omnigibson.prims` package, the concrete classes in `usd.legacy`,
`usd.legacy_base`, `usd.handles` and `usd.material`, and the PhysX particle instancer.
The guard stays active during link binding, mesh refresh, removal and cache teardown.
The CPU fixture exercises the binding on an in-memory USD stage and skips the physics setup callback.
The compatibility and saved-record cases run in separate interpreters with the legacy implementations available.
The geometry tests compare the authored USD layer, geometry bytes and serialization before and after public access. In addition, compare real loaded models and
deterministic action replays on the same device before enabling changes by default. Check joint and shape
order, contact order, state arrays, controls, observations, rewards and termination flags.
Exercise removal, re-addition, state restoration and toggle sensors on a CUDA device as well.

```bash
OMNIGIBSON_HEADLESS=1 OMNIGIBSON_PHYSICS_BACKEND=newton OMNIGIBSON_RENDER_BACKEND=none \
  OMNIGIBSON_NEWTON_NATIVE_ASSETS=1 \
  python -m pytest -q tests/test_object_removal.py tests/test_dump_load_states.py
```

For a stronger isolation check, use a disposable copy of the source without `omnigibson/prims`,
`omnigibson/usd/{handles,legacy,legacy_base,material}.py` and
`omnigibson/physics_backends/physx_particles.py`. Run the native workloads in that copy with
the import guard active before importing OmniGibson. Use a complete source tree for tests that
request editable handles or reconstruct historical classes.

Compare raw model arrays at every rebuild. Resolve device pointers to geometry and alias groups.
For the broad phase, compare the active shape-to-leaf mapping and world transforms. Retain the
original arrays for diagnostics. Never sort reported contacts or renumber bodies to force a match.
In default mode, record the actions as well as the state. Scripted commands derived from an
initial pose can change after a nondeterministic reset. Replay a common command sequence to
measure state drift separately from differences in the commands.
