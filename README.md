# VaultLabz AutoRig Engine 0.7.0 Alpha

Offline humanoid rigging with automatic skeleton fitting, skin weighting, animation controls and optional joint hotspots. Blender runs locally. No cloud service, API keys, model downloads, telemetry or external API calls are required. Python and Blender are not bundled.

## Quick start

1. Extract the entire ZIP to a writable folder. Install Blender 4.3.2 and Python 3.10 or later with Tkinter. Neither program is bundled.
2. On Windows double-click Launch_AutoRig.bat. You can also drop models on the BAT file. On macOS or Linux run python3 autorig.py --gui from the extracted folder.
3. Choose **Add characters** or **Add folder**. A folder adds the supported models directly inside it, except a BLEND file that sits beside another model of the same name. If prompted, select your Blender executable.
4. Click **Export rigs**. The default settings write BLEND, FBX and GLB to separate job folders in output. Change folder and format selections are saved in preferences.json when writable. Source files are left alone.
5. Select a ready row and use **Open in Blender**, **Open folder**, **Report** or **Save ZIP**. Once every row is ready, **Save all as ZIP** collects every character. ZIPs contain the exports only. Keep external textures with the original model when needed.

**Stop** interrupts the active export. **Retry remaining** skips completed characters. **Run again** creates a fresh job for one character. Previous results remain on disk. A Review row gives a suggestion. **Advanced** opens the detailed launcher with the unfinished inputs, Blender and output location. Choose formats and expert options there. Its jobs run independently.

The default workflow retains strict validation. For an existing skinned model, keep its original rig. To create controls on an unrigged character, include BLEND. AutoRig supports upright humanoids. Closely touching limbs, unusual proportions or incomplete geometry can require manual joint placement. Windows launch has not been tested on Windows.

## New in 0.7.0

Auto mode measures edge stretch and compression in the test poses. When peak stretch exceeds 1.6 times rest length, it tries smoothing the strained patches along mesh edges. On lowered-arm profiles the allowed bone groups can extend by one adjacent edge. Each vertex keeps at most four influences. If peak stretch gets worse, a second trial restores original weights near the risky edges and gradually blends into the corrected surface.

The trial must pass the pose checks, improve the overall deformation score and preserve or reduce peak stretch. The worst 99th percentile may rise by at most 1% and the worst collapsed triangle share by at most 0.01 percentage points. Individual poses can still get worse. Open **Report** to compare pose measurements. AutoRig keeps the baseline when neither trial qualifies. Existing animated rigs keep their original weights.

To inspect a newly fitted body, include BLEND and choose **Preview / Export → Inspect skin weights**. Blender opens an untitled copy in Weight Paint mode. Choose a vertex group in Mesh Data Properties to inspect another bone. Red indicates strong influence and blue indicates little or none. Use Save As to keep edits. Existing exports stay unchanged.

## New in 0.6.0

Keep BLEND and GLB enabled. Select a Ready row and choose **Preview / Export**.

- Choose Walk, Run, Crouch or Jump for newly generated controlled rigs. These short in-place motion studies are for checking deformation. For preserved rigs choose Source to play the existing timeline. Blender opens an untitled scene. Use Space to pause, middle mouse to orbit, and the Overlays button to show controls. Close without saving to discard the preview. Running the Blender interface uses extra graphics memory.
- Choose Unity, Unreal or Mixamo for a separate FBX, or Godot for GLB. These optional conversions rename deform bones and vertex groups on newly generated rigs using the original GLB. They do not change the job, the batch ZIP or the BLEND control rig. They do not add missing engine-specific joints or retarget animations. Verify the humanoid mapping inside the destination application. Existing rigs keep their original names.
- In automatic fitting, AutoRig estimates a vertical axis and forward direction from the legs and feet, locates the transition between shoulders and head, and measures hand height, width and depth. It warps one of two lowered-arm templates to those measurements. It can try local joint centering and different orientation hypotheses. Original calibrated placements remain available for matching proportions. Lowered-arm support assumes fairly symmetric limbs and uses one bone per hand.
- The fitter rejects candidates with insufficient containment. If initial lowered-arm weights fail the pose checks, it spreads support across adjacent mesh edges and tries three smoothing depths. Auto mode can retry alternate placements from a clean import. Thresholds stay active. Look in report.json for fitting_trials, repair_history and review_joints when available. A Review result can require manual correction.

## Validation for this build

Linux and Blender 4.3.2. All four supplied models and the finger mannequin exported all three formats with one CPU and a 2 GiB per-process virtual address space limit. The regression suite matched all ten outcomes, including three intentional rejections. Eight additional GLB variations passed full export checks. They were made from the two supplied meshes by changing width/depth, vertical proportions, heading or up axis. A separate numerical test covers 100 synthetic heading cases. These checks do not establish general performance on unrelated characters. Motion tests evaluated 14 clips and checked finite changing vertices. Twelve named conversions passed reimport checks in Blender. Windows and destination game engines were not tested. PERFORMANCE.md records the earlier 0.5.0 benchmark.

## Performance on smaller computers

The default is automatic. Jobs run one at a time. At each launch AutoRig checks available CPU resources and free memory where supported, limits Blender to 1–4 worker threads, and restricts nested numerical libraries to one thread. For a fixed single worker use `--threads 1`. The value 0 restores automatic selection. The job report records the Blender thread setting. These are CPU settings, not a hard limit on Blender memory.

For the lightest export when working inside Blender, select BLEND alone. You can select the other formats later and use **Run again**. Keep strict checks enabled. Leave room for the output files and an additional copy when saving a ZIP. The automated checks cover finite poses. Very large textures, many animation frames, or dense geometry can still exhaust available memory. See PERFORMANCE.md for measurements and scope.

## Input files

AutoRig accepts FBX, GLB, GLTF, OBJ, STL, PLY, USD (`.usd`, `.usda`, `.usdc`, `.usdz`), VRM and BLEND. Sources are only read.

**PLY, USD, VRM and BLEND input is new and has not been run in Blender yet.** Check the size, pose and animation speed of the result.

- **PLY** needs faces; point clouds are rejected. PLY stores no units or up axis.
- **USD** units are converted to metres, and a rigged file keeps its own frame rate. The file is rejected if Blender cannot read these values. Cameras, lights and curves are ignored. A file with a skeleton follows the existing-skeleton route.
- **VRM** is read as GLB, so a rigged VRM follows the same route as a rigged GLB. Expressions, spring bones, toon materials and licence terms are not carried into the exports.
- **BLEND** uses the visible meshes of the active scene and does not run scripts in the file. The scene unit scale is applied. Visible curves, text, metaballs and instances are left out, and the report names them. Apply modifiers and shape keys first. A BLEND file with a skeleton is rejected; export it from Blender as FBX or GLB to keep its rig. When a folder is added, a BLEND file beside another model of the same name is skipped; add it directly to use it.

`tests/test_more_inputs.py` needs only Python. `tests/blender_more_inputs.py` writes and imports a small file of each new type inside Blender; it has not been run yet.

## Rigging and animation support

Use Auto mode and keep BLEND, FBX and GLB selected. Each run creates a new output folder. See report.json for the checks applied. Full Blender diagnostics stay in blender.log.

- Existing single-skeleton FBX inputs retain their original skin and animation. The unchanged FBX copy is verified by comparing SHA-256 hashes against the original before import. The same check is used for skinned GLB copies. The Blender and GLB outputs are conversions. The program checks bone names, skin coverage, animation range and sampled surface positions at up to five times after reopening. It does not add IK controls, refit the skeleton or retarget these clips. Use the original FBX for editing or interchange if custom metadata matters. Single-action clips are the tested scope. Missing external textures must be supplied separately.
- Two additional body profiles target upright, symmetric arms-down meshes facing -Y. These use normalized landmarks tuned to the two supplied silhouettes, surface distances for separating arms from torso, and single hand bones. Use auto or body hand detail. Strict thresholds remain active. For lowered arms the tests bend elbows around the lateral axis, use forward shoulder motion instead of inward adduction and allow hip clearance during torso motion. Other poses can still cause clipping.
- The empty hand-surface case now supplies the contour count. Validation still stops unsafe output. Other body types, additional actions and unsupported poses may require manual work.
- For newly fitted rigs the controls described below live in the BLEND file. For existing rigs use their original pose bones. The supplied character files are separate from the software.

## Animation rig

Body-only rigs have 21 deform bones and 10 non-deforming controls (31 total). Articulated rigs have 51 deform bones and 10 controls (61 total). The native Blender armature includes:

- Root and hips controls.
- Independent two-bone arm and leg IK, without IK stretching.
- Wrist and ankle goal controls with end-rotation matching.
- Elbow and knee pole controls.
- Common hinge-plane bone rolls, lower-limb IK hinge locks and limits based on the bind-pose bend.
- Per-limb IK/FK switch properties on the armature object (`IK_arm_L`, `IK_arm_R`, `IK_leg_L`, `IK_leg_R`; 1 = IK, 0 = direct FK).
- Direct FK rotation of the spine, neck, head, hands, toes and detected digit bones. Deform bones and animation controls are grouped in separate bone collections. Controls do not receive skin weights.
- Native constraints and simple property drivers. These function without Python auto-execution.

### Posing the rig in Blender

Open `character.blend` (or use **Animate last rig** in the launcher). Select the armature and enter Pose Mode if needed. Controls are named `CTRL_root`, `CTRL_hips`, `CTRL_hand_ik.L/R`, `CTRL_foot_ik.L/R`, `CTRL_elbow_pole.L/R` and `CTRL_knee_pole.L/R`. Translate an IK goal to move a limb; translate a pole to redirect its bend. Rotate a goal to orient its hand or foot. Root movement translates the full rig, while hips movement can bend the legs with foot goals fixed.

For FK, set the corresponding switch to 0 and rotate its actual deform bones. To pose-match a switch rather than setting the property directly, use the optional VaultLabz Animation sidebar. The launcher opens this panel with **Animate last rig**. Alternatively install `engine/rig_tools.py` as a local Blender add-on or run it from the Text Editor. Use **Match FK** or **Match IK** for the limb. A match is rejected and reverted if the pose cannot be matched within position and roll tolerances. Raw property toggles do not automatically match a posed frame. Keyframe properties and pose controls using Blender's normal animation tools.

FBX/GLB contain the deform hierarchy only, including bones and vertex weights, not Blender IK constraints, custom widgets or drivers. Use the BLEND output for native controls.

## Optional 3D joint hotspots

Auto is the default; no hotspot placement is required for supported meshes. The marker workflow is an optional override when automatic joint fitting is uncertain.

1. Queue exactly one unrigged character in the launcher.
2. Click **Open 3D marker editor** and choose a local JSON destination.
3. A separate Blender window opens the actual character. Open the **VaultLabz** tab in the 3D View sidebar (N toggles the sidebar).
4. Automatic joint estimates are visible when the body fit succeeds. Each hotspot is an editable Blender empty. If estimates are unavailable, place the missing hotspots using the panel.
5. Select a joint from the dropdown, press **Place on body**, then click a surface in the 3D viewport. The editor takes the midpoint between the first two surface-ray hits, placing a candidate center inside the body. Use orbit/side views and the numeric position fields to refine it. Select an existing hotspot and use G to move it in 3D. Use **Next landmark** for subsequent joints.
6. Click **Save landmarks**. Return to the launcher and run the job with the selected marker file. The engine verifies the marker file belongs to the exact input, validates anatomy and placement, applies the coordinates, solves weights and checks the result.
7. Use **Auto mode** to clear the file and return to unattended placement.

There are 24 body landmarks: pelvis, waist, chest, neck base, head base, head top, and shoulder, elbow, wrist, palm, hip, knee, ankle, ball and toe on each side. The five-digit finger chains are still detected automatically. A complete document can construct the body skeleton without a successful initial proportional fit, subject to marker geometry checks and the existing T/A-pose/input scope. A partial document overrides only supplied landmarks after automatic body fitting succeeds. The editor saves imported-world coordinates, the original file's SHA-256 and the applied orientation matrix. It refuses mismatched input files and invalid coordinates; the hash covers the primary file, not external linked geometry.

Surface midpoint placement is a starting estimate, not a guaranteed internal anatomical joint. The native editor's registration and JSON generation were tested headlessly; interactive viewport clicks, manual dragging and actual Windows display need local testing.

## CLI

```powershell
py -3 autorig.py examples\mannequin_T.glb --output .\output
py -3 autorig.py examples\mannequin_fingers.glb --hands required --collision strict --output .\output
py -3 autorig.py --edit-markers examples\mannequin_T.glb --markers .\my-markers.json
py -3 autorig.py examples\mannequin_T.glb --markers .\my-markers.json --output .\output
py -3 autorig.py C:\Characters --formats blend fbx glb --threads 0 --rig controls
py -3 autorig.py C:\Characters --formats fbx glb --rig deform
py -3 autorig.py C:\Characters --timeout 120
py -3 autorig.py C:\Characters --formats blend fbx --names unreal
```

`--rig controls` is the default. `--rig deform` skips the native control layer, leaving a deform-only armature. Marker files apply to exactly one model. Folder processing is non-recursive and does not change inputs. Every job gets a unique directory. A Blender run that exceeds `--timeout` minutes (default 60, 0 for no limit) is stopped and reported as a failure. The CLI returns nonzero if any input is rejected.

### Engine bone names

`--names` renames the deform bones and vertex groups in the exported FBX and GLB. The choices are `autorig` (default, native names), `mixamo`, `unreal`, `unity`, `vrm` and `godot`. BLEND always keeps the native names because its controls depend on them. `report.json` records the scheme and the name used for each bone in `bone_names`.

- Only names change. No joints are added, and bone axes and rest poses stay the same. The rig has two spine bones and one neck bone, so it is not the Unreal 5 mannequin skeleton. Expect to retarget animations.
- The Mixamo chain normally has `Spine2`; this output stops at `Spine1`, and the shoulders hang from it. Retarget Mixamo clips instead of applying them by bone name.
- A mesh with the same name as an engine bone, such as `Head`, is exported as `Head_mesh`, because Unity can confuse the two. The job prints a note and `report.json` lists it in `renamed_objects`. BLEND keeps the original name.
- `vrm` writes VRM 1.0 bone names into the GLB. It does not make a `.vrm` file, which also needs humanoid metadata.
- `ThumbProximal` is the first thumb joint in Unity but the second in VRM 1.0 and Godot, so the tables differ.
- A model that already has a skeleton keeps its own bone names. The job prints a note and the report shows the scheme as `source`.
- Import into the engines has not been tested. Check the humanoid mapping after importing. The Mixamo and Unreal names come from third-party listings, not from Adobe or Epic documentation.

## Automatic release gate for new skeletons

1. Import and bake transforms, identify the body, normalize supported axis-aligned orientations and sample the surface.
2. Fit body bones, apply optional joint overrides, detect articulated hand branches when available and check bone containment and limb ordering.
3. Align arm and leg hinge-plane rolls. Generate several skinning candidates using geometry, Blender heat binding, local anatomical masks and topology diffusion. Limit each vertex to four normalized influences.
4. Evaluate real Blender deform poses (14 body or 20 articulated variants plus rest), per-digit edge metrics and isolated digit weights. Reject failed candidates or select a valid one. Transfer to nearby separate meshes and retest all bound meshes.
5. Run the selected baseline-relative body-region overlap audit. Strict is the default. It rejects flagged cross-region overlaps; report mode records them without rejecting and off skips the audit.
6. Generate FBX and GLB deform-only interchange files in a staging folder. Build root, hips, goal and pole controls in the Blender armature. Calibrate pole angles against the measured bind pose and solved reach; do not accept a rig with bind-pose movement above the configured tolerance.
7. Test each of the four limbs: two goal translations, pole movement, end rotation and FK switching, plus root translation and anchored-foot hips motion (22 motion/control checks). IK goal tests include actual mesh edge stretch/compression and opposite-limb isolation.
8. Reopen exported files, verify deform hierarchy, normalized weights on all exported vertices, sampled position/weight fidelity and joint positions. Reopen BLEND and repeat control validation. A failure removes staged character exports.

Strict deform validation thresholds remain P99 edge stretch <=2.2x, P01 compression >=0.25x, maximum single-edge stretch <=8x, and fraction of triangles reduced below 8% original area <=2.5%. Containment requires at least 90% sampled bone points inside the body and at least three of five inside per bone. Local digit limits are slightly expanded, and cross-digit weights in detected digit regions must be zero. IK rest checks constrain maximum evaluated vertex displacement to 0.15% of body height, maximum joint displacement to 0.1%, and maximum rotation discrepancy to 3 degrees; reach error must stay within 0.3% of height and limb length change within 0.1%. The control motion tests are finite samples, not continuous animation certification. The report records measured values.

The overlap audit tests selected distinct dominant body regions with Blender BVH triangle overlap queries, filters topology-adjacent triangles, excludes ambiguous interfaces and uses a threshold of at least 12 new overlap pairs or 0.3% of the smaller region. It is not a full self-intersection or clothing collision solver.

Importers split vertices along UV and hard-normal seams. Weights are solved on a temporary surface where vertices at identical positions are joined, then copied to every split vertex, so seams stay closed when posed. The exported mesh keeps its vertices and UVs. A job fails if weights differ across a seam; `seams` in `report.json` records the split vertex count and the largest difference.

## Outputs

- `character.blend`: native Blender control rig and skin weights (or deform-only if chosen).
- `character.fbx` and `character.glb`: deform skeleton and skin weights.
- `report.json`: skeleton, landmark use, containment, pose tests, pole calibration, control validation, overlap audit and round-trip verification.
- `report.html`: offline viewer with fitted skeletal orbit, measured control and pose checks.
- `blender.log`: local process output.

## Scope and limits

This remains an alpha build, not a universal human-rigging guarantee. It uses deterministic geometry and Blender solvers, not a pretrained anatomy model. Use identifiable, near-symmetric upright T-pose or moderate A-pose characters, separate legs and arms, recognizable feet and sufficiently closed surfaces. Auto orientation handles signed 90-degree axis permutations and front-heading correction, not arbitrary slanted or seated poses. Separated visible digits are required for automatic finger articulation. New skeleton fitting does not support shape keys or live modifiers. Existing skinned characters use the preservation path described above. Maximum 300,000 input vertices across meshes. Separate nearby layers can be weighted, but material conversions and cloth interactions are not guaranteed.

The release does not include facial bones, twist chains, corrective shapes, muscle deformation, a full collision solver, or engine-specific retarget mapping. Limb and knuckle placement is heuristic. Check your own production characters before deployment. A PASS indicates the measured checks passed, not that all animation poses or every anatomy are correct. Automatic mode can reject unsuitable inputs; no silent acceptance of failed checks.

## Developer tests and samples

`examples/` contains unrigged synthetic body, A-pose, clothing layer and articulated hand fixtures. The matching generated and adjusted marker files are in `examples/markers/`.

```powershell
py -3 tests\run_regression.py --output .\regression
py -3 tests\run_regression.py --quick --output .\regression
py -3 tests\run_regression.py --only T fingers --output .\regression
blender --background --python-exit-code 1 --python tests\blender_snap.py -- path\to\character.blend
```

Files named `tests/test_*.py` need only Python and NumPy: `py -3 -m unittest discover -s tests`. Files named `tests/blender_*.py` run inside Blender: `blender --background --python-exit-code 1 --python tests\blender_collision.py`.

GitHub Actions runs both kinds on every pull request, rigs the sample characters in Blender 4.3.2 on Linux and one on Windows, and keeps the exported files for 14 days. It also tries newer Blender releases without failing the run.

### Measured 0.3.0 release results

Six positive synthetic integration cases accepted: automatic T-pose, A-pose, separate torso layer, corrected sideways orientation, 51-deform-bone articulated hands, and an adjusted elbow hotspot. Two negative cases were rejected: an out-of-bounds marker and a non-humanoid sphere. The adjusted elbow coordinate matched the saved marker exactly. All 18 interchange/native exports passed reopening checks. Each positive sample passed all 22 motion/control tests before saving and after reopening its controlled BLEND (264 control checks). Eight pose-matching directions (IK-to-FK and FK-to-IK for four limbs) passed on the articulated sample. Eight normalization, contour and marker unit tests passed. The prior controlled BVH collision tests also remain included.

All reported cases are synthetic. See the actual JSON records rather than interpreting these numbers as production-character coverage.
