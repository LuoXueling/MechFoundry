# C4a: filled lattice for the selector surface

Stage C4a of `docs/implementation-stages.md`. `NitscheNeoHookean._get_or_build_mc_surface_physical`
now builds its marching-cubes surface, and the selectors' SDF grid, from the filled lattice of
`src/warp_wrapper/core/octree_surface.py`. The old fill is deleted. This was a bug fix, so it replaces
the old code without an option.

## The rule

One value per point of the finest lattice of the node bounding box:

- a mesh node keeps its SDF value;
- any other point takes the trilinear value of the finest leaf that touches it, from that leaf's
  8 corner values. The lerps are nested, so two leaves that share a face give the same value on
  it, bit for bit;
- a point in no leaf (trimmed or clipped away) takes "outside" = 10³ × the bounding-box span. The
  old value was 1 × the span;
- one layer of "outside" pads the lattice on all six sides.

With these values, `wp.MarchingCubes` gives a closed surface:

- one predicate, `v >= 0`, sets both the cell case and the edge vertices, so an exact 0 counts as
  outside everywhere;
- vertices are indexed by lattice edge, and zero-area triangles are kept;
- the pad keeps the surface away from the lattice edge.

The large outside value puts the cap that the pad adds on the clip plane, within 10⁻³ of a cell.
Only signs and those cap vertices read the value. The selectors' ray marcher stops at the first
sign change, and its "no hit" value is 10³⁰.

The selectors' grid is the padded lattice: `origin = lo − h` and shape `npa + 2`. The solver logs
the hole check on each build: components, boundary and non-manifold edges, and the coarse leaves
that the surface crosses. Any boundary edge raises a warning.

## Who sees a change

The changed fill runs only where the base-class routine runs. That is `NitscheNeoHookean`,
`ShapeOpt`, and `ShapeOptTrimmed` without remeshing, whenever a `SurfaceSelector` arrives
unresolved.

- **Workflow (`run_forward`):** no change. It uses `ShapeOptTrimmed` with remeshing, whose
  override builds the surface from the background grid. Saved `segments.npz` ids resolve on the
  source surface.
- **Examples and C0 goldens:** no change.
  - `bunny_nitsche` and `ov_bunny_solve` resolve their selectors on the source bunny before they
    pass them in.
  - The other `NitscheNeoHookean` users pass lambdas.
  - The shape-optimization examples use `ShapeOptTrimmed` with remeshing.
- **Direct API use with unresolved selectors:** the surface and the selector grid change as listed
  in the change report.

## Correction: Neumann rescale of plain predicates (goldens change)

`_neumann_region_area` measures a **plain predicate** Neumann region (a lambda) on this same solver
surface: it takes the faces whose centroids the predicate accepts. So the C0 goldens built on
Probe B's cases, which load `lambda: z > a_hi` or `x > a_hi`, see the change through the load
factor. They are `fwd_sphere_d7` (f32 and f64) and `fwd_beam_d7`. The earlier "no golden change"
was wrong for them.

On the old surface the predicate also claimed faces of false inner shells: 532 of 2 492 faces on
the depth-7 sphere and 3 428 of 8 408 on the depth-7 beam. The table gives the loaded area of
the region (CPU reproduction; the sphere matches the solver log to 6 digits):

| case | old area | new area | load change |
|---|---|---|---|
| sphere d7 | 0.175198 | 0.175031 | −0.095 % (factor 0.9600 → 0.9591) |
| beam d7 | 0.191944 | 0.191579 | −0.19 % |
| bunny d7 | 0.0112889 | 0.0112889 | 0 |

The new areas are the correct ones under the rule: no false-shell faces are left.

`fwd_sphere_d7` in f32 then stalls at a relative residual of 1.09–1.27·10⁻³ against a tolerance of
10⁻³, where the old run stopped at 9.77·10⁻⁴.

- The f32 residual floor of this case is about 8.4–10·10⁻⁸ absolute. That is 1.0–1.2·10⁻³ of
  R₀ = 8.6·10⁻⁵ (Probe D's f32 floor).
- The old run passed by about 2 %. The 0.1 % load change, together with the floor's own scatter,
  is enough to move it to the wrong side.
- C4a has no code defect here. The golden's tolerance sits on the f32 floor.

Recommendation: re-baseline `fwd_sphere_d7`, `fwd_sphere_d7_f64` and `fwd_beam_d7` with this
justification (a load change of −0.095 % and −0.19 %). For the f32 sphere case, give the golden a
tolerance above its floor, for example `relative_tol` 2·10⁻³ or an `absolute_tol` of about 1·10⁻⁷.

## Change report

Run `change_report.py`, GPU-gated. The results and the tables are in `results/`.

The cases are trimmed as `trim_exterior` does with eps = h/2, at depths 6, 7 and 8 (one GPU, warp
1.17):

- sphere and bunny, through today's trimesh extractor;
- the analytic torus;
- the trimesh beam;
- the bunny clipped at z = 0.1·half.

`results/c4a_change_report.md` has every row. In summary:

- **Surface.** Every case is watertight: 0 boundary and 0 non-manifold edges. Euler characteristics
  are 2 for the sphere, bunny and beam, and 0 for the torus.
  - Each case has 1 component, apart from the input sign errors listed below: beam depths 7 and 8
    have 3, and bunny depth 8 has 2.
  - The old surface had 382–54 419 components (false inner shells). It had about 2–3× the faces
    and twice the area: bunny depth 7 has 227 788 → 82 720 faces and area 4.65 → 2.32.
  - The clipped bunny was open before (270 / 2 056 / 5 002 boundary edges) and is now closed.
- **Selector grid.** 41–90 % of the lattice points change value (every non-node point inside a
  leaf). 7–65 % flip sign, all of them from false "outside" to inside. On the uniform, all-finest mesh the
  unpadded grid and the surface are identical to today's (test).
- **Selections.** These are measured on the solver's own surface, which no example or workflow run
  uses (see above).
  - **Lowest and highest 5 % by height:** these select by the centroid range. Their loaded area is
    unchanged within 0.5 %.
  - **Interior nodes:** the old selections also took interior nodes next to false shells (up to
    19 489 nodes at bunny depth 8). These are gone.
  - **Boxes inside the body:** these no longer select anything (sphere, beam) or select only true
    surface.
  - **`ConnectedComponentSelector(component_index=1)`:** this picked a false shell, and now picks
    nothing or an input pocket.
  - **Shape-diameter segments seeded at the top:** these change a lot, because the old rays stopped
    at false "outside" pockets.
  - **Clipped bunny:** the "highest 5 %" now selects the cap on the clip plane, with loaded area
    0.04 → 0.27. That is the body's real top face.
- **Thin features.** On bunny depth 7, Probe C's count is reproduced: 128 leaves whose true SDF
  crosses while their corners agree in sign.
  - 127 of them are finest leaves. The finest lattice cannot see those, with or without C4a.
  - 1 is coarse, and the filled lattice still crosses it, through a hanging node.
  - On every case, coarse leaves lost: 0.
  - The coarse leaves that the filled lattice crosses number 0–23 per case. Almost all have mixed
    corner signs: leaves that the extractor did not refine.
- **Time** (fill + MC + hole check, once per selector resolution): 7–99 ms against 1–12 ms before.
  Depth 8 bunny takes 99 ms. Most of the added time is the hole check (SciPy components on the
  CPU) and the coarse-crossing pass.
- **Workflow and selector tests** (GPU):
  - `test_bc_surface_selectors.py` and `test_bc_surface_segmentation.py`: 56 passed.
  - The `test_nitsche.py` selector and Neumann-area tests: 3 passed.
  - `test_fem_workflow.py -k "selector or segment or bc_"`: 20 passed, and 1 failed with
    `test_preview_segment_selector_reuses_saved_face_labels`. That test builds a CPU surface for a
    CUDA-only selector, and it fails the same way on the base commit.
- **Fixed with this stage.** `ShapeDiameterSegmentSelector` raised "no segment satisfies
  max_segment_area_fraction" on the closed torus at depth 6. The surface segments into one
  segment, and the comparison of two float sums dropped it at the default fraction of 1. At
  fraction 1 every segment is now eligible.
- **Old surface at depth 8.** Shape-diameter segmentation ran out of GPU memory on the old bunny
  surface (1.05 M faces) and runs on the new one (331 k faces).

## Migration of saved segment ids

`migrate_segment_ids.py`:

- `scan <session dir>` lists the selector specs whose meaning depends on how the solver's surface
  is numbered:
  - `shape_diameter_segment` with `segment_ids`;
  - `connected_component` with `component_index > 0`.

  It says whether each one needs migration. For workflow sessions the answer is always no.
- `map --octree mesh.npz --segment-ids …` is for a script that saved shape-diameter segment ids
  against the old surface of a direct `NitscheNeoHookean` run. It works in four steps:
  1. it segments both the old and the new surface (the old fill is kept frozen in
     `change_report.py`);
  2. it matches each old face to the nearest new face centroid;
  3. it maps each old id to the new id that it overlaps most by area;
  4. it lists for review any id whose best overlap is below 0.6, whose faces lie mostly on
     removed inner shells, or that shares a new id with another old id.

  With `--bc-json` it rewrites the ids that matched clearly.
- A `ConnectedComponentSelector(component_index=k > 0)` used to count spurious inner shells as
  components. Its index has to be re-chosen by hand, and `scan` flags it.

## Defects in the extractor input that this check found (not C4a)

The hole check reproduces input sign errors faithfully, as small closed pockets.

- **Beam (trimesh SDF, depth 7):** two nodes on the medial axis, (±0.0625, 0, 0), have SDF
  +0.21875 inside the box. The cause is Warp's sign-by-normal query at points equidistant from
  four faces. The result is two pockets. This beam is the C0 golden `fwd_beam_d7`.
- **Bunny (trimesh SDF, depth 8):** one node stores +0.0146 where the SDF is −0.0145. The
  geometric function gives the right sign at that point, so the flip happens inside the
  hierarchical extraction. The result is one pocket one cell across.
- **Torus in the C1a/Probe-A helpers (`trimesh.creation.torus` + `make_trimesh_geometric_func`):**
  the sign test point is near the centroid, which lies in the hole. The whole SDF comes out
  negated, and the "body" is the complement. The tests use the analytic torus instead.
