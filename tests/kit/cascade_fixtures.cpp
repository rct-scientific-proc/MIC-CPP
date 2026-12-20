// The detection cascade's fixtures (group "cascade"; cascade.md is the
// specification): GeoLabeller projects for mic detect-train, detect-mine and
// detect to read, and what each step must make of them and of made-up
// inputs, worked out by kit/oracle_cascade.h. Nothing of mic's is used; the
// arrays are written through kit/h5w.h, the images through libtiff. The group
// empties its folder and writes it again in under a second.
//
// ---- the files, under <fixtures>/cascade/ ----------------------------------------------
//
//   learn/learn.geolabel  GeoLabeller 5.3, absolute paths, the scenes listed in a shuffled
//                         order. 12 RGB uint8 scenes, learn/imagery/scene_NN.tif (plain
//                         TIFFs): 4 each at 0.4, 0.5 and 0.6 m a pixel (an affine in UTM
//                         326xx, and a geodesic size a little larger, as a real ground is),
//                         100-136 m by 96-130 m of textured ground (grass and soil, dark
//                         bushes). On each, 9 labelled objects, 3 of each class, 6 m across:
//                         "disc" a red disc, "square" a blue square, "cross" a yellow cross
//                         (turned at random); and 4 unlabelled decoys, 6 m across: 2 of a
//                         class's form in light grey, 2 hollow rings in a class's colour.
//                         Shapes at least 13 m apart and 5 m from the edges. Two decoys carry
//                         a label mic must leave out: "review": "rejected" (scene_02), class
//                         "boulder" (scene_05). One label in five or so has "review":
//                         "accepted" (kept). Designed for --metres 12 --pixels 24 (2 px a
//                         metre: objects 12 px, scenes 200-270 px after resampling) and
//                         --tile 128; the default --object-metres (6) gives D = 3 cells and
//                         so r = 0, a single hot cell (--object-metres 8 gives r = 1).
//   learn/truth.json      every shape: image (file name), x, y (GeoLabeller pixels), class
//                         ("decoy" for a decoy), form, decoy, labelled, side_m, and
//                         left_out_label on the two decoys above.
//   edge/edge.geolabel    20 small images for the reading rules, all of three bands so that
//                         mic can take the project whole (with --gsd and --images):
//                         plain - as named; labels at every corner and edge, rejected,
//                           classes "boulder" and "Disc" (unknown), reviews "accepted",
//                           "Rejected" and null (kept), one both rejected and unknown; a
//                           geodesic size and a disagreeing affine;
//                         relative - "imagery/relative.tif", under the project folder;
//                         byname - an absolute path into a folder that is gone, and
//                           byname_relative - "old/byname_relative.tif": both found by name
//                           in edge/;
//                         elsewhere, second - absolute paths into cascade/gone/, found in
//                           edge_extra/ and edge_extra2/ (which also holds an elsewhere.tif
//                           of another size, that must not be taken: edge_extra comes first);
//                         nosize, zerosize - no original size (missing; 0): labels in pixels;
//                         utm ("caf<e acute>_utm.tif", 32633), utm_south (32760, a < 0 and
//                           e > 0), utm_first (32601) - ground from the affine alone;
//                         noground, webmerc (3857), ups (32661), zone_gap (32700) - no
//                           ground size: --gsd;
//                         aniso (0.5 m across, 0.6 m down); u16 and f32 (to be stretched);
//                         resized (GeoLabeller's original twice the file); tiny (8 x 6).
//   edge/imagery/, edge/byname*.tif, edge_extra/, edge_extra2/: their files.
//   refuse/missing.geolabel  an image found nowhere; refuse/bands.geolabel 3 bands and 1.
//   sets/sets.geolabel    GeoLabeller 5.4: the learn project's scenes (the same files, by
//                         their absolute paths), each in a group of its own, and a
//                         group_splits that gives 5 scenes to train (a group's own entry;
//                         the group above, one and three levels up; a path written with
//                         slashes at its ends; an entry that is no word, "training"), 2 to
//                         validate (an entry under train's), 2 to test (an entry under a
//                         "none"; an entry that is a number, passed over for the group
//                         above) and 3 to no set ("none"; "surveyor", which only begins as
//                         "survey" does; no "group" at all).
//   sets/rules.geolabel   35 images that are nowhere, with no labels, one for each turn of
//                         the rule: entries that say nothing ("Train", null, a list), paths
//                         with slashes at their ends and an empty name in the middle, in an
//                         entry and in an image's group, "" given a set, "none" with and
//                         without a set above it, names in UTF-8, "group": null.
//   cascade_cases.json    the answers (below); cascade_cases.h5 their arrays.
//
// ---- cascade_cases.json -----------------------------------------------------------------
//
// Paths are relative to the fixtures directory, with "/". Positions are GeoLabeller's.
//
//   projects.learn, projects.edge:
//     file, classes, bands, needs_gsd, gsd (the --gsd the answers assume), images_folders
//     (the --images to give, in order), pairs or design (the --metres, --pixels answered for),
//     images[] in project order: index, name, path (as named), file (where it resolves),
//       found ("as named", "under the project folder", "by name in the project folder",
//       "by name in images folder <i>"), width, height, bands, dtype, labels_as
//       ("fractions" | "pixels"), labels[] {x, y, class, label (its index in labels[])},
//       rejected, unknown_class, ground {source ("geodesic" | "affine" | null),
//       metres_per_pixel [x, y] | null, needs_gsd, why, with_gsd [x, y]}, resampled[]
//       {metres, pixels, width, height, width_exact, height_exact, tie},
//     splits[] {split [T, V, S], seed, expected (each image's split, project order), counts},
//     learn also: truth, design, objects.
//   refusals[]: {file, why, names}: projects mic must refuse, naming `names`.
//   sets.scenes, sets.rules: file, group_splits (as written), unread (the groups whose
//     entry says nothing, in byte order), images[] in project order: index, path, group
//     (null when the entry has none or null; rules also has_group), set ("train" |
//     "validate" | "test" | "none"); scenes also name, labels (the ones kept), counts
//     {train, validate, test, none: {images, labels}}, and dealt[]: as a project's
//     splits[], for when group_splits is not followed.
//   stretch[]: {image (edge index), file, dtype, h5, lo[3], hi[3]}; h5 <h5>/values (H, W, 3)
//     float64 (the file's values, NaN kept) and <h5>/expected (H, W, 3) uint8.
//   splits[]: {n, split, seed, paths (project order), byte_order, shuffled (indices),
//     expected, counts}; invalid_splits: --split values mic must refuse.
//   radius: by_cells[] {cells_across, r1, r2, r3, radius, sigma} for D = 1..40;
//     by_size[] {object_metres, metres, pixels, cells_across, radius}.
//   chips[]: {h5, width, height, bands, pixels, positions [[x', y']...]}; h5 chips/NN/image
//     (H', W', C) uint8, positions (N, 2) float64, expected (N, P, P, C) uint8.
//   targets[]: {h5, about, tile, classes, cells_across, radius, sigma, grid [h, w], points
//     [[x, y, class]...] (tile pixels), counted, per_point[] {cell [j, i], in_grid, offset
//     [ox, oy], offset_kept}}; h5 targets/NN/points (N, 3) float64, heat (K, h, w) float32,
//     offset (2, h, w) float32 (x then y; 0 where no point), mask (h, w) uint8.
//   proposals[]: {h5, about, classes, grid [h, w], floor, max_proposals, image [W, H],
//     resampled [W', H'], expected[] in order {col, row, class, score, resampled_x,
//     resampled_y, x, y, in_image}, thinning[] {metres_per_pixel [x, y], radius, max_count,
//     peaks (every peak, uncut), expected[] in order {col, row, class, score, resampled_x,
//     resampled_y, x, y}}}; h5 proposals/NN/heat (K, h, w), offset (2, h, w) float32.
//   matching[]: {about, match_metres, images[] {metres_per_pixel, proposals [[x, y, score]...]
//     (cell order), objects [[x, y, class]...] (project order), found (per proposal: the
//     object's index or -1)}, objects, curve[] (one per distinct score, highest first)
//     {threshold, proposals, found, recall, false_alarms_per_image, average_precision},
//     recall_targets[] {recall_target, threshold | null}, mining[] {threshold,
//     max_negatives, object_metres, hard_negative, rows[] {image, x, y, label, gt, score |
//     null, kind, proposal, object}}}.
//
// ---- where cascade.md leaves room: the choices made here --------------------------------
//
//   - Paths: a relative path is looked for under the project's folder, not the working
//     directory (the answer must not depend on where a test runs); "the same path relative
//     to the project's folder" can only apply to a relative path. Of several --images
//     folders the first that has the file wins. A project whose image is found nowhere is
//     refused, naming it.
//   - Labels: "review" is compared exactly ("Rejected" and null keep a label); class names
//     exactly ("Disc" is unknown). A label both rejected and of an unknown class counts as
//     rejected. The original size is known only when both original_width and
//     original_height are present and non-zero. A fraction is of the size mic reads.
//   - Ground: the geodesic size is used when both geodesic_width_m and geodesic_height_m are
//     present. Resampled sizes are round_half_even(W * metres_x * P / M) left to right in
//     double, metres_x = geodesic_width_m / W; no case lies within 1e-9 of a half but
//     exact halves (marked "tie").
//   - Sets by group: the reader of GeoLabeller's ICD (3.13), line for line, and each
//     image's set also written down by hand in the kit: the two must agree. Where the ICD
//     is silent: a "group" that is not text is no group; an entry's path is never
//     normalised (so "t/" and "/u" are entries for no group).
//   - Splits: shares are whole numbers here; n * V / (T + V + S) is rounded exactly (which
//     is what double arithmetic gives for these). Paths in byte order, equal ones in project
//     order; shuffled as util::Rng::shuffle draws. n = 0 is not a case (the rules would loop).
//   - Stretch: numpy's linear percentile with its lerp (from the upper value when the
//     fraction is a half or more); float values are multiples of 1/16 so that b - a is
//     the same in float32 as in double; 255.0 * (v - lo) / (hi - lo) left to right.
//   - Targets: a point whose cell is outside the grid is left out (no Gaussian, not
//     counted); in one cell both Gaussians are drawn, both count, the first keeps the
//     offset. (float)exp(-(dx*dx + dy*dy) / (2*s*s)) in double. Offsets are x / 4 - j in
//     double, stored as float32.
//   - Proposals: neighbours beyond the grid are ignored; a peak in the zero padding is kept
//     by the decoding and marked in_image false; thinning drops it. x = x' * W / W' left
//     to right. The floors are exact in float32 or no score sits at the float below them.
//     Thinning measures as matching does, the radius included in "near"; no distance lies
//     within 1e-9 of the radius unless exactly at it.
//   - Matching: within the reach is inclusive (distance <= R), the distance on the ground
//     (dx * metres_x, dy * metres_y), sqrt in double; equal distances to the first object
//     in project order; equal scores in list (cell) order. No distance lies within 1e-9 of
//     the reach unless exactly at it. Average precision as cascade.md now has it: the
//     precision at each finding proposal's score (equal scores one rank), summed, over all
//     objects. A threshold never reached is null.
//   - Mining rows (in cascade.md's order): image by image, proposals at or above the
//     threshold from the highest score down - found, or a mistake while fewer than
//     max_negatives and not within object_metres of an object (inclusive) - then missed
//     objects in project order.
#include "kit/cascade_projects.h"
#include "kit/h5w.h"
#include "kit/kit.h"

#include <format>
#include <string>

namespace mic::kit {

std::string write_cascade_fixtures(const fs::path& out, std::uint64_t seed) {
  // The folder is the group's alone: written afresh, so that no file of an
  // older design is left in it when the group is written by itself.
  const fs::path folder = out / "cascade";
  fs::remove_all(folder);
  fs::create_directories(folder);
  const h5w::File h5 = h5w::create(to_utf8(folder / "cascade_cases.h5"));
  Json cases = cascade::write_projects(out, h5.get(), seed);
  cases.update(cascade::write_cases(h5.get(), seed));
  write_json(folder / "cascade_cases.json", cases, 1);
  const Json& projects = cases.at("projects");
  return std::format("{} learn scenes, {} edge images, {} group rules, {} split, {} chip, {} "
                     "target, {} proposal and {} matching cases",
                     projects.at("learn").at("images").size(),
                     projects.at("edge").at("images").size(),
                     cases.at("sets").at("rules").at("images").size(), cases.at("splits").size(),
                     cases.at("chips").size(), cases.at("targets").size(),
                     cases.at("proposals").size(), cases.at("matching").size());
}

}  // namespace mic::kit
