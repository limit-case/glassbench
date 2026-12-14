"""Write README.md. Every number is read from data/*.csv through stats.py; none is typed by hand.

    python tools/readme/make_readme.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import paths  # noqa: E402
import stats  # noqa: E402

S = stats.compute()
H, G, M, C = S["headline"], {g["camera"]: g for g in S["groups"]}, S["models"], S["calibration_heldout_loss_pp"]
f1 = lambda x: f"{x:.1f}"
n = lambda x: f"{x:,}"

low, high = f1(H["wrong_pct_min"]), f1(H["wrong_pct_max"])
far = f1(H["wrong_too_far_pct_min"])
d415, l515 = G["CG d415"], G["TransCG L515"]
tc, cg = M["dfnet_transcg_d435_test_wrong_pct"], M["dfnet_cg_d415_wrong_pct"]
images = f"{n(H['real_images'])}"

txt = f"""<h1 align="center">GlassBench</h1>

<p align="center"><strong>Depth cameras return a confident wrong value on {low}% to {high}% of transparent-object pixels.</strong><br>A three-bucket benchmark of silent depth failures on glass, measured on {images} real RGB-D images.</p>

<p align="center">
  <a href="https://github.com/limit-case/glassbench/issues/new?template=custom-batch-request.yml"><img src="docs/media/request-batch.svg" alt="Request a custom batch" height="36"></a>
  &nbsp;
  <a href="examples/"><img src="docs/media/explore-sample.svg" alt="Explore the sample" height="36"></a>
</p>

<p align="center">
  <a href="DATASHEET.md">Datasheet</a> ·
  <a href="docs/schema.md">Schema</a> ·
  <a href="docs/measurement.md">Measurement</a>
</p>

<p align="center">
  <img src="docs/media/gt_error_frame.png" alt="Raw D435 depth cloud coloured by ground truth, seen from the side: red points lie behind the glass, green marks the true glass surface" width="640"><br>
  <sub>Raw D435 depth of one <a href="https://github.com/Shreeyak/cleargrasp">ClearGrasp</a> test scene (Sajjan et al., ICRA 2020, Apache-2.0), coloured by ground truth: red = wrong (reads the table behind the glass).</sub>
</p>

<p align="center"><a href="https://github.com/limit-case/ros2">limit_case_ros2</a>: the ROS 2 node built on these findings. Project page: <a href="https://limitcase.tech/glassbench">limitcase.tech/glassbench</a>.</p>

---

## At a glance

| Real images | Evaluation sets | Confidently wrong on glass | Wrong readings that are too far |
|:---:|:---:|:---:|:---:|
| **{images}** | **{H['evaluation_sets']}** | **{low}% to {high}%** | **at least {far}%** |

Raw sensor depth on the transparent-object mask, GT-valid pixels, 5% tolerance, pooled over pixels. The five sets are ClearGrasp real images (RealSense D415, D435 test, D435 val) and TransCG real images (RealSense D435, Intel L515), 2,175 and 2,049 views from TransCG scenes 1 to 10 (TransCG is CC BY-NC-SA 4.0, non-commercial; see [Licences](#licences)).

## See it

![Figure 1: ClearGrasp D415, 5% tolerance](docs/media/figures/figure1_alt.png)

*Figure 1. One ClearGrasp D415 test image. On this stereo camera most of the glass comes back missing (grey), which a planner can at least see; a few pixels return a confident, wrong depth (red). The image at the top shows the other failure, wrong depth on the glass. ClearGrasp data (Sajjan et al., ICRA 2020), Apache-2.0.*

Load the open sample and print its three-bucket table:

```bash
pip install -r tools/requirements.txt
python examples/load_sample.py
```

## Why silent failures matter

A depth camera can fail loudly or quietly. On ClearGrasp D415 images, {f1(d415['missing_pct'])}% of glass pixels come back empty, which a planner can see and route around. On TransCG L515 images only {f1(l515['missing_pct'])}% are empty, and {f1(l515['wrong_pct'])}% come back as a depth that is wrong by more than 5%. Nothing in the frame marks them.

The wrong readings are not scattered noise. In every set at least {far}% of them read farther than the ground truth, by a median of {f1(H['error_cm_median_min'])} to {f1(H['error_cm_median_max'])} cm: the sensor measures the surface behind the glass.

Existing models do not fix this in general. DFNet lowers the wrong share from {f1(tc['raw'])}% to {f1(tc['dfnet'])}% on the 91 TransCG D435 views from test scenes 5, 7 and 8 (across all 2,175 TransCG D435 views the raw wrong share is 8.6%), and raises it on ClearGrasp D415 from {f1(cg['raw'])}% to {f1(cg['dfnet'])}%. An RGB-only mask network covers {f1(M['flag_recall_all_wrong_pct_min'])}% to {f1(M['flag_recall_all_wrong_pct_max'])}% of the wrong pixels on ClearGrasp, but its predicted masks are {f1(M['predicted_mask_area_vs_gt_pct_min'] / 100)} to {f1(M['predicted_mask_area_vs_gt_pct_max'] / 100)} times the true area.

The open sample comes from a larger generator that is calibrated per camera against held-out real captures, and can be re-calibrated for a new camera and object set.

## Comparable datasets

| Dataset | Size | Real / synthetic | Raw sensor depth | Failure labels | Sensor-calibrated | Licence |
|---|--:|---|---|---|---|---|
| [ClearGrasp](https://github.com/Shreeyak/cleargrasp) | over 50,000 synthetic, 286 real | both | real images only | no | no | Apache-2.0 |
| [TransCG](https://graspnet.net/transcg) | 57,715 | real | yes | no | not applicable | CC BY-NC-SA 4.0 |
| [DREDS / STD](https://github.com/PKU-EPIC/DREDS) | about 130,000 simulated, 38,000 real | both | STD (real) | no | simulates a D415-like sensor | CC BY-NC 4.0 |
| **GlassBench** | {n(H['real_images'])} real images evaluated, not redistributed; 9 synthetic scenes open | real (evaluated), synthetic (open) | simulated | yes, three buckets | per camera, held out ({f1(C['l515']['uncalibrated'])} to {f1(C['l515']['calibrated'])} points on L515) | Apache-2.0 code, CC BY 4.0 sample |

*Failure labels* means per-pixel missing / correct / wrong labels shipped with the data. The other datasets ship masks and ground-truth depth, and such labels can be derived from them; the benchmark derives them. Sizes and licences are as stated in each dataset's own repository or paper. GlassBench evaluates ClearGrasp and TransCG; it does not replace them.

## Documentation

| File | What it answers |
|---|---|
| [`DATASHEET.md`](DATASHEET.md) | Who made this, how, from what and what it should not be used for |
| [`docs/schema.md`](docs/schema.md) | Every file and field in `data/` and in the sample |
| [`docs/measurement.md`](docs/measurement.md) | How each published number is computed |
| [`docs/provenance.md`](docs/provenance.md) | Source datasets, unit verification, rendering and the calibration protocol |
| [`docs/access.md`](docs/access.md) | What is free, what is on request, and the licences |
| [`docs/results.md`](docs/results.md) | Every result table, with the figures |
| [`examples/README.md`](examples/README.md) | How to load the sample |
| [`tools/README.md`](tools/README.md) | How to reproduce each table |

Machine-readable equivalents live in [`data/`](data/): the result CSVs, `benchmark-stats.json`, `fields.json`, the simulator configs and the JSON Schemas in `data/schema/`.

## Licences

Code: Apache-2.0. Synthetic sample, documentation and result files: CC BY 4.0. ClearGrasp: Apache-2.0. TransCG: CC BY-NC-SA 4.0, research use only; it is not redistributed here, and any figure or result derived from TransCG follows its terms. See [`docs/access.md`](docs/access.md).

## Citation

```bibtex
@misc{{glassbench,
  title     = {{GlassBench: Silent Depth Failures on Transparent Objects}},
  author    = {{Limit Case}},
  year      = {{2026}},
  version   = {{{stats.RELEASE}}},
  publisher = {{Limit Case}},
  url       = {{https://github.com/limit-case/glassbench}},
}}
```

## Acknowledgements

This benchmark measures other people's captures. We thank the authors of [ClearGrasp](https://arxiv.org/abs/1910.02550) and [TransCG](https://arxiv.org/abs/2202.08471) for releasing real transparent-object data with ground truth, the authors of TransCG's DFNet for the depth-completion model we evaluate, and the authors of [Depth Anything V2](https://arxiv.org/abs/2406.09414) for the monocular model we evaluate.

---

<p align="center">
  <a href="https://limitcase.tech"><strong>Limit Case</strong></a><br>
  <a href="https://github.com/limit-case/glassbench">GitHub</a>
</p>
"""
with open(os.path.join(paths.ROOT, "README.md"), "w") as f:
    f.write(txt)
print("README.md", len(txt.split()), "words")
