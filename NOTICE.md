# Third-party terms

The [MIT licence](LICENSE) covers the source code written for this project. It does not cover the
things the project is built on or trained with. Those keep their own terms, listed here.

## Nothing trained is distributed

No model weights and no dataset are in this repository or in any release of it. `models/*.onnx` is
git-ignored; the models are built locally with the documented pipeline
([models/README.md](models/README.md)). That is deliberate: several of the training sources below
(StarLine, Argoverse 2, BDD100K, Lost and Found) do not allow a free redistribution of what is derived from
them.

## Software

| Component | Used for | Licence |
|---|---|---|
| [Ultralytics YOLO11](https://github.com/ultralytics/ultralytics) | Training and ONNX export (`tools/train.py`, `tools/export_onnx.py`); the architecture of the exported models | AGPL-3.0, or an Ultralytics enterprise licence. Weights trained with it are a derivative under the same terms. Anyone who distributes a trained model, or an app that bundles one, has to comply with AGPL-3.0 (or hold the enterprise licence). The inference code in `wazeomatic/` and `android/detector/` does not import Ultralytics; it runs any ONNX file with the same output layout. |
| [ONNX Runtime](https://github.com/microsoft/onnxruntime) | Inference on the desktop and in the Android app | MIT |
| [OpenCV](https://opencv.org) | Video decoding, drawing | Apache-2.0 |
| [AndroidX CameraX](https://developer.android.com/jetpack/androidx/releases/camera) and the Android Gradle toolchain | The Android apps | Apache-2.0 |
| [Argoverse 2 API (`av2`)](https://github.com/argoverse/av2-api) | Projecting 3D labels into the camera (`tools/argoverse_to_yolo.py`) | MIT |

## Datasets used to train the hazard models

Sizes, download locations and how each is used are in [docs/model-research.md](docs/model-research.md).

| Dataset | Licence | What that means here |
|---|---|---|
| Pothole Dataset IVCNZ (jaygala24/pothole-detection) | MIT | Attribution |
| RDD2022, Road Damage Dataset (Arya, Maeda et al.) | CC BY 4.0 (the United States mirror card states none; the pothole mirror is CC BY-SA 4.0) | Attribution; share-alike for the mirror |
| Traffic_Cone (Junhan0518) | Apache-2.0 | Attribution |
| Roadwork_Cones_Dataset (StarLineResearch) | **None stated on the dataset card** | Treated as research and course use only. Weights trained on it are not released until its authors confirm a licence. |
| ROADWork (Ghosh et al., Carnegie Mellon University) | Open Data Commons Attribution 1.0 | Attribution; images it draws from other sources keep their own terms |
| Argoverse 2 Sensor Dataset (Argo AI) | CC BY-NC-SA 4.0 | **Non-commercial** and share-alike. A model trained on it must not be used commercially. |
| Potholes Detection (Roboflow Universe export) | CC BY 4.0 | Attribution |
| Lost and Found (Pinggera et al., IROS 2016; mirror kumuji/lost_and_found) | Research use per the dataset page; the mirror states none | The `debris` class. Treated as research and course use only. |

## Datasets used to train the classifiers

The vehicle classifier (police, ambulance, fire engine), the weather classifier and the road-surface
classifier ([docs/waze-coverage.md](docs/waze-coverage.md)).

| Dataset | Licence | What that means here |
|---|---|---|
| Wikimedia Commons photos of police cars, ambulances, fire engines and look-alike vehicles (`tools/fetch_commons_vehicles.py`) | Per file: CC0, public domain, CC BY or CC BY-SA only; other files are skipped | Attribution per file; author and licence of each photo are written to `meta.jsonl` next to it. Share-alike files make a redistributed dataset CC BY-SA. |
| Open Images V7 boxes, Ambulance and Deer (`tools/fetch_openimages.py`) | Annotations CC BY 4.0; images CC BY 2.0 as listed by Open Images | Attribution |
| BDD100K (Yu et al., UC Berkeley), weather attribute via the dronefreak mirrors | BDD100K data licence: educational, research and not-for-profit use; commercial use only for BDD and BAIR Commons members | **Non-commercial.** Used for the weather classes and as civilian-vehicle negatives. |
| RSCD, Road Surface Condition Dataset (Zhao et al., Tsinghua University), mirror rezzzq/RSCD-1million | MIT on the mirror card | Attribution; cite the original paper |

## Test footage

Not committed either, with one exception below. `tools/fetch_test_videos.py` downloads two CC0 dashcam
clips from Wikimedia Commons. The UK Road DashCam clips (aap9002, MIT) and the Argoverse 2 sequences (CC BY-NC-SA 4.0)
used for the real-footage checks are fetched by hand as described in
[assets/videos/README.md](assets/videos/README.md). The emergency-vehicle clips used to test police and
crash reporting come from Wikimedia Commons under CC BY / CC BY-SA (`tools/fetch_commons_videos.py`
records author and licence per clip). The fog and rain pictures of DAWN (Kenk and Hassaballah,
Mendeley Data 10.17632/766ygrbt8y.3; all rights reserved, no commercial use or redistribution) are used
only to measure the weather classifier and are never trained on.

The exception is `docs/images/demo_us.gif`, the demo at the top of the README: about six seconds of each clip
below, with the boxes, the hood zone line and the report text that `wazeomatic/run_video.py` draws and a label bar
with the hazard, the report and the credit. `tools/make_demo.py` builds it from `configs/demo_segments.csv`;
[assets/videos/README.md](assets/videos/README.md) says how to fetch the clips. Nothing is cropped off; the frames
are scaled to 640 px wide with a palette of at most 128 colours.

| Segment | Clip and span | Author | Licence | Source |
|---|---|---|---|---|
| Construction | Dashcam vid of 2012 Branson tornado damage (Branson, Missouri, March 2012), 3:08 to 3:14, from the Commons 480p transcode | SvobodaKC | [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) | [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Dashcam_vid_of_2012_Branson_tornado_damage.webm); original: [YouTube video urX8qOU56h4](https://www.youtube.com/watch?v=urX8qOU56h4) by SvobodaKC |
| Animal | Cattle drive on southern Oregon road (off Oregon Route 140, 3 April 2018), 0:00 to 0:06 | BLM Oregon & Washington (Bureau of Land Management) | Public domain (work of the US federal government) | [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Cattle_drive_on_southern_Oregon_road_(41211547371).webm) |

The Branson file came to Commons from YouTube: it was uploaded on 2026-04-05 by another Commons user as "a work
by SvobodaKC" from the YouTube video above, and Commons has not reviewed its licence (the file page carries no
licence review). The licence was checked on the YouTube page on 2026-11-29: channel SvobodaKC, published
2012-03-07, licence "Creative Commons Attribution license (reuse allowed)", which YouTube grants as CC BY 3.0. The
Animal clip is a Flickr upload of the Bureau of Land Management.

The GIF is a modified excerpt of both clips: scaled, cut to the spans above, reduced to 128 colours, with boxes,
text and a label bar drawn over the picture. No clip in it is share-alike, so the GIF is under
[CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) with the credit above; the Animal frames on their own
are public domain. A share-alike clip added to the segment list makes the whole GIF CC BY-SA (`make_demo.py`
prints the licence the GIF ends up with).

## Waze

Waze is a trademark of Google LLC. This project is not affiliated with, endorsed by or sponsored
by Waze or Google. The mock app in `android/mockwaze` is a test double that reproduces the layout
of the report flow so that automated taps can be tested without filing reports; it ships none of
Waze's assets and is installed only on test devices. See
[docs/responsible-use.md](docs/responsible-use.md).
