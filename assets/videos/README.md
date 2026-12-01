# Test videos

Not committed; anything in this folder except this file is ignored by git. Fetch the two
public-domain dashcam clips used by the simulator with:

    python tools/fetch_test_videos.py

The script needs ffmpeg on the PATH (or the `FFMPEG` environment variable) to convert the
downloads to MP4. Without it the `.ogv` files are kept: the desktop pipeline can read them, the
Android app cannot.

Both clips are CC0 from Wikimedia Commons (see the script for URLs). Put your own
dashcam recordings here too.

Note (2026-11-06): the two clips are the same two-minute recording published twice on Commons (720p and 1080p encodes); treat replays on both as one drive, clean and camera-degraded. The recording starts in a parking garage with a real traffic cone at about 5.5 s, so it is not entirely hazard-free.

## Other clips

There is no fetch script for these. Sources and licences are in the Datasets
table of `docs/model-research.md`.

| File | Source | Licence | Content |
|------|--------|---------|---------|
| `uk_dashcam_002_1080p.mp4`, `uk_dashcam_006_1080p.mp4` | [aap9002/UK-Road-DashCam](https://huggingface.co/datasets/aap9002/UK-Road-DashCam), the 4K front-camera clips `241220_125301_002_FH.MP4` and `241220_130501_006_FH.MP4` (20 December 2024) converted to 1080p | MIT | Real footage, overcast suburban and rural England; hazard-free except a row of traffic cones on the right-hand verge of 006 at about 76 s (a Construction report there is correct) |
| `argo_02678d04_clean.mp4` | Argoverse 2 sensor dataset, one validation log encoded as video | CC BY-NC-SA 4.0 | No hazards labelled |
| `labelled/argo_2ff4f798_workzone.mp4` | Argoverse 2 sensor dataset, one validation log encoded as video | CC BY-NC-SA 4.0 | A real work zone (cones and barrels) |

## Demo clips

`tools/make_demo.py` builds a demo GIF (`docs/images/demo_us.gif`, kept out of git for now) from the clips that
`configs/demo_segments.csv` lists, looked up in `assets/videos/demo_us/` (or the folder `--clips` names). Both
are on Wikimedia Commons; fetch them with a descriptive User-Agent, as `tools/fetch_test_videos.py` does:

    mkdir assets/videos/demo_us
    curl -A "WazeomaticTestFetcher/1.0 (https://github.com/blakepennel/wazeomatic)" -o assets/videos/demo_us/branson_480p.webm "https://upload.wikimedia.org/wikipedia/commons/transcoded/1/10/Dashcam_vid_of_2012_Branson_tornado_damage.webm/Dashcam_vid_of_2012_Branson_tornado_damage.webm.480p.vp9.webm"
    curl -A "WazeomaticTestFetcher/1.0 (https://github.com/blakepennel/wazeomatic)" -o assets/videos/demo_us/or_cattle_drive.webm "https://upload.wikimedia.org/wikipedia/commons/5/5a/Cattle_drive_on_southern_Oregon_road_%2841211547371%29.webm"
    python tools/make_demo.py

| File | Source page | Author | Licence | Content |
|------|-------------|--------|---------|---------|
| `demo_us/branson_480p.webm` | [Dashcam vid of 2012 Branson tornado damage](https://commons.wikimedia.org/wiki/File:Dashcam_vid_of_2012_Branson_tornado_damage.webm), the Commons 480p transcode (854x480, 59.94 fps, 6 min) | SvobodaKC | CC BY 3.0 (a Commons upload of a YouTube video whose licence Commons has not reviewed; NOTICE.md) | Branson, Missouri, March 2012, after a tornado; cones, delineators and utility crews along the road |
| `demo_us/or_cattle_drive.webm` | [Cattle drive on southern Oregon road](https://commons.wikimedia.org/wiki/File:Cattle_drive_on_southern_Oregon_road_(41211547371).webm), the original file (1280x720, 29.97 fps, 13 s) | BLM Oregon & Washington | Public domain (US federal government work) | Cattle walking down a two-lane road toward the car, off Oregon Route 140, 3 April 2018 |

Neither clip was used to train, mine or tune anything. The 480p transcode is used rather than the 1080p original so
that the text `run_video.py` draws is still readable at the GIF's 640 px width; Commons may re-encode its
transcodes, so a fresh download can differ slightly from the one the committed GIF was made from.

## The labelled folder

`assets/videos/labelled/` is for clips that contain hazards. `tools/eval_events.py` counts every
report on the `.mp4` files directly in `assets/videos/` as a false report and does not look into
subfolders, so a clip with real hazards must go into `labelled/`, not here.
