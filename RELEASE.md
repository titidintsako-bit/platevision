# Release pack

Everything needed to publish PlateVision and post the demo video.

## State

- The original code is MIT licensed (`LICENSE`).
- The demo video is `demo/platevision-demo.mp4` (28 s, silent, captions burned in).
- The public video uses `gate-a`, which is Apache-2.0.
- Four footage files and one model checkpoint are excluded from any public repo.
  Their rights are not ours to give. See the checklist below.

## LinkedIn post

### Primary post (copy this)

I built a number-plate reader that runs entirely in a browser tab.

No cloud. No API keys. No video leaves the laptop.

It started as a gate tool for traffic policing. This week I added the parts that
make it demo-ready in under a minute:

- Reads plates from a live camera or recorded footage
- Votes across frames before it publishes a number, and refuses weak reads
- Checks the plate against a local wanted list and raises an alarm
- Replays the moment the car crossed, with the plate crop as evidence
- Saves a photo of the car on every wanted hit
- Has a privacy mode that masks the plates and blurs the photos on a public screen

The models are bundled with the page, so it works offline. Everything runs on this
machine. That also means no per-camera cloud bill, and no footage leaving the site.

This is a working prototype, not a certified enforcement product. The numbers in
the README come from test clips, not from a city deployment.

28-second demo below. Code, README and the measured limits are in the first
comment.

#ANPR #ComputerVision #EdgeAI #PrivacyByDesign #PublicSafety

### Short version

Number-plate recognition that runs fully in the browser. No cloud, no API keys, no
video leaving the machine. Wanted-list alarms, evidence replay, saved car photos
and a privacy mode for public screens. 28-second demo below. Prototype, not a
certified enforcement product.

### First comment

Code and README: <add the repository link here>

Built with ONNX Runtime Web, a YOLOv8n plate detector (CC BY 4.0) and a CRNN
trained here on synthetic plates. Sample footage: Kaggle
`car-number-plate-video` (Apache-2.0). Nothing leaves the page.

## Demo video

- File: `demo/platevision-demo.mp4`
- 1600×900, H.264, silent, about 28 s, captions burned in
- Poster frame: `demo/platevision-poster.jpg`

Scenes:

1. Live gate board. Plates read, wanted hits, and the red wanted banner.
2. Plate story. The crossing replays, with the plate crop as evidence.
3. Privacy mode. Plates masked and pictures blurred on the public screen.
4. Wanted photos. The car photo saved for that hit, ready to open and save.

Credit line to paste under the video, if the platform asks for one:

> Sample footage: Kaggle `car-number-plate-video` (Apache-2.0). Plate detector:
> Murd0ck YOLOv8n (CC BY 4.0).

## Before you publish

1. **Licence.** MIT is in place for the original code. Third-party assets keep
   their own terms (`ATTRIBUTIONS.md`).
2. **Leave these out of the public repo.** They are already in `.gitignore`, but
   check with `git status --ignored` before the first push:
   - `footage/FsGPxhidwGg.mp4`, `footage/gate-c.mp4`, `footage/gate-d.mp4` — the
     uploader's rights are not established. The source page says all rights
     reserved. Do not republish them.
   - `footage/gate-b.mp4` — Pixabay stock. Fine inside a video, but the licence
     does not allow republishing the clip as-is in a repo.
   - `yolov8n.pt` — Ultralytics checkpoint, AGPL-3.0. The app uses
     `vendor/models/plates.onnx`, not this file.
   - `.cloud-attachments/`, `node_modules/`, `training/data/`, `eval/results/`.
3. **Keep `footage/gate-a.mp4`.** Apache-2.0, with the credit in
   `ATTRIBUTIONS.md`. It is the only clip a public clone can run.
4. **No secrets.** There are no API keys, tokens or personal paths in the source.
   Check `git grep -nE 'key|token|secret|/home/'` once more.
5. **Publish.** Make the repository, then:
   ```bash
   git init
   git add .
   git status            # confirm no excluded footage is staged
   git commit -m "PlateVision: browser-side ANPR"
   git remote add origin <your repo>
   git push -u origin main
   ```
   Do this yourself, when you are ready. Nothing is pushed from here.
6. **Post.** Upload the MP4 natively to LinkedIn; native video gets more reach
   than a link. Put the repository link in the first comment.

## Claims to avoid

The post must not say:

- that it runs in a city, a police unit or Tshwane
- that it is approved, certified or evidence-grade
- that it catches criminals or finds stolen cars
- a percentage that the README does not measure
- that it works on any camera or any plate format

Say "prototype" and "test footage". That is true, and it keeps the post safe.
