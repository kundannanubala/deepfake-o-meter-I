# deepfake-o-meter I

WaveRep-SyntheticVideoDetection deployment for the [Deepfake-o-Meter](https://deepfake-o-meter.ai/) platform.

## Project structure

```
├── main.py              # Inference entry point
├── utils.py             # Model and video utilities
├── method_info.json     # Method metadata for DFOM
├── Information.txt      # Human-readable method summary
├── requirements.txt     # Python dependencies
└── weights/
    └── weights_dinov2_G4.ckpt
```

## Local usage

```bash
pip install -r requirements.txt

python main.py \
  --input_path videos/real_-D8sIkdnSkM_0.mp4 \
  --output_path output/ \
  --info_path method_info.json \
  --device cpu
```

For a folder of videos, add `--d`:

```bash
python main.py \
  --input_path videos/ \
  --output_path output/ \
  --info_path method_info.json \
  --device cpu \
  --d
```

Results are written to `output/result.json`.

## Server deployment

1. Upload this folder to:
   ```
   username@algonquin.cse.buffalo.edu:/home/ubmdfl/Documents/Media/new_pipelines/wavrep_synthetic/
   ```

2. Add the `deepfake_detection` entry from `method_info.json` to the central server file:
   ```
   /home/ubmdfl/Documents/Media/deepfake-o-meter/method_info.json
   ```
   (Use key `wavrep_synthetic` on the server.)

3. Build the Docker image on the server:
   ```bash
   docker run --name test -idt -v /home/ubmdfl/Documents/Media/:/Media python:3.10
   docker exec -it test /bin/bash
   apt-get update && apt-get install -y gcc libgl1 cmake
   pip install -r /Media/new_pipelines/wavrep_synthetic/requirements.txt
   cp -r /Media/new_pipelines/wavrep_synthetic/* /
   exit
   docker commit test wavrep_synthetic
   docker stop test && docker rm test
   ```

4. Test the image:
   ```bash
   docker run -it --gpus 1 -v /home/ubmdfl/Documents/Media/:/Media wavrep_synthetic \
     python main.py \
     --input_path /Media/new_pipelines/wavrep_synthetic/test.mp4 \
     --output_path /Media/new_pipelines/wavrep_synthetic/
   ```
