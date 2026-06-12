import torch  # torch>=2.0.1
import timm   # timm>=1.0.12
import os
import pandas
from scipy.special import expit
import time
from datetime import datetime
import argparse
import json

advanced_result = ""
error = None

PATH_WEIGHTS = 'weights/weights_dinov2_G4.ckpt'
cropping = 504
arc = 'vit_base_patch14_reg4_dinov2.lvd142m'

from utils import create_transform, create_model, ReadVideoIteratorCV, evaluate


def parse_args():
    parser = argparse.ArgumentParser(description='Demo Inference for deepfake-o-meter model')
    parser.add_argument('--input_path', type=str, required=True, help='Path to the input video/audio/image file or folder')
    parser.add_argument('--output_path', type=str, required=True, help='Directory where results will be saved')
    parser.add_argument('--info_path', type=str, default='method_info.json', help='Path to method info file')
    parser.add_argument('--device', type=str, default='cuda', help='Set to "cuda" for GPU or "cpu"')
    parser.add_argument('--checkpoint_path', type=str, help='Name of saved checkpoint to load weights from', default='weights/weights_dinov2_G4.ckpt')
    parser.add_argument('--d', action='store_true', help='Use this argument when input path is a folder')
    parser.add_argument('--st', type=int, default=0, help='Start index for video processing')
    parser.add_argument('--en', type=int, default=None, help='End index for video processing')
    parser.add_argument('--limit', type=int, default=None, help='Limit the number of frames to process')
    return parser.parse_args()


def get_result_description(real_p):
    if real_p <= 1 and real_p >= 0.99:
        return 'This sample is certainly real.'
    elif real_p < 0.99 and real_p >= 0.75:
        return 'This sample is likely real.'
    elif real_p < 0.75 and real_p >= 0.25:
        return 'This sample is maybe real.'
    elif real_p < 0.25 and real_p >= 0.01:
        return 'This sample is unlikely real.'
    elif real_p < 0.01 and real_p >= 0:
        return 'There is no chance that the sample is real.'
    else:
        return 'Error'


def build_json_result(info, input_file, real_prob, device, analysis_time, error_msg=None):
    if real_prob is not None and 0 <= real_prob <= 1:
        fake_prob = round(1 - real_prob, 4)
        advanced = info.get('advanced_result', advanced_result)
        return {
            "Task": info['task'],
            "Input File": input_file,
            "Analytic Name": info.get('analytic_name', ''),
            "Analysis Date": str(datetime.now()),
            "Original Result": {"Real Probability": real_prob, "Fake Probability": fake_prob},
            "Original Result Description": info['result_description'],
            "Result": {"Real Probability": real_prob, "Fake Probability": fake_prob},
            "Result Description": get_result_description(real_prob),
            "Advanced Results": advanced if advanced else "N/A",
            "Analytic Description": info['analytic_description'],
            "Analysis Scope": info['analysis_scope'],
            "Reference": info['paper_reference'],
            "Code Link": info['code_reference'],
            "Error": "N/A",
            "Analysis Time in Second": round(analysis_time, 2),
            "Device": device,
        }

    return {
        "Task": info['task'],
        "Input File": input_file,
        "Analytic Name": info.get('analytic_name', ''),
        "Analysis Date": str(datetime.now()),
        "Original Result": "N/A",
        "Original Result Description": info['result_description'],
        "Result": {"Real Probability": "N/A", "Fake Probability": "N/A"},
        "Result Description": "Error",
        "Advanced Results": "N/A",
        "Analytic Description": info['analytic_description'],
        "Analysis Scope": info['analysis_scope'],
        "Reference": info['paper_reference'],
        "Code Link": info['code_reference'],
        "Error": error_msg or "N/A",
        "Analysis Time in Second": round(analysis_time, 2),
        "Device": device,
    }


def run_inference(input_path: str, output_path: str, info: dict, checkpoint_path: str, device: str, st: int, en: int, limit: int, folder_mode: bool = False):
    global error
    video_extensions = ('.mp4', '.mkv', '.avi', '.mov', '.flv', '.wmv')

    if folder_mode:
        video_root = input_path
        video_names = [
            f for f in os.listdir(input_path)
            if f.lower().endswith(video_extensions)
        ]
    elif os.path.isfile(input_path):
        if input_path.lower().endswith(video_extensions):
            video_root = os.path.dirname(input_path) or '.'
            video_names = [os.path.basename(input_path)]
        else:
            error = info.get('errors', {}).get('format', 'Error: Format not match.')
            video_root = input_path
            video_names = []
    else:
        video_root = input_path
        video_names = []
        for root, _, files in os.walk(input_path):
            for file in files:
                if file.lower().endswith(video_extensions):
                    video_names.append(os.path.relpath(os.path.join(root, file), input_path))
    video_names = video_names[st:en]

    result_path = os.path.join(output_path, "result.json")

    if not video_names:
        start_time = time.time()
        error_msg = error or info.get('errors', {}).get('no_video', 'Error: No supported video files found in the input path.')
        json_result = build_json_result(
            info,
            os.path.basename(input_path),
            None,
            device,
            time.time() - start_time,
            error_msg=error_msg,
        )
        with open(result_path, 'w') as json_file:
            json.dump(json_result, json_file, indent=5)
        print(f"Results saved to {result_path}")
        return

    device_str = device
    device = torch.device(device)
    transform = create_transform(cropping)
    model = create_model(checkpoint_path, arc, cropping, device)

    csv_paths = []
    results = []
    for video_input in video_names:
        start_time = time.time()
        print("doing video: ", video_input)
        video_csv_output = os.path.join(output_path, os.path.splitext(video_input)[0] + '.csv')
        csv_paths.append(video_csv_output)
        os.makedirs(os.path.dirname(video_csv_output) or output_path, exist_ok=True)
        if os.path.isfile(video_csv_output):
            tab = pandas.read_csv(video_csv_output)
        else:
            data_loader = ReadVideoIteratorCV(os.path.join(video_root, video_input), transform=transform, limit=limit)
            tab = evaluate(model, data_loader, device)
            tab.to_csv(video_csv_output, index=False)

        if limit:
            real_prob = round(float(expit(tab['logit'].iloc[:limit].mean())), 3)
        else:
            real_prob = round(float(expit(tab['logit'].mean())), 3)

        results.append(build_json_result(
            info,
            os.path.basename(video_input),
            real_prob,
            device_str,
            time.time() - start_time,
            error_msg=error,
        ))

    output = results if folder_mode else results[0]
    with open(result_path, 'w') as json_file:
        json.dump(output, json_file, indent=5)

    for csv_path in csv_paths:
        if os.path.isfile(csv_path):
            os.remove(csv_path)
    print(f"Results saved to {result_path}")


def main():
    args = parse_args()
    input_path = args.input_path
    output_path = args.output_path
    info_path = args.info_path
    checkpoint_path = args.checkpoint_path
    device = args.device
    st = args.st
    en = args.en
    limit = args.limit
    folder_mode = args.d

    os.makedirs(output_path, exist_ok=True)

    if "result.json" in os.listdir(output_path):
        os.remove(os.path.join(output_path, "result.json"))

    with open(info_path, 'r') as info_file:
        info = json.load(info_file)
    method_info = info['deepfake_detection']

    if folder_mode:
        if not os.path.isdir(input_path):
            raise ValueError('input_path must be a valid directory when using --d')
    elif not os.path.isfile(input_path):
        raise ValueError('input_path must be a valid path to a video file')

    run_inference(input_path, output_path, method_info, checkpoint_path, device, st, en, limit, folder_mode=folder_mode)


if __name__ == "__main__":
    main()
