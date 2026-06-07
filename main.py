import torch  # torch>=2.0.1
import timm   # timm>=1.0.12   
import os
import tqdm
import glob
import pandas
from scipy.special import expit
import time
from datetime import datetime
import argparse
import json

advanced_result = ""
error = None

PATH_WEIGHTS='weights/weights_dinov2_G4.ckpt'
cropping=504
arc='vit_base_patch14_reg4_dinov2.lvd142m'

from utils import create_transform, create_model, ReadVideoIteratorCV, evaluate

def parse_args():
    parser = argparse.ArgumentParser(description='Demo Inference for deepfake-o-meter model')
    # Input and Output Paths
    parser.add_argument('--input_path', type=str, required=True, help='Path to the input video/audio/image file or folder')
    parser.add_argument('--output_path', type=str, required=True, help='Directory where results will be saved')
    parser.add_argument('--info_path', type=str, default='method_info.json', help='Path to method info file')
    parser.add_argument('--device', type=str, default='cuda', help='Set to "cuda" for GPU or "cpu"')
    parser.add_argument('--checkpoint_path', type=str, help='Name of saved checkpoint to load weights from', default='weights/weights_dinov2_G4.ckpt')
    # argument to handle folder inputs
    parser.add_argument('--d', action="store_true", help='Use this argument when input path is a folder')
    parser.add_argument('--st', type=int, default=0, help='Start index for video processing')
    parser.add_argument('--en', type=int, default=None, help='End index for video processing')
    parser.add_argument('--limit', type=int, default=None, help='Limit the number of frames to process')
    return parser.parse_args()

def get_result_description(real_prob):
    if real_prob >= 0.99:
        return 'This sample is certainly real.'
    elif real_prob >= 0.75:
        return 'This sample is likely real.'
    elif real_prob >= 0.25:
        return 'This sample is maybe real.'
    elif real_prob >= 0.01:
        return 'This sample is unlikely real.'
    else:
        return 'There is no chance that the sample is real.'

def run_inference(input_path: str, output_path: str, info: dict, checkpoint_path: str, device: str, st: int, en: int, limit: int, folder_mode: bool = False):
    global error
    start_time = time.time()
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

    if not video_names:
        error = error or info.get('errors', {}).get('no_video', 'Error: No supported video files found in the input path.')
        json_result = {
            "Task": info['task'],
            "Input File": os.path.basename(input_path),
            "Analytic Name": info.get('analytic_name', ''),
            "Analysis Date": str(datetime.now()),
            "Original Result": {"Real Probability": 0.0, "Fake Probability": 0.0},
            "Original Result Description": info['result_description'],
            "Result": {"Real Probability": 0.0, "Fake Probability": 0.0},
            "Result Description": "No result — input could not be processed.",
            "Advanced Results": "Not Available",
            "Analytic Description": info['analytic_description'],
            "Analysis Scope": info['analysis_scope'],
            "Reference": info['paper_reference'],
            "Code Link": info['code_reference'],
            "Error": error,
            "Analysis Time in Second": round(time.time() - start_time, 2),
            "Device": device
        }
        result_path = os.path.join(output_path, "result.json")
        with open(result_path, 'w') as json_file:
            json.dump(json_result, json_file, indent=4)
        print(f"Results saved to {result_path}")
        return

    device_str = device
    device = torch.device(device)
    transform = create_transform(cropping)
    model = create_model(checkpoint_path, arc, cropping, device)

    csv_output = os.path.join(output_path, f'summary.csv')

    # prediction
    csv_paths = []
    for video_input in video_names:
        print("doing video: ", video_input)
        video_csv_output = os.path.join(output_path, os.path.splitext(video_input)[0] + f'.csv')
        csv_paths.append(video_csv_output)
        os.makedirs(os.path.dirname(video_csv_output) or output_path, exist_ok=True)
        if os.path.isfile(video_csv_output):
            tab = pandas.read_csv(video_csv_output)
        else:
            data_loader = ReadVideoIteratorCV(os.path.join(video_root, video_input), transform=transform, limit=limit)
            tab = evaluate(model, data_loader, device)
            tab.to_csv(video_csv_output, index=False)

        # result and save
        if limit:
            real_prob = round(float(expit(tab['logit'].iloc[:limit].mean())), 3)
        else:
            real_prob = round(float(expit(tab['logit'].mean())), 3)
        fake_prob = round(1 - real_prob, 3)

        # JSON Result Structuring
        json_result = {
            "Task": info['task'], # Video, Image or Audio Task from method_info.json
            "Input File": os.path.basename(video_input), # Input file name
            "Analytic Name": info.get('analytic_name', ''), # Method name
            "Analysis Date": str(datetime.now()), # Current date and time
            "Original Result": {"Real Probability": real_prob, "Fake Probability": fake_prob}, # Model result
            "Original Result Description": info['result_description'], #Explanation from method_info.json
            "Result": {"Real Probability": real_prob, "Fake Probability": fake_prob}, # Probabilities
            "Result Description": get_result_description(real_prob), # Description
            "Advanced Results": "Available" if info.get('advanced_result', advanced_result) else "Not Available", # Advanced result availability
            "Analytic Description": info['analytic_description'], # Description from method_info.json
            "Analysis Scope": info['analysis_scope'], # Scope from method_info.json (e.g., face detection)
            "Reference": info['paper_reference'], # Paper reference from method_info.json
            "Code Link": info['code_reference'], # Github link from method_info.json
            "Error": "None" if not error else error, # Error message if an exception occurs (None if no error)
            "Analysis Time in Second": round(time.time() - start_time, 2), # Time taken for analysis
            "Device": device_str # cuda or cpu
        }
        # Save the result in the output path
        result_path = os.path.join(output_path, "result.json")
        with open(result_path, 'w') as json_file:
            json.dump(json_result, json_file, indent=4)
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
    # Create the output directory if it doesn't exist
    os.makedirs(output_path, exist_ok=True)
    # Load method_info.json
    with open(info_path, 'r') as info_file:
        info = json.load(info_file)
    method_info = info['deepfake_detection']
    run_inference(input_path, output_path, method_info, checkpoint_path, device, st, en, limit, folder_mode=args.d)

if __name__ == "__main__":
    main()