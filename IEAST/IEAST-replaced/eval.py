# -*- coding: utf-8 -*-

import argparse
from pathlib import Path
import time

import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms
from torchvision.utils import save_image
from tqdm import tqdm

import net_v19


IMG_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}


def test_transform(size: int):
    transform_list = [
        transforms.Resize((size, size)),
        transforms.ToTensor()
    ]
    return transforms.Compose(transform_list)


def collect_image_paths(root: str):
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(f"Path does not exist: {root}")

    paths = sorted([
        p for p in root.rglob('*')
        if p.is_file() and p.suffix.lower() in IMG_EXTS
    ])

    if len(paths) == 0:
        raise RuntimeError(f'No image files found in {root}')

    return paths


def main():
    parser = argparse.ArgumentParser()

    # Basic options
    parser.add_argument('--content_dir', type=str, default='./content',
                        help='Directory of content images')
    parser.add_argument('--style_dir', type=str, default='./style',
                        help='Directory of style images')
    parser.add_argument('--steps', type=int, default=1,
                        help='Stylization steps')
    parser.add_argument('--size', type=int, default=512,
                        help='Resize content/style images to size x size')

    parser.add_argument('--vgg', type=str,
                        default='/data/cwh_project/rast-2.0.0/model/vgg_normalised.pth',
                        help='Path to vgg_normalised.pth')
    parser.add_argument('--decoder', type=str,
                        default='./checkpoints_ieast_replace/decoder_iter_160000.pth',
                        help='Path to decoder checkpoint')
    parser.add_argument('--transform', type=str,
                        default='./checkpoints_ieast_replace/transformer_iter_160000.pth',
                        help='Path to transformer checkpoint')

    # Additional options
    parser.add_argument('--save_ext', default='.jpg',
                        help='Extension name of output image')
    parser.add_argument('--output', type=str, default='./output_ieast_replace',
                        help='Directory to save output images')

    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f'Using device: {device}')
    print("torch cuda available:", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("torch current device:", torch.cuda.current_device())
        print("torch device name:", torch.cuda.get_device_name(torch.cuda.current_device()))

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    content_paths = collect_image_paths(args.content_dir)
    style_paths = collect_image_paths(args.style_dir)

    print("content images:", len(content_paths))
    print("style images:", len(style_paths))

    pair_num = min(len(content_paths), len(style_paths))
    if len(content_paths) != len(style_paths):
        print(f"[Warning] content/style count mismatch, only first {pair_num} pairs will be used.")

    decoder = net_v19.decoder
    transform = net_v19.Transform(in_planes=512)
    vgg = net_v19.vgg

    decoder.eval()
    transform.eval()
    vgg.eval()

    decoder.load_state_dict(torch.load(args.decoder, map_location=device))
    transform.load_state_dict(torch.load(args.transform, map_location=device))
    vgg.load_state_dict(torch.load(args.vgg, map_location=device))

    enc_1 = nn.Sequential(*list(vgg.children())[:4])      # input -> relu1_1
    enc_2 = nn.Sequential(*list(vgg.children())[4:11])    # relu1_1 -> relu2_1
    enc_3 = nn.Sequential(*list(vgg.children())[11:18])   # relu2_1 -> relu3_1
    enc_4 = nn.Sequential(*list(vgg.children())[18:31])   # relu3_1 -> relu4_1
    enc_5 = nn.Sequential(*list(vgg.children())[31:44])   # relu4_1 -> relu5_1

    enc_1.to(device)
    enc_2.to(device)
    enc_3.to(device)
    enc_4.to(device)
    enc_5.to(device)
    transform.to(device)
    decoder.to(device)

    content_tf = test_transform(args.size)
    style_tf = test_transform(args.size)

    total_time = 0.0

    with torch.no_grad():
        for idx in tqdm(range(pair_num)):
            content_path = content_paths[idx]
            style_path = style_paths[idx]

            content = content_tf(Image.open(content_path).convert('RGB')).unsqueeze(0).to(device)
            style = style_tf(Image.open(style_path).convert('RGB')).unsqueeze(0).to(device)

            if torch.cuda.is_available():
                torch.cuda.synchronize()
            start_time = time.time()

            output = content
            for _ in range(args.steps):
                Content4_1 = enc_4(enc_3(enc_2(enc_1(output))))
                Content5_1 = enc_5(Content4_1)

                Style4_1 = enc_4(enc_3(enc_2(enc_1(style))))
                Style5_1 = enc_5(Style4_1)

                output = decoder(transform(Content4_1, Style4_1, Content5_1, Style5_1))

            if torch.cuda.is_available():
                torch.cuda.synchronize()
            running_time = time.time() - start_time
            total_time += running_time

            output = output.clamp(0, 1).cpu()

            content_stem = content_path.stem
            style_stem = style_path.stem
            output_name = output_dir / f'{idx+1:05d}_{content_stem}__{style_stem}{args.save_ext}'
            save_image(output, str(output_name))

            print(f'[{idx+1}/{pair_num}] time: {running_time:.4f}s')

    avg_time = total_time / pair_num if pair_num > 0 else 0.0
    print(f'\nAverage inference time per pair: {avg_time:.4f}s')
    print(f'Output saved to: {output_dir}')


if __name__ == '__main__':
    main()