# -*- coding: utf-8 -*-

import argparse
import time
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms
from torchvision.utils import save_image
from tqdm import tqdm

import net


IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def test_transform(size: int):
    transform_list = []
    if size > 0:
        transform_list.append(transforms.Resize((size, size)))
    transform_list.append(transforms.ToTensor())
    return transforms.Compose(transform_list)


def collect_images(single_path: str, dir_path: str):
    """
    单图优先；否则递归读取目录下所有图片
    """
    if single_path:
        p = Path(single_path)
        if not p.exists():
            raise FileNotFoundError(f"Image not found: {p}")
        return [p]

    if not dir_path:
        return []

    d = Path(dir_path)
    if not d.exists():
        raise FileNotFoundError(f"Directory not found: {d}")

    images = sorted(
        [p for p in d.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXTS]
    )
    return images


def build_pairs(content_paths, style_paths):
    if len(content_paths) == 0:
        raise ValueError("No content images found.")
    if len(style_paths) == 0:
        raise ValueError("No style images found.")

    # 一张风格图作用于所有内容图
    if len(style_paths) == 1:
        return [(c, style_paths[0]) for c in content_paths]

    # 内容图和风格图数量一致时，按排序后一一配对
    if len(content_paths) == len(style_paths):
        return list(zip(content_paths, style_paths))

    raise ValueError(
        "Style images must be either exactly 1, or the same number as content images. "
        f"Got {len(content_paths)} content images and {len(style_paths)} style images."
    )


def stylize(content_tensor, style_tensor, enc_1, enc_2, enc_3, enc_4, enc_5, transform, decoder, steps):
    with torch.no_grad():
        current = content_tensor
        for _ in range(steps):
            content_4_1 = enc_4(enc_3(enc_2(enc_1(current))))
            content_5_1 = enc_5(content_4_1)

            style_4_1 = enc_4(enc_3(enc_2(enc_1(style_tensor))))
            style_5_1 = enc_5(style_4_1)

            current = decoder(transform(content_4_1, style_4_1, content_5_1, style_5_1))

    return current


def main():
    parser = argparse.ArgumentParser(description="SANet-Combine inference script")

    # 输入
    parser.add_argument("--content", type=str, default=None, help="Single content image path")
    parser.add_argument("--content_dir", type=str, default=None, help="Directory of content images")
    parser.add_argument("--style", type=str, default=None, help="Single style image path")
    parser.add_argument("--style_dir", type=str, default=None, help="Directory of style images")

    # 模型权重
    parser.add_argument("--vgg", type=str,
                        default="/data/cwh_project/rast-2.0.0/model/vgg_normalised.pth")
    parser.add_argument("--decoder", type=str,
                        default="./checkpoints_sanet_combine/decoder_iter_160000.pth")
    parser.add_argument("--transform", type=str,
                        default="./checkpoints_sanet_combine/transformer_iter_160000.pth")

    # 推理设置
    parser.add_argument("--steps", type=int, default=1, help="Number of stylization steps")
    parser.add_argument("--content_size", type=int, default=512,
                        help="Resize content image to size x size; 0 keeps original")
    parser.add_argument("--style_size", type=int, default=512,
                        help="Resize style image to size x size; 0 keeps original")
    parser.add_argument("--save_ext", type=str, default=".jpg",
                        help="Output image extension, e.g. .jpg or .png")
    parser.add_argument("--output_dir", type=str, default="./output_sanet_combine",
                        help="Directory to save stylized images")

    args = parser.parse_args()

    if not (args.content or args.content_dir):
        raise ValueError("Please provide --content or --content_dir")
    if not (args.style or args.style_dir):
        raise ValueError("Please provide --style or --style_dir")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    print("torch cuda available:", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("torch current device:", torch.cuda.current_device())
        print("torch device name:", torch.cuda.get_device_name(torch.cuda.current_device()))

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 收集输入图片
    content_paths = collect_images(args.content, args.content_dir)
    style_paths = collect_images(args.style, args.style_dir)
    pairs = build_pairs(content_paths, style_paths)

    print(f"Found {len(content_paths)} content image(s)")
    print(f"Found {len(style_paths)} style image(s)")
    print(f"Processing {len(pairs)} pair(s)")

    # 加载模型
    decoder = net.decoder
    transform = net.Transform(in_planes=512)
    vgg = net.vgg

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

    content_tf = test_transform(args.content_size)
    style_tf = test_transform(args.style_size)

    # 推理
    all_times = []

    for idx, (content_path, style_path) in enumerate(tqdm(pairs, desc="Stylizing"), start=1):
        content_img = Image.open(content_path).convert("RGB")
        style_img = Image.open(style_path).convert("RGB")

        content = content_tf(content_img).unsqueeze(0).to(device)
        style = style_tf(style_img).unsqueeze(0).to(device)

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        start_time = time.time()

        output = stylize(
            content, style,
            enc_1, enc_2, enc_3, enc_4, enc_5,
            transform, decoder,
            args.steps
        )

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        end_time = time.time()

        elapsed = end_time - start_time
        all_times.append(elapsed)
        print(f"[{idx}/{len(pairs)}] {content_path.name} + {style_path.name} -> {elapsed:.4f}s")

        output = output.clamp(0.0, 1.0).cpu()

        out_name = f"{content_path.stem}__stylized__{style_path.stem}{args.save_ext}"
        out_path = output_dir / out_name
        save_image(output, str(out_path))

    if len(all_times) > 0:
        avg_time = sum(all_times) / len(all_times)
        print(f"Done. Average runtime per image: {avg_time:.4f}s")
        print(f"Results saved to: {output_dir.resolve()}")


if __name__ == "__main__":
    main()