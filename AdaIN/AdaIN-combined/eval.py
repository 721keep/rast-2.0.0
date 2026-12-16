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

import Adain as net
from function import adaptive_instance_normalization, coral


IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def test_transform(size: int, crop: bool):
    transform_list = []
    if size > 0:
        transform_list.append(transforms.Resize((size, size)))
    if crop and size > 0:
        transform_list.append(transforms.CenterCrop(size))
    transform_list.append(transforms.ToTensor())
    return transforms.Compose(transform_list)


def collect_image_paths(single_path: str, dir_path: str):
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

    image_paths = sorted(
        [p for p in d.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXTS]
    )
    return image_paths


def build_pairs(content_paths, style_paths):
    if len(content_paths) == 0:
        raise ValueError("No content images found.")
    if len(style_paths) == 0:
        raise ValueError("No style images found.")

    # 一张风格图作用于所有内容图
    if len(style_paths) == 1:
        return [(c, style_paths[0]) for c in content_paths]

    # 数量一致时，按排序后一一配对
    if len(content_paths) == len(style_paths):
        return list(zip(content_paths, style_paths))

    raise ValueError(
        "Style images must be either exactly 1, or the same number as content images. "
        f"Got {len(content_paths)} content images and {len(style_paths)} style images."
    )


def style_transfer(vgg, decoder, content, style, alpha=1.0, interpolation_weights=None):
    assert 0.0 <= alpha <= 1.0

    content_f = vgg(content)
    style_f = vgg(style)

    if interpolation_weights:
        _, C, H, W = content_f.size()
        feat = torch.zeros(1, C, H, W, device=content.device)
        base_feat = adaptive_instance_normalization(content_f, style_f)
        for i, w in enumerate(interpolation_weights):
            feat = feat + w * base_feat[i:i + 1]
        content_f = content_f[0:1]
    else:
        feat = adaptive_instance_normalization(content_f, style_f)

    feat = feat * alpha + content_f * (1 - alpha)
    return decoder(feat)


def main():
    parser = argparse.ArgumentParser(description="AdaIN-Combine inference script")

    # 输入
    parser.add_argument("--content", type=str, default=None,
                        help="Single content image path")
    parser.add_argument("--content_dir", type=str, default=None,
                        help="Directory of content images")
    parser.add_argument("--style", type=str, default=None,
                        help="Single style image path, or multiple style images separated by commas")
    parser.add_argument("--style_dir", type=str, default=None,
                        help="Directory of style images")

    # 模型权重
    parser.add_argument("--vgg", type=str,
                        default="/data/cwh_project/rast-2.0.0/model/vgg_normalised.pth")
    parser.add_argument("--decoder", type=str,
                        default="./checkpoints_adain_combine/decoder_iter_160000.pth")

    # 推理设置
    parser.add_argument("--content_size", type=int, default=512,
                        help="Resize content image to size x size; 0 keeps original")
    parser.add_argument("--style_size", type=int, default=512,
                        help="Resize style image to size x size; 0 keeps original")
    parser.add_argument("--crop", action="store_true",
                        help="Do center crop to create squared image")
    parser.add_argument("--output", type=str, default="./output_adain_combine",
                        help="Directory to save output images")
    parser.add_argument("--save_ext", type=str, default=".jpg",
                        help="Output image extension, e.g. .jpg or .png")

    # 高级选项
    parser.add_argument("--preserve_color", action="store_true",
                        help="If specified, preserve color of the content image")
    parser.add_argument("--alpha", type=float, default=1.0,
                        help="Stylization strength, should be between 0 and 1")
    parser.add_argument("--style_interpolation_weights", type=str, default="",
                        help="Weights for blending multiple style images, e.g. 1,1,1")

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

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 是否进入 style interpolation 模式
    do_interpolation = False
    interpolation_weights = None

    if args.style and ("," in args.style):
        style_paths = [Path(p.strip()) for p in args.style.split(",") if p.strip()]
        if len(style_paths) <= 1:
            raise ValueError("Style interpolation requires at least two style images.")

        for p in style_paths:
            if not p.exists():
                raise FileNotFoundError(f"Style image not found: {p}")

        if args.style_interpolation_weights == "":
            weights = [1] * len(style_paths)
        else:
            weights = [float(i) for i in args.style_interpolation_weights.split(",")]

        if len(weights) != len(style_paths):
            raise ValueError("Number of interpolation weights must equal number of style images.")

        weight_sum = sum(weights)
        interpolation_weights = [w / weight_sum for w in weights]
        do_interpolation = True

        content_paths = collect_image_paths(args.content, args.content_dir)
        pairs = None
    else:
        content_paths = collect_image_paths(args.content, args.content_dir)
        style_paths = collect_image_paths(args.style, args.style_dir)
        pairs = build_pairs(content_paths, style_paths)

    print(f"Found {len(content_paths)} content image(s)")
    if do_interpolation:
        print(f"Found {len(style_paths)} style image(s) for interpolation")
    else:
        print(f"Found {len(style_paths)} style image(s)")
        print(f"Processing {len(pairs)} pair(s)")

    decoder = net.decoder
    vgg = net.vgg

    decoder.eval()
    vgg.eval()

    decoder.load_state_dict(torch.load(args.decoder, map_location=device))
    vgg.load_state_dict(torch.load(args.vgg, map_location=device))
    vgg = nn.Sequential(*list(vgg.children())[:31])

    vgg.to(device)
    decoder.to(device)

    content_tf = test_transform(args.content_size, args.crop)
    style_tf = test_transform(args.style_size, args.crop)

    all_times = []

    with torch.no_grad():
        if do_interpolation:
            # 一个内容图 + 多个风格图插值
            style = torch.stack([
                style_tf(Image.open(str(p)).convert("RGB")) for p in style_paths
            ]).to(device)

            for idx, content_path in enumerate(tqdm(content_paths, desc="Interpolating"), start=1):
                content = content_tf(Image.open(content_path).convert("RGB")) \
                    .unsqueeze(0).expand_as(style).to(device)

                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                start_time = time.time()

                output = style_transfer(vgg, decoder, content, style, args.alpha, interpolation_weights)

                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                elapsed = time.time() - start_time
                all_times.append(elapsed)

                output = output.clamp(0.0, 1.0).cpu()
                out_name = f"{content_path.stem}__interpolation{args.save_ext}"
                save_image(output, str(output_dir / out_name))
                print(f"[{idx}/{len(content_paths)}] {content_path.name} -> {elapsed:.4f}s")

        else:
            # 一对一 / 一张风格图对应多张内容图
            for idx, (content_path, style_path) in enumerate(tqdm(pairs, desc="Stylizing"), start=1):
                content = content_tf(Image.open(content_path).convert("RGB"))
                style = style_tf(Image.open(style_path).convert("RGB"))

                if args.preserve_color:
                    style = coral(style, content)

                content = content.unsqueeze(0).to(device)
                style = style.unsqueeze(0).to(device)

                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                start_time = time.time()

                output = style_transfer(vgg, decoder, content, style, args.alpha)

                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                elapsed = time.time() - start_time
                all_times.append(elapsed)

                output = output.clamp(0.0, 1.0).cpu()
                out_name = f"{content_path.stem}__stylized__{style_path.stem}{args.save_ext}"
                save_image(output, str(output_dir / out_name))
                print(f"[{idx}/{len(pairs)}] {content_path.name} + {style_path.name} -> {elapsed:.4f}s")

    if len(all_times) > 0:
        avg_time = sum(all_times) / len(all_times)
        print(f"Done. Average runtime per image: {avg_time:.4f}s")
        print(f"Results saved to: {output_dir.resolve()}")


if __name__ == "__main__":
    main()