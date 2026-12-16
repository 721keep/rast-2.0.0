# -*- coding: utf-8 -*-

import argparse
from pathlib import Path
import os
import sys
import numpy as np
import pandas as pd
from PIL import Image, ImageFile
from matplotlib import pyplot as plt
from tqdm import tqdm

import torch
import torch.backends.cudnn as cudnn
import torch.nn as nn
import torch.utils.data as data
from tensorboardX import SummaryWriter
from torchvision import transforms
from torchvision.utils import save_image

import net_v19
from sampler import InfiniteSamplerWrapper


cudnn.benchmark = True
Image.MAX_IMAGE_PIXELS = None
ImageFile.LOAD_TRUNCATED_IMAGES = True

IMG_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}


def train_transform():
    transform_list = [
        transforms.Resize(size=(512, 512)),
        transforms.RandomCrop(256),
        transforms.ToTensor()
    ]
    return transforms.Compose(transform_list)


class FlatFolderDataset(data.Dataset):
    """
    递归读取 root 下所有子目录中的图片文件
    """
    def __init__(self, root, transform):
        super().__init__()
        self.root = Path(root)
        self.transform = transform

        if not self.root.exists():
            raise FileNotFoundError(f"Dataset path does not exist: {self.root}")

        self.paths = sorted([
            p for p in self.root.rglob('*')
            if p.is_file() and p.suffix.lower() in IMG_EXTS
        ])

        if len(self.paths) == 0:
            raise RuntimeError(f'No image files found in {self.root}')

    def __getitem__(self, index):
        path = self.paths[index]
        img = Image.open(path).convert('RGB')
        img = self.transform(img)
        return img

    def __len__(self):
        return len(self.paths)

    def name(self):
        return 'FlatFolderDataset'


def adjust_learning_rate(optimizer, iteration_count, lr, lr_decay):
    """
    Imitating the original implementation
    """
    current_lr = lr / (1.0 + lr_decay * iteration_count)
    for param_group in optimizer.param_groups:
        param_group['lr'] = current_lr

def get_dynamic_weights(iter_idx): #分阶段性权重调整
    # stage 1
    if iter_idx < 20000:
        return {
            "w_ct": 2.0,
            "w_st": 2.0,
            "w_sd": 2.5,
            "w_cr": 0.8,
            "w_sr": 0.8,
            "w_gan": 2.0,
        }
    # stage 2
    elif iter_idx < 80000:
        return {
            "w_ct": 2.0,
            "w_st": 2.0,
            "w_sd": 2.0,
            "w_cr": 1.0,
            "w_sr": 1.0,
            "w_gan": 5.0,
        }
    # stage 3
    else:
        return {
            "w_ct": 2.0,
            "w_st": 2.0,
            "w_sd": 1.5,
            "w_cr": 1.2,
            "w_sr": 1.2,
            "w_gan": 4.0,
        }

def mean_loss(lst):
    new_lst = []
    i = 1
    while i < len(lst):
        point = np.mean(lst[i:i + 1000])
        new_lst.append(point)
        i += 1000
    return new_lst


def draw_plt(loss_data, loss_name, color):
    plt.rcParams.update({"font.size": 14})
    plt.xlabel("Iterations", fontsize=14)
    plt.ylabel("Value", fontsize=14)
    x_axis = [i * 1000 for i in range(3, len(loss_data) + 1)]
    y_axis = loss_data[2:]
    plt.plot(x_axis, y_axis, c=color, label=str(loss_name))


def draw_pic(loss_lst1, loss_lst2, loss_lst4, loss_lst5, loss_lst6, loss_lst7, save_path):
    plt.figure(figsize=(25, 6))
    plt.rcParams.update({"font.size": 14})

    plt.subplot(1, 3, 1)
    plt.title("Transitive Loss and Style Difference Loss", fontsize=14)
    draw_plt(loss_lst1, "Content Transitive Loss", "xkcd:blue")
    draw_plt(loss_lst2, "Style Transitive Loss", "xkcd:aquamarine")
    draw_plt(loss_lst4, "Style Difference Loss", "xkcd:goldenrod")
    plt.legend(fontsize=14)

    plt.subplot(1, 3, 2)
    plt.title("Restoration Loss", fontsize=14)
    draw_plt(loss_lst5, "Content Restoration Loss", "xkcd:purpley")
    draw_plt(loss_lst6, "Style Restoration Loss", "xkcd:bubblegum")
    plt.legend(fontsize=14)

    plt.subplot(1, 3, 3)
    plt.title("Total Loss", fontsize=14)
    draw_plt(loss_lst7, "Total Loss", "xkcd:coral")
    plt.legend(fontsize=14)

    plt.tight_layout()
    plt.savefig(str(save_path))
    plt.close()


def main():
    break_point = 80000

    parser = argparse.ArgumentParser()

    # Basic options
    parser.add_argument('--log_dir', default='./logs_run1',
                        help='Directory to save the log')
    parser.add_argument('--content_dir', type=str,
                        default='/data/cwh_project/rast-2.0.0/IEAST/IEAST-combined/coco_train',
                        help='Directory path to content images')
    parser.add_argument('--style_dir', type=str,
                        default='/data/cwh_project/rast-2.0.0/IEAST/IEAST-combined/wiki_train',
                        help='Directory path to style images')
    parser.add_argument('--save_dir', default='./checkpoints_run1',
                        help='Directory to save the model')
    parser.add_argument('--sample_path', type=str, default='./samples_run1',
                        help='Directory to save the intermediate samples')
    parser.add_argument('--vgg', type=str,
                        default='/data/cwh_project/rast-2.0.0/model/vgg_normalised.pth',
                        help='Path to the encoder model')

    parser.add_argument('--breakpoint_transformer', type=str,
                        default=f'./checkpoints_run1/transformer_iter_{break_point}.pth',
                        help='Path to load the breakpoint transformer model')
    parser.add_argument('--breakpoint_decoder', type=str,
                        default=f'./checkpoints_run1/decoder_iter_{break_point}.pth',
                        help='Path to load the breakpoint decoder model')
    parser.add_argument('--breakpoint_optimizer', type=str,
                        default=f'./checkpoints_run1/optimizer_iter_{break_point}.pth',
                        help='Path to load the breakpoint optimizer model')
    parser.add_argument('--breakpoint_optimizer_D1', type=str,
                        default=f'./checkpoints_run1/optimizer_D1_iter_{break_point}.pth',
                        help='Path to load the breakpoint optimizer D1 model')
    parser.add_argument('--breakpoint_optimizer_D2', type=str,
                        default=f'./checkpoints_run1/optimizer_D2_iter_{break_point}.pth',
                        help='Path to load the breakpoint optimizer D2 model')

    # Training options
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--lr_decay', type=float, default=5e-5)
    parser.add_argument('--max_iter', type=int, default=160100)
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--contrastive_weight_c', type=float, default=1.0)
    parser.add_argument('--contrastive_weight_s', type=float, default=1.0)
    parser.add_argument('--gan_weight', type=float, default=5.0)
    parser.add_argument('--n_threads', type=int, default=16)
    parser.add_argument('--save_model_interval', type=int, default=5000)
    parser.add_argument('--start_iter', type=int, default=0)
    parser.add_argument('--BK', action='store_true',
                        help='Enable breakpoint/resume mode')

    # Replace strategy weights
    parser.add_argument('--content_transitive_weight', type=float, default=2.0)
    parser.add_argument('--style_transitive_weight', type=float, default=2.0)
    parser.add_argument('--style_diff_weight', type=float, default=2.0)
    parser.add_argument('--content_restoration_weight', type=float, default=1.0)
    parser.add_argument('--style_restoration_weight', type=float, default=1.0)

    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')
    if torch.cuda.is_available():
        print("torch cuda available:", torch.cuda.is_available())
        print("torch current device:", torch.cuda.current_device())
        print("torch device name:", torch.cuda.get_device_name(torch.cuda.current_device()))

    if args.batch_size % 2 != 0:
        raise ValueError("batch_size must be an even number.")

    save_dir = Path(args.save_dir)
    save_dir.mkdir(exist_ok=True, parents=True)

    log_dir = Path(args.log_dir)
    log_dir.mkdir(exist_ok=True, parents=True)

    sample_dir = Path(args.sample_path)
    sample_dir.mkdir(exist_ok=True, parents=True)

    writer = SummaryWriter(log_dir=str(log_dir))

    decoder = net_v19.decoder
    vgg = net_v19.vgg

    valid = 1
    fake = 0

    D1 = net_v19.MultiDiscriminator().to(device)
    D2 = net_v19.MultiDiscriminator().to(device)

    if not Path(args.vgg).exists():
        raise FileNotFoundError(f"VGG model not found: {args.vgg}")

    vgg.load_state_dict(torch.load(args.vgg, map_location=device))
    vgg = nn.Sequential(*list(vgg.children())[:44])

    network = net_v19.Net(
        vgg,
        decoder,
        args.start_iter,
        args.breakpoint_transformer,
        args.breakpoint_decoder
    )
    network.train()
    network.to(device)

    content_tf = train_transform()
    style_tf = train_transform()

    content_dataset = FlatFolderDataset(args.content_dir, content_tf)
    style_dataset = FlatFolderDataset(args.style_dir, style_tf)

    print("content images:", len(content_dataset))
    print("style images:", len(style_dataset))

    content_iter = iter(data.DataLoader(
        content_dataset,
        batch_size=int(args.batch_size / 2),
        sampler=InfiniteSamplerWrapper(content_dataset),
        num_workers=args.n_threads
    ))
    style_iter = iter(data.DataLoader(
        style_dataset,
        batch_size=int(args.batch_size / 2),
        sampler=InfiniteSamplerWrapper(style_dataset),
        num_workers=args.n_threads
    ))

    optimizer = torch.optim.Adam([
        {'params': network.decoder.parameters()},
        {'params': network.transform.parameters()},
        {'params': network.proj_style.parameters()},
        {'params': network.proj_content.parameters()}
    ], lr=args.lr)

    optimizer_D1 = torch.optim.Adam(D1.parameters(), lr=args.lr, betas=(0.5, 0.999))
    optimizer_D2 = torch.optim.Adam(D2.parameters(), lr=args.lr, betas=(0.5, 0.999))

    if args.BK:
        print("Resume mode enabled.")
        optimizer.load_state_dict(torch.load(args.breakpoint_optimizer, map_location=device))
        optimizer_D1.load_state_dict(torch.load(args.breakpoint_optimizer_D1, map_location=device))
        optimizer_D2.load_state_dict(torch.load(args.breakpoint_optimizer_D2, map_location=device))

    loss_excel = Path('./loss_v31.xlsx')
    loss_plot = Path('./Loss-V31.png')

    columns = [
        "content_transitive", "style_transitive", "style_difference",
        "content_restoration", "style_restoration",
        "loss_identity1", "loss_identity2",
        "loss_contrastive_c", "loss_contrastive_s",
        "loss_gan_g1", "loss_gan_d1",
        "loss_gan_g2", "loss_gan_d2",
        "total_loss"
    ]

    if args.BK and loss_excel.exists():
        df_loss = pd.read_excel(loss_excel)[:args.start_iter]
        print("breakpoint xlsx length:", len(df_loss))
        content_transitive_loss_lst = df_loss["content_transitive"].to_list()
        style_transitive_loss_lst = df_loss["style_transitive"].to_list()
        style_diff_loss_lst = df_loss["style_difference"].to_list()
        content_restoration_loss_lst = df_loss["content_restoration"].to_list()
        style_restoration_loss_lst = df_loss["style_restoration"].to_list()
        loss_identity1_loss_lst = df_loss["loss_identity1"].to_list()
        loss_identity2_loss_lst = df_loss["loss_identity2"].to_list()
        loss_contrastive_c_loss_lst = df_loss["loss_contrastive_c"].to_list()
        loss_contrastive_s_loss_lst = df_loss["loss_contrastive_s"].to_list()
        loss_gan_g1_loss_lst = df_loss["loss_gan_g1"].to_list()
        loss_gan_d1_loss_lst = df_loss["loss_gan_d1"].to_list()
        loss_gan_g2_loss_lst = df_loss["loss_gan_g2"].to_list()
        loss_gan_d2_loss_lst = df_loss["loss_gan_d2"].to_list()
        total_loss_lst = df_loss["total_loss"].to_list()
    else:
        content_transitive_loss_lst = []
        style_transitive_loss_lst = []
        style_diff_loss_lst = []
        content_restoration_loss_lst = []
        style_restoration_loss_lst = []
        loss_identity1_loss_lst = []
        loss_identity2_loss_lst = []
        loss_contrastive_c_loss_lst = []
        loss_contrastive_s_loss_lst = []
        loss_gan_g1_loss_lst = []
        loss_gan_d1_loss_lst = []
        loss_gan_g2_loss_lst = []
        loss_gan_d2_loss_lst = []
        total_loss_lst = []

    for i in tqdm(range(args.start_iter, args.max_iter)):
        adjust_learning_rate(optimizer, i, args.lr, args.lr_decay)
        adjust_learning_rate(optimizer_D1, i, args.lr, args.lr_decay)
        adjust_learning_rate(optimizer_D2, i, args.lr, args.lr_decay)

        content_images = next(content_iter).to(device)
        style_images = next(style_iter).to(device)

        # 组装 batch，保持与原实现一致
        content_images_ = content_images[1:]
        content_images_ = torch.cat([content_images_, content_images[0:1]], 0)
        content_images = torch.cat([content_images, content_images_], 0)
        style_images = torch.cat([style_images, style_images], 0)

        (
            output1, rc1, rs1,
            output2, rc2, rs2,
            l_identity1, l_identity2,
            loss_contrastive_c, loss_contrastive_s,
            content_transitive_loss, style_transitive_loss,
            style_diff_loss,
            content_restoration_loss, style_restoration_loss
        ) = network(content_images, style_images, args.batch_size)

        # train discriminator
        loss_gan_d1 = D1.compute_loss(style_images, valid) + D1.compute_loss(output1.detach(), fake)
        optimizer_D1.zero_grad()
        loss_gan_d1.backward()
        optimizer_D1.step()

        loss_gan_d2 = D2.compute_loss(content_images, valid) + D2.compute_loss(output2.detach(), fake)
        optimizer_D2.zero_grad()
        loss_gan_d2.backward()
        optimizer_D2.step()

        weights = get_dynamic_weights(i)#调整相关的权重
        # train generator (Replace logic: 不加入 content_loss / style_loss)
        # content_transitive_loss = args.content_transitive_weight * content_transitive_loss
        # style_transitive_loss = args.style_transitive_weight * style_transitive_loss
        # style_diff_loss = args.style_diff_weight * style_diff_loss
        # content_restoration_loss = args.content_restoration_weight * content_restoration_loss
        # style_restoration_loss = args.style_restoration_weight * style_restoration_loss
        content_transitive_loss = weights["w_ct"] * content_transitive_loss
        style_transitive_loss = weights["w_st"] * style_transitive_loss
        style_diff_loss = weights["w_sd"] * style_diff_loss
        content_restoration_loss = weights["w_cr"] * content_restoration_loss
        style_restoration_loss = weights["w_sr"] * style_restoration_loss
        loss_contrastive_c = args.contrastive_weight_c * loss_contrastive_c
        loss_contrastive_s = args.contrastive_weight_s * loss_contrastive_s
        # loss_gan_g1 = args.gan_weight * D1.compute_loss(output1, valid)
        # loss_gan_g2 = args.gan_weight * D2.compute_loss(output2, valid)
        loss_gan_g1 = weights["w_gan"] * D1.compute_loss(output1, valid)
        loss_gan_g2 = weights["w_gan"] * D2.compute_loss(output2, valid)
        loss_aux = (
            l_identity1 * 50
            + l_identity2 * 1
            + loss_contrastive_c
            + loss_contrastive_s
            + loss_gan_g1
            + loss_gan_g2
        )

        loss = (
            content_transitive_loss
            + style_transitive_loss
            + style_diff_loss
            + content_restoration_loss
            + style_restoration_loss
            + loss_aux
        )

        content_transitive_loss_lst.append(content_transitive_loss.item())
        style_transitive_loss_lst.append(style_transitive_loss.item())

        # 为了和原 Replace 版保存逻辑一致，这里仍保存 1 / style_diff_loss
        style_diff_loss_value = 1 / style_diff_loss.item()
        style_diff_loss_lst.append(style_diff_loss_value)

        content_restoration_loss_lst.append(content_restoration_loss.item())
        style_restoration_loss_lst.append(style_restoration_loss.item())
        loss_identity1_loss_lst.append(l_identity1.item())
        loss_identity2_loss_lst.append(l_identity2.item())
        loss_contrastive_c_loss_lst.append(loss_contrastive_c.item())
        loss_contrastive_s_loss_lst.append(loss_contrastive_s.item())
        loss_gan_g1_loss_lst.append(loss_gan_g1.item())
        loss_gan_d1_loss_lst.append(loss_gan_d1.item())
        loss_gan_g2_loss_lst.append(loss_gan_g2.item())
        loss_gan_d2_loss_lst.append(loss_gan_d2.item())
        total_loss_lst.append(loss.item())

        if i > 0 and (i + 1) % 1000 == 0:
            n_content_transitive_loss = mean_loss(content_transitive_loss_lst)
            n_style_transitive_loss = mean_loss(style_transitive_loss_lst)
            n_style_diff_loss = mean_loss(style_diff_loss_lst)
            n_content_restoration_loss = mean_loss(content_restoration_loss_lst)
            n_style_restoration_loss = mean_loss(style_restoration_loss_lst)
            n_total = mean_loss(total_loss_lst)

            if i > 2999:
                draw_pic(
                    n_content_transitive_loss,
                    n_style_transitive_loss,
                    n_style_diff_loss,
                    n_content_restoration_loss,
                    n_style_restoration_loss,
                    n_total,
                    loss_plot
                )

            if (i + 1) % 5000 == 0:
                all_loss = []
                for j in range(len(total_loss_lst)):
                    all_loss.append([
                        content_transitive_loss_lst[j],
                        style_transitive_loss_lst[j],
                        style_diff_loss_lst[j],
                        content_restoration_loss_lst[j],
                        style_restoration_loss_lst[j],
                        loss_identity1_loss_lst[j],
                        loss_identity2_loss_lst[j],
                        loss_contrastive_c_loss_lst[j],
                        loss_contrastive_s_loss_lst[j],
                        loss_gan_g1_loss_lst[j],
                        loss_gan_d1_loss_lst[j],
                        loss_gan_g2_loss_lst[j],
                        loss_gan_d2_loss_lst[j],
                        total_loss_lst[j]
                    ])

                df_1 = pd.DataFrame(all_loss, columns=columns)
                print("len of saved xlsx:", len(df_1))
                df_1.to_excel(loss_excel, index=False)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        writer.add_scalar('loss_content_transitive', content_transitive_loss.item(), i + 1)
        writer.add_scalar('loss_style_transitive', style_transitive_loss.item(), i + 1)
        writer.add_scalar('loss_style_diff', style_diff_loss.item(), i + 1)
        writer.add_scalar('loss_content_restoration', content_restoration_loss.item(), i + 1)
        writer.add_scalar('loss_style_restoration', style_restoration_loss.item(), i + 1)
        writer.add_scalar('loss_identity1', l_identity1.item(), i + 1)
        writer.add_scalar('loss_identity2', l_identity2.item(), i + 1)
        writer.add_scalar('loss_contrastive_c', loss_contrastive_c.item(), i + 1)
        writer.add_scalar('loss_contrastive_s', loss_contrastive_s.item(), i + 1)
        writer.add_scalar('loss_gan_g1', loss_gan_g1.item(), i + 1)
        writer.add_scalar('loss_gan_d1', loss_gan_d1.item(), i + 1)
        writer.add_scalar('loss_gan_g2', loss_gan_g2.item(), i + 1)
        writer.add_scalar('loss_gan_d2', loss_gan_d2.item(), i + 1)

        # 保存中间结果
        if (i == 0) or ((i + 1) % 500 == 0):
            output = torch.cat([style_images, content_images, output1, output2, rc1, rc2, rs1, rs2], 2)
            output_name = sample_dir / f'output{i + 1:d}.jpg'
            save_image(output, str(output_name))

        # 保存模型
        if (i + 1) % args.save_model_interval == 0 or (i + 1) == args.max_iter:
            state_dict = decoder.state_dict()
            for key in state_dict.keys():
                state_dict[key] = state_dict[key].to(torch.device('cpu'))
            torch.save(state_dict, f'{args.save_dir}/decoder_iter_{i + 1}.pth')

            state_dict = network.transform.state_dict()
            for key in state_dict.keys():
                state_dict[key] = state_dict[key].to(torch.device('cpu'))
            torch.save(state_dict, f'{args.save_dir}/transformer_iter_{i + 1}.pth')

            state_dict = optimizer.state_dict()
            torch.save(state_dict, f'{args.save_dir}/optimizer_iter_{i + 1}.pth')

            state_dict = optimizer_D1.state_dict()
            torch.save(state_dict, f'{args.save_dir}/optimizer_D1_iter_{i + 1}.pth')

            state_dict = optimizer_D2.state_dict()
            torch.save(state_dict, f'{args.save_dir}/optimizer_D2_iter_{i + 1}.pth')

    writer.close()


if __name__ == '__main__':
    main()