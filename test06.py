# -*- coding: utf-8 -*-
import os
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import ToTensor, Resize, Compose
from torchvision.utils import save_image
import matplotlib.pyplot as plt
from PIL import Image
import numpy as np
from math import log10
from skimage.metrics import structural_similarity as ssim

def setup_chinese_font():
    """设置中文字体"""
    try:
        plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'SimSun', 'KaiTi']
        plt.rcParams['axes.unicode_minus'] = False

        return True
    except:
        print("⚠ 中文字体设置失败，使用英文标签")
        return False
# 检查GPU可用性
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"使用设备: {device}")

# 固定图像尺寸
IMG_SIZE = 128  # 统一使用128x128像素


# 自定义数据集类
class SRDataset(Dataset):
    def __init__(self, data_dir, transform=None, lr_scale=0.5):
        super(SRDataset, self).__init__()
        self.data_dir = data_dir
        self.image_paths = [os.path.join(data_dir, f) for f in os.listdir(data_dir) if f.endswith('.png')]
        self.transform = transform
        self.lr_scale = lr_scale
        self.resize = Resize((IMG_SIZE, IMG_SIZE))  # 统一尺寸

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        hr_image = Image.open(img_path).convert('RGB')

        # 统一尺寸
        hr_image = self.resize(hr_image)

        # 生成低分辨率图像
        lr_width = int(hr_image.width * self.lr_scale)
        lr_height = int(hr_image.height * self.lr_scale)
        lr_image = hr_image.resize((lr_width, lr_height), Image.BICUBIC)

        # 将LR图像放大回原尺寸，作为SR的输入
        sr_input = lr_image.resize((hr_image.width, hr_image.height), Image.BICUBIC)

        if self.transform:
            hr_image = self.transform(hr_image)
            sr_input = self.transform(sr_input)

        return sr_input, hr_image, img_path  # 返回图像路径以便保存


# 定义ESRGAN生成器（简化版）- 确保输入输出尺寸一致
class ESRGAN_Generator(nn.Module):
    def __init__(self, scale_factor=1):  # 设置为1，不进行上采样
        super(ESRGAN_Generator, self).__init__()
        self.scale_factor = scale_factor

        # 初始卷积
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1)

        # 残差块
        self.res_blocks = nn.Sequential(*[ResidualBlock(64) for _ in range(8)])

        # 后处理卷积
        self.conv2 = nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1)

        # 上采样模块 - 确保输出尺寸与输入一致
        if scale_factor > 1:
            self.upsample = nn.Sequential(
                nn.Conv2d(64, 64 * (scale_factor ** 2), kernel_size=3, stride=1, padding=1),
                nn.PixelShuffle(scale_factor),
                nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1),
                nn.PReLU()
            )
        else:
            self.upsample = nn.Identity()

        # 最终卷积
        self.conv3 = nn.Conv2d(64, 3, kernel_size=3, stride=1, padding=1)

    def forward(self, x):
        # 确保输入和输出尺寸一致
        x1 = self.conv1(x)
        x = self.res_blocks(x1)
        x = self.conv2(x) + x1
        x = self.upsample(x)
        x = self.conv3(x)
        return x


class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super(ResidualBlock, self).__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(channels)
        self.prelu = nn.PReLU()
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x):
        residual = x
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.prelu(x)
        x = self.conv2(x)
        x = self.bn2(x)
        return x + residual


# 评估函数
def evaluate_model(model, test_loader, device, save_images=False, epoch=0):
    model.eval()
    total_psnr = 0
    total_ssim = 0
    count = 0

    # 创建保存图像的文件夹
    if save_images and not os.path.exists('results'):
        os.makedirs('results')

    with torch.no_grad():
        for batch_idx, (lr_imgs, hr_imgs, img_paths) in enumerate(test_loader):
            lr_imgs = lr_imgs.to(device)
            hr_imgs = hr_imgs.to(device)

            # 生成超分辨率图像
            sr_imgs = model(lr_imgs)

            # 保存图像
            if save_images and batch_idx < 5:  # 只保存前5个样本
                for i in range(min(sr_imgs.size(0), 5)):
                    # 获取文件名
                    filename = os.path.basename(img_paths[i])
                    name, ext = os.path.splitext(filename)

                    # 保存低分辨率图像
                    save_image(lr_imgs[i], f'results/epoch{epoch}_{name}_lr.png')

                    # 保存超分辨率图像
                    save_image(sr_imgs[i], f'results/epoch{epoch}_{name}_sr.png')

                    # 保存高分辨率图像
                    save_image(hr_imgs[i], f'results/epoch{epoch}_{name}_hr.png')

                    # 创建对比图像
                    comparison = torch.cat([lr_imgs[i], sr_imgs[i], hr_imgs[i]], dim=2)
                    save_image(comparison, f'results/epoch{epoch}_{name}_comparison.png')

            # 计算PSNR和SSIM
            for i in range(sr_imgs.size(0)):
                sr_img = sr_imgs[i].cpu().numpy().transpose(1, 2, 0)
                hr_img = hr_imgs[i].cpu().numpy().transpose(1, 2, 0)

                # 限制在[0,1]范围内
                sr_img = np.clip(sr_img, 0, 1)
                hr_img = np.clip(hr_img, 0, 1)

                # 计算PSNR
                mse = np.mean((sr_img - hr_img) ** 2)
                if mse == 0:
                    psnr = 100
                else:
                    psnr = 20 * log10(1.0 / np.sqrt(mse))

                # 计算SSIM
                ssim_val = ssim(hr_img, sr_img, channel_axis=2, data_range=1.0)

                total_psnr += psnr
                total_ssim += ssim_val
                count += 1

    model.train()
    return total_psnr / count, total_ssim / count


# 可视化训练过程
def plot_training_history(losses, psnrs, ssims):
    plt.figure(figsize=(15, 5))

    plt.subplot(1, 3, 1)
    plt.plot(losses)
    plt.title('训练损失')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')

    plt.subplot(1, 3, 2)
    plt.plot(psnrs)
    plt.title('平均PSNR')
    plt.xlabel('Epoch')
    plt.ylabel('PSNR')

    plt.subplot(1, 3, 3)
    plt.plot(ssims)
    plt.title('平均SSIM')
    plt.xlabel('Epoch')
    plt.ylabel('SSIM')

    plt.tight_layout()
    plt.savefig('training_history.png')
    plt.close()


def main():
    # 初始化模型
    gen = ESRGAN_Generator(scale_factor=1).to(device)  # 设置为1，不进行上采样

    # 加载预训练权重（如果存在）
    try:
        gen.load_state_dict(torch.load('esrgan_generator.pth', map_location=device))
        print("加载预训练权重成功")
    except:
        print("未找到预训练权重，从头开始训练")

    # 数据加载
    transform = Compose([ToTensor()])
    train_dataset = SRDataset('DIV2K_train/X2', transform=transform)
    train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True, num_workers=0)

    # 加载所有测试集
    test_datasets = {
        'Set5': SRDataset('Set5', transform=transform),
        'Set14': SRDataset('Set14', transform=transform),
        'BSD100': SRDataset('BSD100', transform=transform)
    }

    test_loaders = {
        name: DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)
        for name, dataset in test_datasets.items()
    }

    # 损失函数和优化器
    criterion_pixel = nn.L1Loss().to(device)
    optimizer_g = optim.Adam(gen.parameters(), lr=1e-4)

    # 记录训练历史
    train_losses = []
    avg_psnrs = []
    avg_ssims = []

    # 训练循环
    num_epochs = 5
    for epoch in range(num_epochs):
        start_time = time.time()
        epoch_loss = 0

        for i, (lr_imgs, hr_imgs, _) in enumerate(train_loader):
            lr_imgs = lr_imgs.to(device)
            hr_imgs = hr_imgs.to(device)

            # 检查输入输出尺寸
            if i == 0 and epoch == 0:
                print(f"输入尺寸: {lr_imgs.shape}")

            # 生成高分辨率图像
            sr_imgs = gen(lr_imgs)

            # 检查输出尺寸
            if i == 0 and epoch == 0:
                print(f"输出尺寸: {sr_imgs.shape}")
                print(f"目标尺寸: {hr_imgs.shape}")

            # 计算损失
            loss = criterion_pixel(sr_imgs, hr_imgs)

            # 反向传播
            optimizer_g.zero_grad()
            loss.backward()
            optimizer_g.step()

            epoch_loss += loss.item()

            if i % 100 == 0:
                print(f"Epoch [{epoch + 1}/{num_epochs}], Step [{i + 1}/{len(train_loader)}], Loss: {loss.item():.4f}")

        avg_loss = epoch_loss / len(train_loader)
        train_losses.append(avg_loss)

        # 每个epoch结束后评估模型
        print(f"Epoch {epoch + 1} 完成，平均损失: {avg_loss:.4f}")
        print("开始评估测试集...")

        epoch_psnrs = []
        epoch_ssims = []

        for test_name, test_loader in test_loaders.items():
            # 只在最后一个epoch保存图像
            save_imgs = (epoch == num_epochs - 1)
            psnr, ssim_val = evaluate_model(gen, test_loader, device, save_images=save_imgs, epoch=epoch + 1)
            epoch_psnrs.append(psnr)
            epoch_ssims.append(ssim_val)
            print(f"{test_name} - PSNR: {psnr:.2f}, SSIM: {ssim_val:.4f}")

        # 计算平均PSNR和SSIM
        avg_psnr = sum(epoch_psnrs) / len(epoch_psnrs)
        avg_ssim = sum(epoch_ssims) / len(epoch_ssims)
        avg_psnrs.append(avg_psnr)
        avg_ssims.append(avg_ssim)

        # 保存模型
        torch.save(gen.state_dict(), 'esrgan_generator.pth')
        print(f"模型已保存，耗时: {time.time() - start_time:.2f}秒")
        print("-" * 50)

    print("训练完成！")

    # 绘制训练历史
    plot_training_history(train_losses, avg_psnrs, avg_ssims)

    # 最终评估
    print("最终模型在所有测试集上的表现:")
    for test_name, test_loader in test_loaders.items():
        psnr, ssim_val = evaluate_model(gen, test_loader, device, save_images=True, epoch=num_epochs)
        print(f"{test_name} - PSNR: {psnr:.2f}, SSIM: {ssim_val:.4f}")

    print(f"超分辨率重建图像已保存在 'results' 文件夹中")
    print(f"训练历史图已保存为 'training_history.png'")


if __name__ == '__main__':
    main()