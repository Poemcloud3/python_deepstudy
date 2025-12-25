import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms as transforms
from PIL import Image
import os
import numpy as np
import matplotlib.pyplot as plt
import glob
from datetime import datetime
import cv2


# 设置中文字体
def setup_chinese_font():
    """设置中文字体"""
    try:
        plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'SimSun', 'KaiTi']
        plt.rcParams['axes.unicode_minus'] = False

        return True
    except:
        print("⚠ 中文字体设置失败，使用英文标签")
        return False


# 应用字体设置
font_available = setup_chinese_font()

# 根据字体可用性设置标签
if font_available:
    LABELS = {
        'training_curves': 'DnCNN图像去噪模型训练过程',
        'loss_curve': '训练损失曲线',
        'epoch': '训练轮次',
        'loss': '损失值',
        'comparison': '图像去噪效果对比',
        'original': '原始图像',
        'noisy': '噪声图像',
        'denoised': '去噪图像'
    }
else:
    LABELS = {
        'training_curves': 'DnCNN Image Denoising Training Process',
        'loss_curve': 'Training Loss Curve',
        'epoch': 'Epoch',
        'loss': 'Loss',
        'comparison': 'Image Denoising Comparison',
        'original': 'Original Image',
        'noisy': 'Noisy Image',
        'denoised': 'Denoised Image'
    }

# 设置设备
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")



# 1. 数据预处理和加载
class BSD300Dataset(Dataset):
    def __init__(self, base_dir, train=True, transform=None, noise_level=25, patch_size=40, stride=20):
        """
        BSD300数据集类
        Args:
            base_dir: 数据集根目录
            train: 是否为训练集
            transform: 数据预处理变换
            noise_level: 噪声水平
            patch_size: 图像块大小
            stride: 滑动步长
        """
        self.base_dir = base_dir
        self.train = train
        self.transform = transform
        self.noise_level = noise_level
        self.patch_size = patch_size
        self.stride = stride

        # 根据训练/测试选择文件夹
        if train:
            self.clean_dir = os.path.join(base_dir, "train_ground")
            self.noisy_dir = os.path.join(base_dir, "train_image")
        else:
            self.clean_dir = os.path.join(base_dir, "test_ground")
            self.noisy_dir = os.path.join(base_dir, "test_image")

        # 获取所有图像文件
        self.clean_images = glob.glob(os.path.join(self.clean_dir, "*.jpg"))

        # 预计算所有图像块
        self.clean_patches = []
        self.noisy_patches = []

        print(f"正在从 {self.clean_dir} 生成训练图像块...")
        # 限制处理的图像数量以加快速度
        max_images = 10 if train else 5
        for clean_path in self.clean_images[:max_images]:
            try:
                # 加载干净图像
                clean_img = Image.open(clean_path).convert('L')  # 转换为灰度图
                clean_img = np.array(clean_img, dtype=np.float32) / 255.0  # 确保使用float32

                # 尝试加载对应的噪声图像
                img_name = os.path.basename(clean_path)
                noisy_path = os.path.join(self.noisy_dir, img_name)

                if os.path.exists(noisy_path):
                    # 如果存在噪声图像，直接加载
                    noisy_img = Image.open(noisy_path).convert('L')
                    noisy_img = np.array(noisy_img, dtype=np.float32) / 255.0  # 确保使用float32
                else:
                    # 如果不存在，生成高斯噪声
                    noise = np.random.normal(0, self.noise_level / 255.0, clean_img.shape).astype(np.float32)
                    noisy_img = clean_img + noise
                    noisy_img = np.clip(noisy_img, 0, 1)

                # 生成图像块
                H, W = clean_img.shape
                for i in range(0, H - self.patch_size + 1, self.stride):
                    for j in range(0, W - self.patch_size + 1, self.stride):
                        clean_patch = clean_img[i:i + self.patch_size, j:j + self.patch_size]
                        noisy_patch = noisy_img[i:i + self.patch_size, j:j + self.patch_size]

                        self.clean_patches.append(clean_patch)
                        self.noisy_patches.append(noisy_patch)

            except Exception as e:
                print(f"处理图像 {clean_path} 时出错: {e}")

        print(f"生成了 {len(self.clean_patches)} 个训练图像块")

    def __len__(self):
        return len(self.clean_patches)

    def __getitem__(self, idx):
        clean_patch = self.clean_patches[idx]
        noisy_patch = self.noisy_patches[idx]

        # 转换为PyTorch张量，并确保使用float32
        clean_tensor = torch.from_numpy(clean_patch).unsqueeze(0).float()  # 添加通道维度并转换为float32
        noisy_tensor = torch.from_numpy(noisy_patch).unsqueeze(0).float()

        return noisy_tensor, clean_tensor


class BSD68Dataset(Dataset):
    """BSD68验证数据集"""

    def __init__(self, base_dir, transform=None, noise_level=25):
        self.base_dir = base_dir
        self.transform = transform
        self.noise_level = noise_level

        # 获取所有PNG图像文件
        self.image_paths = glob.glob(os.path.join(base_dir, "*.png"))

        # 限制验证图像数量以加快速度
        max_images = 5
        self.image_paths = self.image_paths[:max_images]

        print(f"从 {base_dir} 加载了 {len(self.image_paths)} 张验证图像")

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]

        # 加载干净图像
        clean_img = Image.open(img_path).convert('L')
        clean_array = np.array(clean_img, dtype=np.float32) / 255.0  # 确保使用float32

        # 添加高斯噪声
        noise = np.random.normal(0, self.noise_level / 255.0, clean_array.shape).astype(np.float32)
        noisy_array = clean_array + noise
        noisy_array = np.clip(noisy_array, 0, 1)

        # 转换为PyTorch张量，并确保使用float32
        clean_tensor = torch.from_numpy(clean_array).unsqueeze(0).float()
        noisy_tensor = torch.from_numpy(noisy_array).unsqueeze(0).float()

        return noisy_tensor, clean_tensor, os.path.basename(img_path)


# 2. 构建DnCNN模型
class DnCNN(nn.Module):
    """DnCNN图像去噪模型"""

    def __init__(self, depth=10, n_channels=32, image_channels=1):  # 减小模型复杂度
        super(DnCNN, self).__init__()

        kernel_size = 3
        padding = 1

        # 第一层
        self.first_layer = nn.Conv2d(image_channels, n_channels, kernel_size=kernel_size, padding=padding, bias=False)
        self.relu = nn.ReLU(inplace=True)

        # 中间层
        self.hidden_layers = nn.ModuleList()
        for _ in range(depth - 2):
            self.hidden_layers.append(
                nn.Sequential(
                    nn.Conv2d(n_channels, n_channels, kernel_size=kernel_size, padding=padding, bias=False),
                    nn.BatchNorm2d(n_channels),
                    nn.ReLU(inplace=True)
                )
            )

        # 最后一层
        self.last_layer = nn.Conv2d(n_channels, image_channels, kernel_size=kernel_size, padding=padding, bias=False)

    def forward(self, x):
        # 第一层
        out = self.relu(self.first_layer(x))

        # 中间层
        for layer in self.hidden_layers:
            out = layer(out)

        # 最后一层
        out = self.last_layer(out)

        return out


# 3. 训练函数
def train_model(model, train_loader, val_loader, criterion, optimizer, num_epochs=20):  # 减少训练轮次
    """训练模型"""
    train_losses = []
    val_psnrs = []

    best_psnr = 0.0

    for epoch in range(num_epochs):
        print(f'Epoch {epoch + 1}/{num_epochs}')
        print('-' * 50)

        # 训练阶段
        model.train()
        running_loss = 0.0

        for batch_idx, (noisy_imgs, clean_imgs) in enumerate(train_loader):
            noisy_imgs = noisy_imgs.to(device)
            clean_imgs = clean_imgs.to(device)

            optimizer.zero_grad()

            # 前向传播
            noise_residual = model(noisy_imgs)
            denoised_imgs = noisy_imgs - noise_residual

            # 计算损失
            loss = criterion(denoised_imgs, clean_imgs)

            # 反向传播
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

            # 每20个batch打印一次进度
            if batch_idx % 20 == 0:
                print(f'训练批次 {batch_idx}/{len(train_loader)}, 损失: {loss.item():.6f}')

        epoch_loss = running_loss / len(train_loader)
        train_losses.append(epoch_loss)

        print(f'平均损失: {epoch_loss:.6f}')

        # 验证阶段
        model.eval()
        val_psnr = validate_model(model, val_loader) if val_loader else 0.0
        val_psnrs.append(val_psnr)

        if val_loader:
            print(f'验证集PSNR: {val_psnr:.2f} dB')

        # 保存最佳模型
        if val_psnr > best_psnr:
            best_psnr = val_psnr
            torch.save(model.state_dict(), 'best_dncnn_model.pth')
            print(f'保存最佳模型，验证PSNR: {best_psnr:.2f} dB')

        # 每5个epoch保存一次模型
        if (epoch + 1) % 5 == 0:
            torch.save(model.state_dict(), f'dncnn_epoch_{epoch + 1}.pth')
            print(f'模型已保存为 dncnn_epoch_{epoch + 1}.pth')

    # 保存最终模型
    torch.save(model.state_dict(), 'final_dncnn_model.pth')
    print("最终模型已保存为 'final_dncnn_model.pth'")

    return model, train_losses, val_psnrs


def validate_model(model, val_loader):
    """在验证集上评估模型"""
    model.eval()
    total_psnr = 0.0

    with torch.no_grad():
        for noisy_imgs, clean_imgs, _ in val_loader:
            noisy_imgs = noisy_imgs.to(device)
            clean_imgs = clean_imgs.to(device)

            # 去噪
            noise_residual = model(noisy_imgs)
            denoised_imgs = noisy_imgs - noise_residual

            # 计算PSNR
            batch_psnr = calculate_batch_psnr(denoised_imgs, clean_imgs)
            total_psnr += batch_psnr

    return total_psnr / len(val_loader)


def calculate_batch_psnr(denoised, clean):
    """计算批量的PSNR"""
    mse = torch.mean((denoised - clean) ** 2)
    if mse == 0:
        return float('inf')
    return 20 * torch.log10(1.0 / torch.sqrt(mse)).item()


# 4. 评估和可视化函数
def plot_training_curves(train_losses, val_psnrs, model_name='DnCNN'):
    """绘制训练曲线"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))

    # 损失曲线
    ax1.plot(train_losses, 'b-', linewidth=2)
    ax1.set_title(f'{model_name} - {LABELS["loss_curve"]}', fontsize=14, fontweight='bold')
    ax1.set_xlabel(LABELS['epoch'], fontsize=12)
    ax1.set_ylabel(LABELS['loss'], fontsize=12)
    ax1.grid(True, linestyle='--', alpha=0.7)

    # PSNR曲线
    if val_psnrs and len(val_psnrs) > 0:
        ax2.plot(val_psnrs, 'r-', linewidth=2)
        ax2.set_title(f'{model_name} - 验证集PSNR曲线', fontsize=14, fontweight='bold')
        ax2.set_xlabel(LABELS['epoch'], fontsize=12)
        ax2.set_ylabel('PSNR (dB)', fontsize=12)
        ax2.grid(True, linestyle='--', alpha=0.7)

    plt.suptitle(LABELS['training_curves'], fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig('dncnn_training_curves.png', dpi=300, bbox_inches='tight')
    plt.show()


def denoise_image(model, image_path, noise_level=25):
    """对单张图像进行去噪"""
    model.eval()

    # 加载图像
    original_img = Image.open(image_path).convert('L')  # 转换为灰度图
    original_array = np.array(original_img, dtype=np.float32) / 255.0  # 确保使用float32

    # 添加噪声
    noise = np.random.normal(0, noise_level / 255.0, original_array.shape).astype(np.float32)
    noisy_array = original_array + noise
    noisy_array = np.clip(noisy_array, 0, 1)

    # 转换为PyTorch张量，并确保使用float32
    noisy_tensor = torch.from_numpy(noisy_array).unsqueeze(0).unsqueeze(0).to(device).float()  # [1, 1, H, W]

    with torch.no_grad():
        # 去噪
        noise_residual = model(noisy_tensor)
        denoised_tensor = noisy_tensor - noise_residual
        denoised_array = denoised_tensor.squeeze().cpu().numpy()
        denoised_array = np.clip(denoised_array, 0, 1)

    # 可视化对比
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # 原始图像
    axes[0].imshow(original_array, cmap='gray')
    axes[0].set_title(LABELS['original'], fontsize=12)
    axes[0].axis('off')

    # 噪声图像
    axes[1].imshow(noisy_array, cmap='gray')
    axes[1].set_title(LABELS['noisy'], fontsize=12)
    axes[1].axis('off')

    # 去噪图像
    axes[2].imshow(denoised_array, cmap='gray')
    axes[2].set_title(LABELS['denoised'], fontsize=12)
    axes[2].axis('off')

    plt.suptitle(LABELS['comparison'], fontsize=16, fontweight='bold', y=0.95)
    plt.tight_layout()
    plt.savefig('denoising_comparison.png', dpi=300, bbox_inches='tight')
    plt.show()

    # 计算PSNR
    psnr_value = calculate_psnr(original_array, denoised_array)
    print(f"去噪图像PSNR: {psnr_value:.2f} dB")

    return original_array, noisy_array, denoised_array


def calculate_psnr(original, denoised):
    """计算PSNR值"""
    mse = np.mean((original - denoised) ** 2)
    if mse == 0:
        return float('inf')
    return 20 * np.log10(1.0 / np.sqrt(mse))


# 5. 主函数
def main():
    # 设置随机种子
    torch.manual_seed(42)
    np.random.seed(42)

    # 数据路径 - 根据实际情况修改
    bsd300_dir = './BSD300'  # BSD300数据集根目录
    bsd68_dir = './BSD68'  # BSD68验证集目录

    # 检查目录是否存在
    if not os.path.exists(bsd300_dir):
        print(f"错误: BSD300目录 {bsd300_dir} 不存在")
        print("请确保BSD300数据集包含以下文件夹:")
        print("BSD300/")
        print("├── train_ground/  # 训练集干净图像")
        print("├── train_image/   # 训练集噪声图像")
        print("├── test_ground/   # 测试集干净图像")
        print("└── test_image/    # 测试集噪声图像")
        return

    if not os.path.exists(bsd68_dir):
        print(f"警告: BSD68目录 {bsd68_dir} 不存在，将仅使用训练集")
        bsd68_dir = None

    # 创建训练数据集
    print("准备训练数据...")
    train_dataset = BSD300Dataset(
        base_dir=bsd300_dir,
        train=True,
        noise_level=25,
        patch_size=40,  # 减小图像块大小
        stride=20  # 增加步长以减少图像块数量
    )

    print(f"训练集大小: {len(train_dataset)} 个图像块")

    # 创建验证数据集
    val_dataset = None
    if bsd68_dir and os.path.exists(bsd68_dir):
        val_dataset = BSD68Dataset(
            base_dir=bsd68_dir,
            noise_level=25
        )
        print(f"验证集大小: {len(val_dataset)} 张图像")

    # 创建数据加载器
    batch_size = 5  # 减小批次大小
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)  # 减少工作线程数

    val_loader = None
    if val_dataset:
        val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False, num_workers=0)

    # 初始化模型
    model = DnCNN(depth=10, n_channels=32, image_channels=1)  # 使用更小的模型
    model = model.to(device).float()  # 确保模型使用float32

    # 打印模型结构
    print("\n模型结构:")
    print(model)
    print(f"模型参数数量: {sum(p.numel() for p in model.parameters()):,}")

    # 定义损失函数和优化器
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    # 学习率调度器
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)  # 调整学习率调度

    # 训练模型
    print("\n开始训练...")
    start_time = datetime.now()

    if val_loader:
        model, train_losses, val_psnrs = train_model(
            model, train_loader, val_loader, criterion, optimizer, num_epochs=20  # 减少训练轮次
        )
    else:
        # 如果没有验证集，只记录训练损失
        model, train_losses, _ = train_model(
            model, train_loader, [], criterion, optimizer, num_epochs=20  # 减少训练轮次
        )
        val_psnrs = []

    end_time = datetime.now()
    training_time = end_time - start_time
    print(f"\n训练完成! 总训练时间: {training_time}")

    # 绘制训练曲线
    plot_training_curves(train_losses, val_psnrs)

    # 在测试集上评估模型
    print("\n在测试集上评估模型...")
    test_dataset = BSD300Dataset(
        base_dir=bsd300_dir,
        train=False,
        noise_level=25,
        patch_size=40,  # 减小图像块大小
        stride=20  # 增加步长以减少图像块数量
    )

    # 选择一张测试图像进行可视化
    if len(test_dataset.clean_images) > 0:
        test_image = test_dataset.clean_images[0]  # 使用第一张测试图像
        original, noisy, denoised = denoise_image(model, test_image)

    # 保存完整模型
    torch.save({
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'train_losses': train_losses,
        'val_psnrs': val_psnrs,
        'training_time': str(training_time),
        'training_date': str(datetime.now())
    }, 'final_dncnn_model_complete.pth')
    print("完整模型已保存为 'final_dncnn_model_complete.pth'")


# 6. 加载模型并进行去噪的函数
def load_and_denoise(model_path, image_path, noise_level=25):
    """加载训练好的模型并进行图像去噪"""
    # 初始化模型
    model = DnCNN(depth=10, n_channels=32, image_channels=1)
    model = model.to(device).float()  # 确保模型使用float32

    # 加载模型权重
    checkpoint = torch.load(model_path, map_location=device)
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"模型加载成功!")
        if 'training_time' in checkpoint:
            print(f"训练时间: {checkpoint['training_time']}")
    else:
        model.load_state_dict(checkpoint)

    # 进行去噪
    original, noisy, denoised = denoise_image(model, image_path, noise_level)

    return original, noisy, denoised


# 7. 批量处理函数
def batch_denoise(model_path, input_dir, output_dir, noise_level=25):
    """批量处理图像去噪"""
    # 初始化模型
    model = DnCNN(depth=10, n_channels=32, image_channels=1)
    model = model.to(device).float()  # 确保模型使用float32

    # 加载模型权重
    checkpoint = torch.load(model_path, map_location=device)
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)

    model.eval()

    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)

    # 获取所有图像文件
    image_paths = glob.glob(os.path.join(input_dir, "*.jpg")) + \
                  glob.glob(os.path.join(input_dir, "*.png")) + \
                  glob.glob(os.path.join(input_dir, "*.bmp"))

    # 限制处理图像数量
    max_images = 5
    image_paths = image_paths[:max_images]

    print(f"开始批量处理 {len(image_paths)} 张图像...")

    for i, img_path in enumerate(image_paths):
        try:
            # 加载图像
            original_img = Image.open(img_path).convert('L')
            original_array = np.array(original_img, dtype=np.float32) / 255.0  # 确保使用float32

            # 添加噪声
            noise = np.random.normal(0, noise_level / 255.0, original_array.shape).astype(np.float32)
            noisy_array = original_array + noise
            noisy_array = np.clip(noisy_array, 0, 1)

            # 转换为PyTorch张量，并确保使用float32
            noisy_tensor = torch.from_numpy(noisy_array).unsqueeze(0).unsqueeze(0).to(device).float()

            with torch.no_grad():
                # 去噪
                noise_residual = model(noisy_tensor)
                denoised_tensor = noisy_tensor - noise_residual
                denoised_array = denoised_tensor.squeeze().cpu().numpy()
                denoised_array = np.clip(denoised_array, 0, 1)

            # 保存去噪图像
            denoised_img = Image.fromarray((denoised_array * 255).astype(np.uint8))
            output_path = os.path.join(output_dir, f"denoised_{os.path.basename(img_path)}")
            denoised_img.save(output_path)

            print(f"处理完成: {i + 1}/{len(image_paths)} - {output_path}")

        except Exception as e:
            print(f"处理图像 {img_path} 时出错: {e}")

    print("批量处理完成!")


if __name__ == "__main__":
    main()

    # 示例：使用训练好的模型进行去噪
    if os.path.exists('best_dncnn_model.pth'):
        print("\n使用训练好的模型进行去噪示例:")
        # 替换为您的测试图像路径
        # load_and_denoise('best_dncnn_model.pth', 'path_to_your_test_image.jpg')

        # 批量处理示例
        # batch_denoise('best_dncnn_model.pth', 'input_images/', 'output_denoised/')