import os
import sys
import subprocess
import zipfile
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
from PIL import Image
from torch.utils.data import Dataset, DataLoader
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms

# ===================== 基础配置（中文+后端） =====================
plt.rcParams['font.sans-serif'] = ['SimHei', 'FangSong', 'DejaVu Sans', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False
plt.switch_backend('Agg')


# ===================== 关键修复：Kaggle 下载流程（Windows 适配，避免认证冲突） =====================
def install_package(package):
    """自动安装缺失包，适配 Windows 环境"""
    subprocess.check_call([
        sys.executable, "-m", "pip", "install", "--upgrade", package,
        "--user"  # Windows 下避免权限问题，安装到用户目录
    ])


def check_kaggle_env():
    """分步检查 Kaggle 环境：先装包，再查 JSON，避免认证冲突"""
    # 步骤1：检查并安装 Kaggle 包（不立即导入，避免自动认证）
    try:
        import kaggle
    except ImportError:
        print("未检测到 kaggle 包，正在自动安装（Windows 专属配置）...")
        install_package("kaggle")
        print("kaggle 包安装完成！")
        # 安装后不立即导入，先引导配置 JSON
        return False  # 标记为“未完成配置”

    # 步骤2：检查 kaggle.json 是否存在（Windows 具体路径）
    user_home = os.path.expanduser("~")  # Windows 下返回 C:\Users\danyu
    kaggle_config_dir = os.path.join(user_home, ".kaggle")
    kaggle_json_path = os.path.join(kaggle_config_dir, "kaggle.json")

    if not os.path.exists(kaggle_json_path):
        print(f"\n===== 请完成 3 步配置（仅需1分钟） =====")
        print("步骤1：浏览器打开 Kaggle 官网并登录：https://www.kaggle.com/")
        print("步骤2：点击右上角头像 → Account → 下拉找到「API」栏 → 点击「Create New API Token」")
        print("步骤3：自动下载 kaggle.json 文件，将其复制到以下文件夹：")
        print(f"       {kaggle_config_dir}")  # 直接显示用户的具体路径（C:\Users\danyu\.kaggle）
        print("       （如果 .kaggle 文件夹不存在，手动新建一个即可）")
        print("\n配置完成后，重新运行本程序！")
        exit(1)

    # 步骤3：验证配置有效性（避免 JSON 损坏）
    try:
        import kaggle
        # 测试 API 连通性（静默测试，不输出冗余信息）
        subprocess.check_output(
            ["kaggle", "datasets", "list", "-s", "voc2012"],
            stderr=subprocess.STDOUT,
            shell=True  # Windows 下必须加 shell=True，否则命令执行失败
        )
        print("Kaggle 环境配置成功！")
        return True
    except Exception as e:
        print(f"Kaggle 配置验证失败：{str(e)}")
        print("解决方案：")
        print("1. 检查 kaggle.json 文件是否完整（打开后有 username 和 key 两个字段）")
        print("2. 重新生成 API Token 并替换 kaggle.json")
        print("3. 确保复制路径正确：", kaggle_config_dir)
        exit(1)


def download_kaggle_voc2012(save_dir='./Kaggle_VOC2012', dataset_id='huanghanchina/pascal-voc-2012'):
    """Windows 专属：自动下载解压 Kaggle VOC2012 数据集"""
    # 先完成 Kaggle 环境配置
    if not check_kaggle_env():
        # 若刚安装完包，退出让用户配置 JSON 后重新运行
        exit(1)

    # 创建保存目录（Windows 路径兼容）
    os.makedirs(save_dir, exist_ok=True)
    save_dir = os.path.abspath(save_dir)  # 转为绝对路径，避免空格问题
    print(f"\n开始下载 Kaggle VOC2012 数据集（约2GB）...")
    print(f"保存路径：{save_dir}")

    # 下载命令（Windows 专属：加 shell=True，指定编码避免中文乱码）
    try:
        download_cmd = [
            "kaggle", "datasets", "download", "-d", dataset_id,
            "--force", "--unzip", "-p", save_dir
        ]
        # 显示进度（Windows 下捕获命令输出）
        with tqdm(total=100, desc="下载+解压进度") as pbar:
            process = subprocess.Popen(
                download_cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                shell=True,
                encoding='gbk'  # 适配 Windows 命令行编码
            )
            for line in process.stdout:
                pbar.update(2)
                if "Downloaded" in line or "Unzipping" in line:
                    pbar.update(20)
            process.wait()

        if process.returncode != 0:
            raise Exception("下载命令执行失败")

    except Exception as e:
        print(f"下载失败：{str(e)}")
        print("\nWindows 专属备选方案：")
        print("1. 手动打开链接：https://www.kaggle.com/huanghanchina/pascal-voc-2012")
        print("2. 登录后点击 Download 下载 ZIP 包")
        print("3. 解压到任意文件夹，然后输入路径")
        manual_path = input("请输入手动解压后的数据集根路径（示例：D:/Kaggle_VOC2012）：").strip()
        save_dir = manual_path

    # 验证数据集完整性
    required_folders = ["JPEGImages", "SegmentationClass", "ImageSets/Segmentation"]
    for folder in required_folders:
        folder_path = os.path.join(save_dir, folder)
        if not os.path.exists(folder_path):
            raise Exception(f"数据集不完整：未找到 {folder} 文件夹，请重新下载解压")

    print(f"数据集下载解压完成！路径：{save_dir}")
    return save_dir


# ===================== 核心执行：下载数据集 =====================
voc_root = download_kaggle_voc2012()

# ===================== 以下部分与之前一致，无需修改 =====================
classes = ['background', 'aeroplane', 'bicycle', 'bird', 'boat', 'bottle', 'bus', 'car', 'cat', 'chair', 'cow',
           'diningtable', 'dog', 'horse', 'motorbike', 'person', 'potted plant', 'sheep', 'sofa', 'train', 'tv/monitor']
colormap = [[0, 0, 0], [128, 0, 0], [0, 128, 0], [128, 128, 0], [0, 0, 128], [128, 0, 128], [0, 128, 128],
            [128, 128, 128],
            [64, 0, 0], [192, 0, 0], [64, 128, 0], [192, 128, 0], [64, 0, 128], [192, 0, 128], [64, 128, 128],
            [192, 128, 128],
            [0, 64, 0], [128, 64, 0], [0, 192, 0], [128, 192, 0], [0, 64, 128]]

cm2lbl = np.zeros(256 ** 3)
for i, cm in enumerate(colormap):
    cm2lbl[((cm[0] * 256 + cm[1]) * 256 + cm[2])] = i


def imagelabel(image, colormap=colormap):
    image = np.array(image, dtype="int64")
    return cm2lbl[(image[:, :, 0] * 256 + image[:, :, 1]) * 256 + image[:, :, 2]].astype(np.int64)


def random_crop(img, label, crop_h, crop_w):
    img_w, img_h = img.size
    left = np.random.randint(0, img_w - crop_w)
    top = np.random.randint(0, img_h - crop_h)
    right = left + crop_w
    bottom = top + crop_h
    img_cropped = img.crop((left, top, right, bottom))
    label_cropped = label.crop((left, top, right, bottom))
    return img_cropped, label_cropped


def read_image_path(root, split='train'):
    split_file = os.path.join(root, 'ImageSets', 'Segmentation', f'{split}.txt')
    with open(split_file, 'r') as f:
        names = [line.strip() for line in f]
    img_paths = [os.path.join(root, 'JPEGImages', f'{name}.jpg') for name in names]
    label_paths = [os.path.join(root, 'SegmentationClass', f'{name}.png') for name in names]
    return img_paths, label_paths


class VOC2012Dataset(Dataset):
    def __init__(self, root, split='train', crop_h=320, crop_w=480, transform=None):
        self.root = root
        self.split = split
        self.crop_h = crop_h
        self.crop_w = crop_w
        self.transform = transform
        self.img_paths, self.label_paths = read_image_path(root, split)
        self._filter_invalid_images()

    def _filter_invalid_images(self):
        valid_indices = []
        for i, (img_path, label_path) in enumerate(zip(self.img_paths, self.label_paths)):
            try:
                img = Image.open(img_path)
                if img.size[0] >= self.crop_w and img.size[1] >= self.crop_h:
                    valid_indices.append(i)
            except:
                continue
        self.img_paths = [self.img_paths[i] for i in valid_indices]
        self.label_paths = [self.label_paths[i] for i in valid_indices]

    def __getitem__(self, idx):
        img = Image.open(self.img_paths[idx]).convert('RGB')
        label = Image.open(self.label_paths[idx]).convert('RGB')

        if self.split == 'train':
            img, label = random_crop(img, label, self.crop_h, self.crop_w)

        if self.transform:
            img = self.transform(img)

        label = imagelabel(label)
        label = torch.from_numpy(label).long()

        return img, label

    def __len__(self):
        return len(self.img_paths)


# 数据预处理管道
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# 创建DataLoader
crop_h, crop_w = 320, 480
train_dataset = VOC2012Dataset(voc_root, split='train', crop_h=crop_h, crop_w=crop_w, transform=transform)
val_dataset = VOC2012Dataset(voc_root, split='val', crop_h=crop_h, crop_w=crop_w, transform=transform)

train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True, num_workers=0,
                          pin_memory=True)  # Windows 下 num_workers=0 避免多进程错误
val_loader = DataLoader(val_dataset, batch_size=4, shuffle=False, num_workers=0, pin_memory=True)

print(f"训练集样本数：{len(train_dataset)}")
print(f"验证集样本数：{len(val_dataset)}")


# FCN-8s模型
class FCN8s(nn.Module):
    def __init__(self, num_classes=21):
        super(FCN8s, self).__init__()
        vgg = models.vgg19(pretrained=True).features
        self.feat1 = vgg[:4]
        self.feat2 = vgg[4:9]
        self.feat3 = vgg[9:18]
        self.feat4 = vgg[18:27]
        self.feat5 = vgg[27:36]

        self.fc6 = nn.Conv2d(512, 4096, kernel_size=7, padding=3)
        self.fc7 = nn.Conv2d(4096, 4096, kernel_size=1)
        self.fc8 = nn.Conv2d(4096, num_classes, kernel_size=1)

        self.upsample1 = nn.ConvTranspose2d(num_classes, num_classes, kernel_size=2, stride=2)
        self.upsample2 = nn.ConvTranspose2d(num_classes, num_classes, kernel_size=2, stride=2)
        self.upsample3 = nn.ConvTranspose2d(num_classes, num_classes, kernel_size=8, stride=8)

        self.score3 = nn.Conv2d(256, num_classes, kernel_size=1)
        self.score4 = nn.Conv2d(512, num_classes, kernel_size=1)

        self.relu = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(p=0.5)

    def forward(self, x):
        x1 = self.feat1(x)
        x2 = self.feat2(x1)
        x3 = self.feat3(x2)
        x4 = self.feat4(x3)
        x5 = self.feat5(x4)

        x = self.relu(self.fc6(x5))
        x = self.dropout(x)
        x = self.relu(self.fc7(x))
        x = self.dropout(x)
        x = self.fc8(x)

        x = self.upsample1(x)
        x += self.score4(x4)
        x = self.upsample2(x)
        x += self.score3(x3)
        x = self.upsample3(x)

        return x


# 初始化模型
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = FCN8s(num_classes=21).to(device)
print(f"模型部署在：{device}")

# 损失函数和优化器
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
num_epochs = 30


# 模型训练
def train_model(model, train_loader, val_loader, criterion, optimizer, num_epochs, device):
    train_losses = []
    val_losses = []

    for epoch in range(num_epochs):
        model.train()
        train_loss = 0.0
        for images, labels in tqdm(train_loader, desc=f'Epoch {epoch + 1}/{num_epochs} (训练)'):
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * images.size(0)

        train_loss /= len(train_loader.dataset)
        train_losses.append(train_loss)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for images, labels in tqdm(val_loader, desc=f'Epoch {epoch + 1}/{num_epochs} (验证)'):
                images = images.to(device)
                labels = labels.to(device)

                outputs = model(images)
                loss = criterion(outputs, labels)

                val_loss += loss.item() * images.size(0)

        val_loss /= len(val_loader.dataset)
        val_losses.append(val_loss)

        print(f'Epoch [{epoch + 1}/{num_epochs}], 训练损失: {train_loss:.4f}, 验证损失: {val_loss:.4f}')

    return model, train_losses, val_losses


# 开始训练
model, train_losses, val_losses = train_model(
    model=model,
    train_loader=train_loader,
    val_loader=val_loader,
    criterion=criterion,
    optimizer=optimizer,
    num_epochs=num_epochs,
    device=device
)

# 保存模型
torch.save(model.state_dict(), 'fcn8s_voc2012_kaggle_windows.pth')
print("模型已保存为：fcn8s_voc2012_kaggle_windows.pth")

# 结果可视化
plt.figure(figsize=(10, 5))
plt.plot(range(1, num_epochs + 1), train_losses, label='训练损失', linewidth=2, color='#1f77b4')
plt.plot(range(1, num_epochs + 1), val_losses, label='验证损失', linewidth=2, color='#ff7f0e')
plt.xlabel('训练轮次', fontsize=12)
plt.ylabel('损失值', fontsize=12)
plt.title('FCN-8s 训练与验证损失曲线', fontsize=14, fontweight='bold')
plt.legend(fontsize=11)
plt.grid(True, alpha=0.3)
plt.savefig('loss_curve_kaggle_windows.png', dpi=300, bbox_inches='tight')
plt.close()
print("损失曲线已保存为：loss_curve_kaggle_windows.png")


# 辅助函数
def inv_normalize(img_tensor):
    mean = torch.tensor([0.485, 0.456, 0.406]).to(device)
    std = torch.tensor([0.229, 0.224, 0.225]).to(device)
    img_tensor = img_tensor * std.unsqueeze(1).unsqueeze(2) + mean.unsqueeze(1).unsqueeze(2)
    return img_tensor.clamp(0, 1).cpu().permute(1, 2, 0).numpy()


def label_to_rgb(label_tensor, colormap=colormap):
    label_np = label_tensor.cpu().numpy()
    h, w = label_np.shape
    rgb_img = np.zeros((h, w, 3), dtype=np.uint8)
    for i in range(h):
        for j in range(w):
            rgb_img[i, j] = colormap[label_np[i, j]]
    return rgb_img


# 分割结果对比
model.eval()
with torch.no_grad():
    for images, labels in val_loader:
        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)
        preds = torch.argmax(outputs, dim=1)

        fig, axes = plt.subplots(3, 4, figsize=(20, 15))
        fig.suptitle('FCN-8s 语义分割结果对比（Kaggle数据集+Windows适配）', fontsize=16, fontweight='bold')

        for i in range(4):
            axes[0, i].imshow(inv_normalize(images[i]))
            axes[0, i].set_title('原始图像', fontsize=12)
            axes[0, i].axis('off')

            axes[1, i].imshow(label_to_rgb(labels[i]))
            axes[1, i].set_title('真实标签', fontsize=12)
            axes[1, i].axis('off')

            axes[2, i].imshow(label_to_rgb(preds[i]))
            axes[2, i].set_title('预测结果', fontsize=12)
            axes[2, i].axis('off')

        plt.tight_layout()
        plt.savefig('segmentation_results_kaggle_windows.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("分割结果对比图已保存为：segmentation_results_kaggle_windows.png")
        break

print("\n实验完成！生成的文件清单：")
print("1. 模型权重文件：fcn8s_voc2012_kaggle_windows.pth")
print("2. 损失变化曲线：loss_curve_kaggle_windows.png")
print("3. 分割结果对比：segmentation_results_kaggle_windows.png")