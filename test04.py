import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, random_split
import torchvision.transforms as transforms
from PIL import Image
import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns
import cv2
from datetime import datetime


# 设置中文字体
def setup_chinese_font():
    """设置中文字体"""
    try:
        plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'SimSun', 'KaiTi']
        plt.rcParams['axes.unicode_minus'] = False
        print("✓ 中文字体设置成功")
        return True
    except:
        print("⚠ 中文字体设置失败，使用英文标签")
        return False


# 应用字体设置
font_available = setup_chinese_font()

# 根据字体可用性设置标签
if font_available:
    CLASS_NAMES = ['非人脸', '人脸']
    LABELS = {
        'training_curves': '人脸检测模型训练过程',
        'loss_curve': '训练和验证损失曲线',
        'accuracy_curve': '训练和验证准确率曲线',
        'confusion_matrix': '人脸检测混淆矩阵',
        'sample_predictions': '预测样本示例',
        'epoch': '训练轮次',
        'loss': '损失值',
        'accuracy': '准确率',
        'true_label': '真实标签',
        'pred_label': '预测标签'
    }
else:
    CLASS_NAMES = ['Non-face', 'Face']
    LABELS = {
        'training_curves': 'Face Detection Model Training Process',
        'loss_curve': 'Training and Validation Loss',
        'accuracy_curve': 'Training and Validation Accuracy',
        'confusion_matrix': 'Face Detection Confusion Matrix',
        'sample_predictions': 'Prediction Samples',
        'epoch': 'Epoch',
        'loss': 'Loss',
        'accuracy': 'Accuracy',
        'true_label': 'True Label',
        'pred_label': 'Predicted Label'
    }

# 设置设备
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"使用设备: {device}")


# 1. 数据预处理和加载
class FaceDataset(Dataset):
    def __init__(self, data_dir, transform=None):
        """
        人脸检测数据集类
        Args:
            data_dir: 数据目录路径
            transform: 数据预处理变换
        """
        self.data_dir = data_dir
        self.transform = transform
        self.images = []
        self.labels = []

        # 标签映射：faces->1 (人脸), 1->0 (非人脸)
        label_mapping = {'faces': 1, '1': 0}

        # 遍历目录加载图片和标签
        for label_name, label_value in label_mapping.items():
            class_dir = os.path.join(data_dir, label_name)
            if os.path.exists(class_dir):
                for img_name in os.listdir(class_dir):
                    if img_name.endswith(('.jpg', '.jpeg', '.png')):
                        self.images.append(os.path.join(class_dir, img_name))
                        self.labels.append(label_value)
            else:
                print(f"警告: 目录 {class_dir} 不存在")

        print(f"从 {data_dir} 加载了 {len(self.images)} 张图像")

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_path = self.images[idx]
        label = self.labels[idx]

        try:
            # 加载图像
            image = Image.open(img_path).convert('RGB')

            if self.transform:
                image = self.transform(image)

            return image, label
        except Exception as e:
            print(f"加载图像 {img_path} 时出错: {e}")
            # 返回一个黑色图像作为占位符
            placeholder = torch.zeros(3, 128, 128) if self.transform else Image.new('RGB', (128, 128))
            return placeholder, label


# 数据预处理变换
train_transform = transforms.Compose([
    transforms.Resize((128, 128)),  # 调整图像大小
    transforms.RandomHorizontalFlip(p=0.5),  # 随机水平翻转
    transforms.RandomRotation(10),  # 随机旋转
    transforms.ColorJitter(brightness=0.2, contrast=0.2),  # 颜色抖动
    transforms.ToTensor(),  # 转换为张量
    transforms.Normalize(mean=[0.485, 0.456, 0.406],  # 标准化
                         std=[0.229, 0.224, 0.225])
])

val_transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])


# 2. 构建深度学习模型
class FaceDetectionCNN(nn.Module):
    """人脸检测CNN模型"""

    def __init__(self, num_classes=2):
        super(FaceDetectionCNN, self).__init__()

        # 特征提取层
        self.features = nn.Sequential(
            # 第一卷积块
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout(0.25),

            # 第二卷积块
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout(0.25),

            # 第三卷积块
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout(0.25),
        )

        # 分类器
        self.classifier = nn.Sequential(
            nn.Linear(128 * 16 * 16, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x


# 3. 训练函数
def train_model(model, train_loader, val_loader, criterion, optimizer, scheduler=None, num_epochs=30):
    """训练模型"""
    train_losses = []
    val_losses = []
    train_accs = []
    val_accs = []

    best_acc = 0.0

    for epoch in range(num_epochs):
        print(f'Epoch {epoch + 1}/{num_epochs}')
        print('-' * 50)

        # 训练阶段
        model.train()
        running_loss = 0.0
        running_corrects = 0

        for batch_idx, (inputs, labels) in enumerate(train_loader):
            inputs = inputs.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            running_loss += loss.item() * inputs.size(0)
            running_corrects += torch.sum(preds == labels.data)

            # 每50个batch打印一次进度
            if batch_idx % 50 == 0:
                print(f'训练批次 {batch_idx}/{len(train_loader)}, 损失: {loss.item():.4f}')

        if scheduler:
            scheduler.step()

        epoch_loss = running_loss / len(train_loader.dataset)
        epoch_acc = running_corrects.double() / len(train_loader.dataset)

        train_losses.append(epoch_loss)
        train_accs.append(epoch_acc.cpu())

        # 验证阶段
        model.eval()
        val_running_loss = 0.0
        val_running_corrects = 0

        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs = inputs.to(device)
                labels = labels.to(device)

                outputs = model(inputs)
                _, preds = torch.max(outputs, 1)
                loss = criterion(outputs, labels)

                val_running_loss += loss.item() * inputs.size(0)
                val_running_corrects += torch.sum(preds == labels.data)

        val_epoch_loss = val_running_loss / len(val_loader.dataset)
        val_epoch_acc = val_running_corrects.double() / len(val_loader.dataset)

        val_losses.append(val_epoch_loss)
        val_accs.append(val_epoch_acc.cpu())

        print(f'训练损失: {epoch_loss:.4f}, 训练准确率: {epoch_acc:.4f}')
        print(f'验证损失: {val_epoch_loss:.4f}, 验证准确率: {val_epoch_acc:.4f}')

        # 保存最佳模型
        if val_epoch_acc > best_acc:
            best_acc = val_epoch_acc
            torch.save(model.state_dict(), 'best_face_detection_model.pth')
            print(f'保存最佳模型，验证准确率: {best_acc:.4f}')

    # 训练结束后加载最佳模型
    model.load_state_dict(torch.load('best_face_detection_model.pth'))
    return model, train_losses, val_losses, train_accs, val_accs


# 4. 评估和可视化函数
def plot_training_curves(train_losses, val_losses, train_accs, val_accs, model_name='Face Detection CNN'):
    """绘制训练曲线"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))

    # 损失曲线
    ax1.plot(train_losses, 'b-', label='训练损失', linewidth=2)
    ax1.plot(val_losses, 'r-', label='验证损失', linewidth=2)
    ax1.set_title(f'{model_name} - {LABELS["loss_curve"]}', fontsize=14, fontweight='bold')
    ax1.set_xlabel(LABELS['epoch'], fontsize=12)
    ax1.set_ylabel(LABELS['loss'], fontsize=12)
    ax1.legend(fontsize=10)
    ax1.grid(True, linestyle='--', alpha=0.7)

    # 准确率曲线
    ax2.plot([acc.item() for acc in train_accs], 'b-', label='训练准确率', linewidth=2)
    ax2.plot([acc.item() for acc in val_accs], 'r-', label='验证准确率', linewidth=2)
    ax2.set_title(f'{model_name} - {LABELS["accuracy_curve"]}', fontsize=14, fontweight='bold')
    ax2.set_xlabel(LABELS['epoch'], fontsize=12)
    ax2.set_ylabel(LABELS['accuracy'], fontsize=12)
    ax2.legend(fontsize=10)
    ax2.grid(True, linestyle='--', alpha=0.7)

    # 添加整体标题
    plt.suptitle(LABELS['training_curves'], fontsize=16, fontweight='bold', y=1.02)

    plt.tight_layout()
    plt.savefig('face_detection_training_curves.png', dpi=300, bbox_inches='tight')
    plt.show()


def plot_confusion_matrix(model, test_loader, class_names, model_name='Face Detection CNN'):
    """绘制混淆矩阵"""
    model.eval()
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs = inputs.to(device)
            labels = labels.to(device)

            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    # 计算混淆矩阵
    cm = confusion_matrix(all_labels, all_preds)

    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names,
                cbar_kws={'label': '样本数量'})
    plt.title(f'{model_name} - {LABELS["confusion_matrix"]}\n', fontsize=14, fontweight='bold')
    plt.xlabel(LABELS['pred_label'], fontsize=12)
    plt.ylabel(LABELS['true_label'], fontsize=12)
    plt.savefig('face_detection_confusion_matrix.png', dpi=300, bbox_inches='tight')
    plt.show()

    # 打印分类报告
    print("\n分类报告:")
    print(classification_report(all_labels, all_preds, target_names=class_names))


def visualize_sample_predictions(model, test_loader, class_names, num_samples=8):
    """可视化一些样本的预测结果"""
    model.eval()

    # 获取一批测试数据
    data_iter = iter(test_loader)
    images, labels = next(data_iter)

    # 选择要显示的样本
    if num_samples > len(images):
        num_samples = len(images)

    # 进行预测
    with torch.no_grad():
        images = images.to(device)
        outputs = model(images)
        _, preds = torch.max(outputs, 1)
        probabilities = torch.softmax(outputs, dim=1)

    # 创建子图
    fig, axes = plt.subplots(2, 4, figsize=(15, 8))
    axes = axes.ravel()

    for i in range(num_samples):
        # 反标准化图像
        img = images[i].cpu().numpy().transpose((1, 2, 0))
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        img = std * img + mean
        img = np.clip(img, 0, 1)

        # 获取预测结果
        pred_class = class_names[preds[i]]
        true_class = class_names[labels[i]]
        confidence = probabilities[i][preds[i]].item()

        # 设置颜色：正确预测为绿色，错误预测为红色
        color = 'green' if pred_class == true_class else 'red'

        # 显示图像
        axes[i].imshow(img)
        axes[i].set_title(f'真实: {true_class}\n预测: {pred_class}\n置信度: {confidence:.2f}',
                          color=color, fontsize=10)
        axes[i].axis('off')

    plt.suptitle(f'{LABELS["sample_predictions"]}\n(绿色表示正确预测，红色表示错误预测)',
                 fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig('face_detection_sample_predictions.png', dpi=300, bbox_inches='tight')
    plt.show()


def evaluate_model(model, test_loader):
    """评估模型在测试集上的性能"""
    model.eval()
    test_corrects = 0
    total = 0

    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs = inputs.to(device)
            labels = labels.to(device)

            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)

            test_corrects += torch.sum(preds == labels.data)
            total += labels.size(0)

    test_acc = test_corrects.double() / total
    print(f'测试集准确率: {test_acc:.4f}')
    return test_acc


# 5. 主函数
def main():
    # 设置随机种子
    torch.manual_seed(42)
    np.random.seed(42)

    # 数据路径 - 根据face_data文件夹结构调整
    base_dir = 'face_data'
    train_dir = os.path.join(base_dir, 'training_data')  # 训练集路径
    test_dir = os.path.join(base_dir, 'testing_data')  # 测试集路径

    # 检查目录是否存在
    if not os.path.exists(train_dir):
        print(f"错误: 训练目录 {train_dir} 不存在")
        return
    if not os.path.exists(test_dir):
        print(f"错误: 测试目录 {test_dir} 不存在")
        return

    # 创建训练数据集
    train_dataset = FaceDataset(train_dir, transform=train_transform)

    # 划分训练集和验证集 (80% 训练, 20% 验证)
    train_size = int(0.8 * len(train_dataset))
    val_size = len(train_dataset) - train_size
    train_dataset, val_dataset = random_split(train_dataset, [train_size, val_size])

    # 为验证集设置不同的变换（无数据增强）
    val_dataset.dataset = FaceDataset(train_dir, transform=val_transform)

    # 创建测试数据集
    test_dataset = FaceDataset(test_dir, transform=val_transform)

    print(f"训练集大小: {len(train_dataset)}")
    print(f"验证集大小: {len(val_dataset)}")
    print(f"测试集大小: {len(test_dataset)}")

    # 创建数据加载器
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=2)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False, num_workers=2)

    # 初始化模型
    model = FaceDetectionCNN(num_classes=2)
    model = model.to(device)

    # 打印模型结构
    print("\n模型结构:")
    print(model)
    print(f"模型参数数量: {sum(p.numel() for p in model.parameters()):,}")

    # 定义损失函数和优化器
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)

    # 学习率调度器
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)

    # 训练模型
    print("\n开始训练...")
    start_time = datetime.now()
    model, train_losses, val_losses, train_accs, val_accs = train_model(
        model, train_loader, val_loader, criterion, optimizer, scheduler, num_epochs=30
    )
    end_time = datetime.now()
    training_time = end_time - start_time
    print(f"\n训练完成! 总训练时间: {training_time}")

    # 绘制训练曲线
    plot_training_curves(train_losses, val_losses, train_accs, val_accs)

    # 在测试集上评估
    print("\n在测试集上评估最佳模型...")
    test_accuracy = evaluate_model(model, test_loader)

    # 绘制混淆矩阵
    plot_confusion_matrix(model, test_loader, CLASS_NAMES)

    # 可视化样本预测
    visualize_sample_predictions(model, test_loader, CLASS_NAMES)

    # 保存模型
    torch.save({
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'test_accuracy': test_accuracy,
        'training_time': str(training_time),
        'model_architecture': 'FaceDetectionCNN',
        'training_date': str(datetime.now())
    }, 'final_face_detection_model.pth')
    print("模型已保存为 'final_face_detection_model.pth'")


# 6. 推理函数
def predict_image(model, image_path, transform, class_names=CLASS_NAMES):
    """对单张图像进行预测"""
    model.eval()

    # 加载和预处理图像
    image = Image.open(image_path).convert('RGB')
    original_image = image.copy()
    image_tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(image_tensor)
        _, predicted = torch.max(outputs, 1)
        probabilities = torch.softmax(outputs, dim=1)

    predicted_class = class_names[predicted.item()]
    confidence = probabilities[0][predicted.item()].item()

    # 显示图像和预测结果
    plt.figure(figsize=(8, 6))
    plt.imshow(original_image)
    plt.title(f'人脸检测预测结果\n预测: {predicted_class} | 置信度: {confidence:.4f}',
              fontsize=14, fontweight='bold', pad=20)
    plt.axis('off')
    plt.tight_layout()
    plt.show()

    return predicted_class, confidence


# 7. 使用OpenCV进行实时人脸检测
def real_time_face_detection(model, transform, class_names=CLASS_NAMES):
    """使用OpenCV进行实时人脸检测"""
    model.eval()

    # 加载OpenCV的人脸检测器
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

    # 打开摄像头
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("无法打开摄像头")
        return

    print("按 'q' 键退出实时检测")

    while True:
        # 读取帧
        ret, frame = cap.read()
        if not ret:
            print("无法读取帧")
            break

        # 转换为灰度图进行人脸检测
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # 检测人脸
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))

        # 对每个检测到的人脸区域进行分类
        for (x, y, w, h) in faces:
            # 提取人脸区域
            face_roi = frame[y:y + h, x:x + w]

            # 转换为PIL图像并进行预处理
            face_pil = Image.fromarray(cv2.cvtColor(face_roi, cv2.COLOR_BGR2RGB))
            face_tensor = transform(face_pil).unsqueeze(0).to(device)

            # 进行预测
            with torch.no_grad():
                outputs = model(face_tensor)
                _, predicted = torch.max(outputs, 1)
                probability = torch.softmax(outputs, dim=1)[0][predicted.item()].item()

            # 根据预测结果绘制边界框
            label = f"{class_names[predicted.item()]}: {probability:.2f}"
            color = (0, 255, 0) if predicted.item() == 1 else (0, 0, 255)  # 绿色为人脸，红色为非人脸

            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            cv2.putText(frame, label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        # 显示结果
        cv2.imshow('实时人脸检测', frame)

        # 按'q'退出
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # 释放资源
    cap.release()
    cv2.destroyAllWindows()


# 8. 加载模型并进行预测的函数
def load_and_predict(model_path, image_path):
    """加载训练好的模型并进行预测"""
    # 初始化模型
    model = FaceDetectionCNN(num_classes=2)
    model = model.to(device)

    # 加载模型权重
    checkpoint = torch.load(model_path, map_location=device)
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"模型加载成功! 测试准确率: {checkpoint['test_accuracy']:.4f}")
        if 'training_time' in checkpoint:
            print(f"训练时间: {checkpoint['training_time']}")
    else:
        model.load_state_dict(checkpoint)

    # 进行预测
    predicted_class, confidence = predict_image(model, image_path, val_transform)
    print(f'预测结果: {predicted_class}, 置信度: {confidence:.4f}')

    return predicted_class, confidence


if __name__ == "__main__":
    main()

    # 示例：使用训练好的模型进行预测和实时检测
    if os.path.exists('best_face_detection_model.pth'):
        print("\n使用训练好的模型进行预测示例:")
        # 替换为您的测试图像路径
        # load_and_predict('best_face_detection_model.pth', 'path_to_your_test_image.jpg')

        # 实时人脸检测（可选）
        # print("\n启动实时人脸检测...")
        # model = FaceDetectionCNN(num_classes=2)
        # model.load_state_dict(torch.load('best_face_detection_model.pth', map_location=device))
        # model = model.to(device)
        # real_time_face_detection(model, val_transform)