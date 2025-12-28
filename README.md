使用YOLOv8进行船舶检测和McShips船舶数据集，标签为xml格式，7996张，两类标签民用“civilianship“和军舰“warship“。用边界框和船级标签注释。
@[toc]


![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/eb80bd475d0c4e069482b11c654688c9.png)
McShips船舶数据集，标签为xml文件格式，可用于yolo系列算法，旨在进行船舶检测和细粒度分类。。一共有7996张图像，两类标签民用船舶"civilianship"和军舰"warship"。每个图像都用边界框和船级标签仔细注释。![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/183ab257ed4343898c6364fe4f661f6c.png)
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/a3cc86460ff646e68b303d048343021a.png)
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/c474bd869f6545b7ae92c4afcb220ac4.png)
好的，针对McShips船舶数据集，我们将详细介绍如何将其转换为YOLO格式，并使用YOLOv8进行船舶检测和细粒度分类。McShips数据集包含7996张图像，标签为XML文件格式，分为两类：民用船舶（`civilianship`）和军舰（`warship`）。每个图像都用边界框和船级标签仔细注释。

### 1. 环境准备

首先，确保你已经安装了必要的库和工具。你可以使用以下命令安装所需的库：

```bash
pip install torch torchvision
pip install opencv-python
pip install xml.etree.ElementTree
pip install pandas
pip install matplotlib
pip install ultralytics
```

### 2. 数据准备

假设你的数据集目录结构如下：

```
mcships/
├── images/
│   ├── train/
│   └── val/
├── annotations/
│   ├── train/
│   └── val/
```

每个图像文件和对应的标签文件都以相同的文件名命名，例如 `0001.jpg` 和 `0001.xml`。

### 3. 转换XML标签为YOLO格式

我们需要编写一个脚本来将XML标签文件转换为YOLO格式的标签文件。YOLO格式的标签文件是一个文本文件，每行表示一个边界框，格式为：

```
class_index x_center y_center width height
```

其中，`x_center`、`y_center`、`width`和`height`都是相对于图像宽度和高度的归一化值。

```python
import os
import xml.etree.ElementTree as ET
import cv2

def convert_xml_to_yolo(xml_file, img_file, output_dir):
    tree = ET.parse(xml_file)
    root = tree.getroot()

    # 读取图像尺寸
    img = cv2.imread(img_file)
    img_height, img_width = img.shape[:2]

    # 创建YOLO格式的标签文件
    yolo_file = os.path.join(output_dir, os.path.splitext(os.path.basename(xml_file))[0] + '.txt')
    with open(yolo_file, 'w') as f:
        for obj in root.findall('object'):
            class_name = obj.find('name').text
            if class_name == 'civilianship':
                class_index = 0
            elif class_name == 'warship':
                class_index = 1
            else:
                continue

            bndbox = obj.find('bndbox')
            xmin = int(bndbox.find('xmin').text)
            ymin = int(bndbox.find('ymin').text)
            xmax = int(bndbox.find('xmax').text)
            ymax = int(bndbox.find('ymax').text)

            # 计算归一化的中心点和宽高
            x_center = (xmin + xmax) / 2.0 / img_width
            y_center = (ymin + ymax) / 2.0 / img_height
            width = (xmax - xmin) / img_width
            height = (ymax - ymin) / img_height

            # 写入YOLO格式的标签文件
            f.write(f"{class_index} {x_center} {y_center} {width} {height}\n")

# 数据集路径
image_dir_train = 'mcships/images/train'
image_dir_val = 'mcships/images/val'
annotation_dir_train = 'mcships/annotations/train'
annotation_dir_val = 'mcships/annotations/val'
output_dir_train = 'mcships/labels/train'
output_dir_val = 'mcships/labels/val'

os.makedirs(output_dir_train, exist_ok=True)
os.makedirs(output_dir_val, exist_ok=True)

# 转换训练集标签
for xml_file in os.listdir(annotation_dir_train):
    if xml_file.endswith('.xml'):
        img_file = os.path.join(image_dir_train, os.path.splitext(xml_file)[0] + '.jpg')
        convert_xml_to_yolo(os.path.join(annotation_dir_train, xml_file), img_file, output_dir_train)

# 转换验证集标签
for xml_file in os.listdir(annotation_dir_val):
    if xml_file.endswith('.xml'):
        img_file = os.path.join(image_dir_val, os.path.splitext(xml_file)[0] + '.jpg')
        convert_xml_to_yolo(os.path.join(annotation_dir_val, xml_file), img_file, output_dir_val)
```

### 4. 创建数据配置文件

创建一个名为`mcships.yaml`的文件，内容如下：

```yaml
# McShips Dataset Configuration

# Path to the dataset directory
path: ./mcships

# Training and validation image directories
train: images/train
val: images/val

# Training and validation label directories
train_labels: labels/train
val_labels: labels/val

# Number of classes
nc: 2

# Class names
names:
  0: civilianship
  1: warship
```

### 5. 训练模型

使用YOLOv8进行目标检测任务训练，可以使用以下命令：

```bash
yolo detect train data=mcships.yaml model=yolov8n.pt epochs=100 imgsz=512
```

解释：
- `data=mcships.yaml`: 指定数据配置文件。
- `model=yolov8n.pt`: 使用预训练的YOLOv8检测模型（`yolov8n`）。你可以选择其他大小的模型，如`yolov8s`、`yolov8m`、`yolov8l`或`yolov8x`。
- `epochs=100`: 训练的轮数。
- `imgsz=512`: 图像的尺寸。

### 6. 评估模型

训练完成后，可以使用以下命令来评估模型在验证集上的性能：

```bash
yolo detect val data=mcships.yaml model=runs/detect/train/weights/best.pt imgsz=512
```

解释：
- `data=mcships.yaml`: 指定数据配置文件。
- `model=runs/detect/train/weights/best.pt`: 指定训练过程中保存的最佳模型权重文件。
- `imgsz=512`: 图像的尺寸。

### 7. 可视化预测结果

使用以下Python代码来可视化模型的预测结果：

```python
import cv2
import torch
from ultralytics import YOLO

# 加载模型
model = YOLO('runs/detect/train/weights/best.pt')

# 读取图像
image_path = 'mcships/images/val/0001.jpg'
image = cv2.imread(image_path)

# 进行预测
results = model(image)

# 可视化预测结果
for result in results:
    boxes = result.boxes.xyxy
    confidences = result.boxes.conf
    class_ids = result.boxes.cls

    for box, conf, class_id in zip(boxes, confidences, class_ids):
        x1, y1, x2, y2 = map(int, box)
        label = model.names[int(class_id)]
        confidence = float(conf)

        # 绘制边界框
        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
        text = f'{label}: {confidence:.2f}'
        cv2.putText(image, text, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

# 显示图像
cv2.imshow('Detection Prediction', image)
cv2.waitKey(0)
cv2.destroyAllWindows()
```



```


