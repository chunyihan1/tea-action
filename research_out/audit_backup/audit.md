# 数据集审计报告

- 数据根目录：`D:\tea-action\training\datasets\tea_leaf_disease\tea_disease_dataset`
- data.yaml：`D:\tea-action\training\datasets\tea_leaf_disease\tea_disease_dataset\data.yaml`
- 哈希方法：pHash-64 (32x32 DCT, low-freq 8x8, vs median)；近重复阈值：Hamming ≤ 8
- 生成时间：2026-12-06T22:35:35

## 1. 划分概览

| Split | 图片数 | 标签文件 | 标注框 | 无标签图片 | 孤儿标签 | 非法标签行 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| train | 7260 | 7260 | 9624 | 0 | 0 | 0 |
| valid | 784 | 784 | 1042 | 0 | 0 | 0 |
| test | 1547 | 1547 | 2146 | 0 | 0 | 0 |

## 2. 类别实例分布

| 类别 | train | valid | test | 合计 |
| --- | ---: | ---: | ---: | ---: |
| Black rot of tea | 92 | 6 | 30 | 128 |
| Brown blight of tea | 4 | 0 | 4 | 8 |
| Leaf rust of tea | 2749 | 280 | 616 | 3645 |
| Red Spider infested tea leaf | 735 | 75 | 212 | 1022 |
| Tea Mosquito bug infested leaf | 5501 | 585 | 1168 | 7254 |
| Tea leaf | 299 | 57 | 71 | 427 |
| White spot of tea | 240 | 39 | 45 | 324 |
| disease | 4 | 0 | 0 | 4 |
| **合计** | 9624 | 1042 | 2146 | 12812 |

## 3. 图像尺寸统计（像素）

| Split | 宽 min | 宽 median | 宽 max | 高 min | 高 median | 高 max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| train | 640 | 640.0 | 640 | 640 | 640.0 | 640 |
| valid | 640 | 640.0 | 640 | 640 | 640.0 | 640 |
| test | 640 | 640.0 | 640 | 640 | 640.0 | 640 |

## 4. train / valid 近重复检测

| 指标 | 数值 |
| --- | ---: |
| 近重复配对数（Hamming ≤ 8） | 5809 |
| 可匹配到 train 近重复的 valid 图片 | 577 / 784 |
| 泄漏率（valid 中被 train 覆盖的比例） | 73.6% |
| 匹配图片的平均最小距离 | 4.52 |

### 泄漏最严重的前 20 对

| # | valid 图片 | train 图片 | Hamming 距离 |
| ---: | --- | --- | ---: |
| 1 | IMG_1321_JPG_jpg.rf.6b82ceabc924c4e3afa5e4441580659b.jpg | IMG_1320_JPG_jpg.rf.b8d834c0950a202b264d49f9212619dc.jpg | 0 |
| 2 | IMG_1321_JPG_jpg.rf.6b82ceabc924c4e3afa5e4441580659b.jpg | IMG_1320_JPG_jpg.rf.f756f73c16b770e6f45e569385b6c7fd.jpg | 0 |
| 3 | IMG_1321_JPG_jpg.rf.8d02aada54229137d5c97ffca0d4de93.jpg | IMG_1319_JPG_jpg.rf.80ef24af4b11ed699dcbe629645d108a.jpg | 0 |
| 4 | IMG_1321_JPG_jpg.rf.8d02aada54229137d5c97ffca0d4de93.jpg | IMG_1319_JPG_jpg.rf.dcb2873a4a8a5a1d2a5448463735a733.jpg | 0 |
| 5 | IMG_1321_JPG_jpg.rf.8d02aada54229137d5c97ffca0d4de93.jpg | IMG_1319_JPG_jpg.rf.ee938958d43f251188f700af0aa93c45.jpg | 0 |
| 6 | IMG_1321_JPG_jpg.rf.8d02aada54229137d5c97ffca0d4de93.jpg | IMG_1320_JPG_jpg.rf.78c2405a837f3445b0b1734194af3e84.jpg | 0 |
| 7 | IMG_1321_JPG_jpg.rf.8d02aada54229137d5c97ffca0d4de93.jpg | IMG_1320_JPG_jpg.rf.b8d834c0950a202b264d49f9212619dc.jpg | 0 |
| 8 | IMG_1321_JPG_jpg.rf.8d02aada54229137d5c97ffca0d4de93.jpg | IMG_1320_JPG_jpg.rf.f756f73c16b770e6f45e569385b6c7fd.jpg | 0 |
| 9 | IMG_2593_JPG_jpg.rf.2c664d78d160347264f610e9326cf6a5.jpg | IMG_2589_JPG_jpg.rf.2ab57f5d133c1a4885af3b35d3f2fd2c.jpg | 0 |
| 10 | IMG_2593_JPG_jpg.rf.2c664d78d160347264f610e9326cf6a5.jpg | IMG_2589_JPG_jpg.rf.488e73bd99a528e62115a92fdf9e6a3a.jpg | 0 |
| 11 | IMG_2593_JPG_jpg.rf.2c664d78d160347264f610e9326cf6a5.jpg | IMG_2589_JPG_jpg.rf.69e4846899fd1d147d76f1a497ba8961.jpg | 0 |
| 12 | IMG_2593_JPG_jpg.rf.2c664d78d160347264f610e9326cf6a5.jpg | IMG_2589_JPG_jpg.rf.890eaa44bbc7ae27ef311433d0b2d059.jpg | 0 |
| 13 | IMG_2593_JPG_jpg.rf.809b11517507ab629b967b412377d09f.jpg | IMG_2589_JPG_jpg.rf.2ab57f5d133c1a4885af3b35d3f2fd2c.jpg | 0 |
| 14 | IMG_2593_JPG_jpg.rf.809b11517507ab629b967b412377d09f.jpg | IMG_2589_JPG_jpg.rf.488e73bd99a528e62115a92fdf9e6a3a.jpg | 0 |
| 15 | IMG_2593_JPG_jpg.rf.809b11517507ab629b967b412377d09f.jpg | IMG_2589_JPG_jpg.rf.69e4846899fd1d147d76f1a497ba8961.jpg | 0 |
| 16 | IMG_2593_JPG_jpg.rf.809b11517507ab629b967b412377d09f.jpg | IMG_2589_JPG_jpg.rf.890eaa44bbc7ae27ef311433d0b2d059.jpg | 0 |
| 17 | IMG_2593_JPG_jpg.rf.ec378fd25f84cb3e10ea2a51c53c5b00.jpg | IMG_2589_JPG_jpg.rf.2ab57f5d133c1a4885af3b35d3f2fd2c.jpg | 0 |
| 18 | IMG_2593_JPG_jpg.rf.ec378fd25f84cb3e10ea2a51c53c5b00.jpg | IMG_2589_JPG_jpg.rf.488e73bd99a528e62115a92fdf9e6a3a.jpg | 0 |
| 19 | IMG_2593_JPG_jpg.rf.ec378fd25f84cb3e10ea2a51c53c5b00.jpg | IMG_2589_JPG_jpg.rf.69e4846899fd1d147d76f1a497ba8961.jpg | 0 |
| 20 | IMG_2593_JPG_jpg.rf.ec378fd25f84cb3e10ea2a51c53c5b00.jpg | IMG_2589_JPG_jpg.rf.890eaa44bbc7ae27ef311433d0b2d059.jpg | 0 |

## 5. 结论

> 验证集 73.6% 的图片与训练集存在近重复（pHash 距离 ≤ 8），指标可能虚高；建议按茶园/拍摄批次重新划分数据后再报告结果。
