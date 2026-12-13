#---pytorch
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import lr_scheduler, optimizer
import torchvision
from torch.utils.data import DataLoader, sampler,Dataset
#---science-packages---
import cv2
import numpy as np
from numpy.ma import cos, sin
import matplotlib.pyplot as plt
from skimage.util import invert
from skimage.transform import rescale
from skimage import morphology 
from collections import deque
from sklearn.neighbors import NearestNeighbors
from typing import List
from typing import Union
from scipy.ndimage import label

from modelMain import Unet


def test(regular_img,unet):
    # 读取图像和预处理
    h, w = regular_img.shape      #320,480
    img = np.float32(regular_img) / 255.0
    img = np.expand_dims(img, 0)
    x_input = torch.from_numpy(img).view(1, 1, h, w).cuda()
    # 进行预测
    probs = unet(x_input)
    m_label_out_ = probs.transpose(1, 3).transpose(1, 2).contiguous().view(-1, 2)
    _, output = m_label_out_.data.max(dim=1)
    output[output > 0] = 255
    predic_ = output.view(h, w).cpu().detach().numpy()
    result = cv2.resize(np.uint8(predic_), (w, h))
    return result

def transform_img(predict_img_path,unet):
    predict_img = cv2.imread(predict_img_path,cv2.IMREAD_GRAYSCALE)
    source_height,source_width = predict_img.shape
    img_height,img_width = source_height,source_width
    height_times = img_height//320 + 1
    tmp = source_height
    img_height = 320 * height_times
    img_width = int(np.floor((img_height/source_height)*img_width)+1)
    if source_width<480:
        width_times =480// img_width+1
        img_height *= width_times
        img_width *= width_times

    window_n = img_width//480+1
    overlap_width = (480*window_n-img_width)//(window_n-1)
    resized_img = cv2.resize(predict_img,(img_width,img_height))
    
    height_times = round(img_height/320)
    windows_start_end_points = []
    for i in range(window_n-1):
        windows_start_end_points.append((480*i-i*overlap_width,480*(i+1)-1-i*overlap_width))
    windows_start_end_points.append((img_width-480,img_width-1))
    
    img_blocks = []
    for y in range(height_times):
        img_blocks.append([])
        for x in range(len(windows_start_end_points)):
            img_blocks[y].append(resized_img[320*y:320*(y+1),\
                windows_start_end_points[x][0]:windows_start_end_points[x][1]+1])
    
    transform_img_blocks = []
    for y in range(height_times):
        transform_img_blocks.append([])
        for x in range(len(windows_start_end_points)):
            transform_img_blocks[y].append(test(img_blocks[y][x],unet))
    
    merge_img = np.zeros(resized_img.shape)
    # 开始拼接图像
    for y in range(height_times):
        # 计算当前行的起始和结束高度
        row_start = y * 320
        row_end = row_start + 320

        for i, (start, end) in enumerate(windows_start_end_points):
            block_image = transform_img_blocks[y][i]  # 获取当前位置的图像
            if i == 0:
                # 如果是每行的第一张图像，直接放置
                merge_img[row_start:row_end, start:end+1] = block_image
            else:
                # 处理重叠部分
                merge_img[row_start:row_end,start:windows_start_end_points[i-1][1]+1] = \
                    merge_img[row_start:row_end,start:windows_start_end_points[i-1][1]+1]//2 + \
                    block_image[:,:windows_start_end_points[i-1][1]+1-start]//2

                # 放置非重叠部分
                merge_img[row_start:row_end, windows_start_end_points[i-1][1]+1:end+1] = \
                    block_image[:, windows_start_end_points[i-1][1]+1-start:]
    
    merge_img = cv2.resize(merge_img,(source_width,source_height ))
    border_thickness = 5
    height, width = merge_img.shape
    merge_img[:border_thickness, :] = 0  # 上边框
    merge_img[-border_thickness:, :] = 0  # 下边框
    merge_img[:, :border_thickness] = 0  # 左边框
    merge_img[:, -border_thickness:] = 0  # 右边框
    _, merge_img = cv2.threshold(merge_img, 1, 255, cv2.THRESH_BINARY)
    merge_img = np.uint8(merge_img)

    # 查找所有前景对象的轮廓
    contours, _ = cv2.findContours(merge_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # 遍历轮廓，移除小于特定面积的前景对象
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < 30:
            cv2.drawContours(merge_img, [contour], -1, (0, 0, 0), -1)
    
    

    return merge_img


class UNET_Model:
    _instance = None
    _initialized = False

    def __new__(cls):
        if not cls._instance:
            print('新建UNET单例')
            cls._instance = super(UNET_Model, cls).__new__(cls)
        return cls._instance

    def __init__(self,unet_model_path='./unet_wall_model_4.pt') -> None:
        if not self._initialized:
            self.unet = UNet().cuda()  
            state_dict = torch.load(unet_model_path)
            self.unet.load_state_dict(state_dict)
            self.unet.eval()
            print('UNET实例化成功')
            self._initialized = True

class Crack_Detector:
    def __init__(self,predict_images_paths) -> None:
        if isinstance(predict_images_paths,str):
            predict_images_paths = [predict_images_paths]
        self.unet = UNET_Model().unet
        self.predict_images_paths = predict_images_paths
    
    def test_regular_img(self,regular_img):
        h, w = regular_img.shape      #320,480
        img = np.float32(regular_img) / 255.0
        img = np.expand_dims(img, 0)
        x_input = torch.from_numpy(img).view(1, 1, h, w).cuda()
        # 进行预测
        probs = self.unet(x_input)
        m_label_out_ = probs.transpose(1, 3).transpose(1, 2).contiguous().view(-1, 2)
        _, output = m_label_out_.data.max(dim=1)
        output[output > 0] = 255
        predic_ = output.view(h, w).cpu().detach().numpy()
        result = cv2.resize(np.uint8(predic_), (w, h))
        return result

    def test_img(self,predict_img):
        source_height,source_width = predict_img.shape
        img_height,img_width = source_height,source_width
        height_times = img_height//320 + 1
        tmp = source_height
        img_height = 320 * height_times
        img_width = int(np.floor((img_height/source_height)*img_width)+1)
        if source_width<480:
            width_times =480// img_width+1
            img_height *= width_times
            img_width *= width_times

        window_n = img_width//480+1
        overlap_width = (480*window_n-img_width)//(window_n-1)
        resized_img = cv2.resize(predict_img,(img_width,img_height))
        
        height_times = round(img_height/320)
        windows_start_end_points = []
        for i in range(window_n-1):
            windows_start_end_points.append((480*i-i*overlap_width,480*(i+1)-1-i*overlap_width))
        windows_start_end_points.append((img_width-480,img_width-1))
        
        img_blocks = []
        for y in range(height_times):
            img_blocks.append([])
            for x in range(len(windows_start_end_points)):
                img_blocks[y].append(resized_img[320*y:320*(y+1),\
                    windows_start_end_points[x][0]:windows_start_end_points[x][1]+1])
        
        transform_img_blocks = []
        for y in range(height_times):
            transform_img_blocks.append([])
            for x in range(len(windows_start_end_points)):
                transform_img_blocks[y].append(test(img_blocks[y][x],self.unet))
        
        merge_img = np.zeros(resized_img.shape)
        # 开始拼接图像
        for y in range(height_times):
            # 计算当前行的起始和结束高度
            row_start = y * 320
            row_end = row_start + 320

            for i, (start, end) in enumerate(windows_start_end_points):
                block_image = transform_img_blocks[y][i]  # 获取当前位置的图像
                if i == 0:
                    # 如果是每行的第一张图像，直接放置
                    merge_img[row_start:row_end, start:end+1] = block_image
                else:
                    # 处理重叠部分
                    merge_img[row_start:row_end,start:windows_start_end_points[i-1][1]+1] = \
                        merge_img[row_start:row_end,start:windows_start_end_points[i-1][1]+1]//2 + \
                        block_image[:,:windows_start_end_points[i-1][1]+1-start]//2

                    # 放置非重叠部分
                    merge_img[row_start:row_end, windows_start_end_points[i-1][1]+1:end+1] = \
                        block_image[:, windows_start_end_points[i-1][1]+1-start:]
        
        merge_img = cv2.resize(merge_img,(source_width,source_height ))

        kernel = np.ones((5,5), np.uint8)
        merge_img = cv2.dilate(merge_img,kernel,iterations = 1)
        kernel = np.ones((5,5), np.uint8)
        merge_img = cv2.erode(merge_img,kernel,iterations = 1)
        return merge_img

    def transform_img(self):
        result_images = []
        for predict_img_path in self.predict_images_paths:
            predict_img = cv2.imread(predict_img_path,cv2.IMREAD_GRAYSCALE)
            if predict_img.shape[0]>160 and predict_img.shape[1]>240:
                part_image = predict_img[160:,:]
                merge_img = self.test_img(predict_img).astype(np.uint8)
                part_merge_img = self.test_img(part_image).astype(np.uint8)
 
                merge_img[160:,:] = np.bitwise_or(merge_img[160:,:],part_merge_img)

                small_predict_img = cv2.resize(predict_img,(predict_img.shape[1]//2,predict_img.shape[0]//2)) #缩到原来的二分之一
                small_label_img = self.test_img(small_predict_img).astype(np.uint8)
                small_label_img = cv2.resize(small_label_img,(predict_img.shape[1],predict_img.shape[0]))
                merge_img = np.bitwise_or(merge_img,small_label_img)

                small_predict_img = cv2.resize(predict_img,(predict_img.shape[1]//3,predict_img.shape[0]//3)) #缩到原来的三分之一
                small_label_img = self.test_img(small_predict_img).astype(np.uint8)
                small_label_img = cv2.resize(small_label_img,(predict_img.shape[1],predict_img.shape[0]))
                merge_img = np.bitwise_or(merge_img,small_label_img)

                border_thickness = 15
                height, width = merge_img.shape
                merge_img[:border_thickness, :] = 0  # 上边框
                merge_img[-border_thickness:, :] = 0  # 下边框
                merge_img[:, :border_thickness] = 0  # 左边框
                merge_img[:, -border_thickness:] = 0  # 右边框
                _, merge_img = cv2.threshold(merge_img, 1, 255, cv2.THRESH_BINARY)
                merge_img = np.uint8(merge_img)
            else:
                merge_img = self.test_img(predict_img).astype(np.uint8)

            # 查找所有前景对象的轮廓
            contours, _ = cv2.findContours(merge_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            # 遍历轮廓，移除小于特定面积的前景对象
            for contour in contours:
                area = cv2.contourArea(contour)
                if area < 30 :
                    cv2.drawContours(merge_img, [contour], -1, (0, 0, 0), -1)
            result_images.append(merge_img)
        return result_images
