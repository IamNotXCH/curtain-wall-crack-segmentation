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
from typing import List,Union
from multiprocessing import Pool
import time
from scipy.ndimage import distance_transform_edt, label

class Crack_Measurement:
    def __init__(self,binary_images_paths):
        if isinstance(binary_images_paths,str):
            binary_images_paths = [binary_images_paths]
        self.binary_images_paths = binary_images_paths

    @staticmethod
    def get_crack_info(image):
        '''
        根据灰度图像计算裂缝的长度和平均宽度
        '''
        skeleton = morphology.skeletonize(image).astype(np.uint8) * 255 # 提取骨架
        area = cv2.countNonZero(image) # 裂缝面积
        length = cv2.countNonZero(skeleton) # 裂缝长度
        if length == 0 or area<30:
            return 0, 0,0
        avg_width = area / length # 裂缝平均宽度
        return [area,length, avg_width]
    
    @staticmethod
    def convert(position):
        return position[0] * 10000 + position[1]

    @staticmethod
    def bfs(image, visited, x, y):
        queue = deque()
        cnt = 1
        queue.append([x, y])
        dir = [[0, 1], [0, -1], [1, 0], [-1, 0], [1,-1], [1,1],[-1,-1],[-1,1]]
        pointList = []
        while queue:
            sx, sy = queue.popleft()
            for delX, delY in dir:
                nowX = sx + delX
                nowY = sy + delY
                if (nowX < 0 or nowX >= image.shape[0] or nowY < 0 or nowY >= image.shape[1]
                        or image[nowX, nowY] == 0 or Crack_Measurement.convert([nowX, nowY]) in visited):
                    continue
                visited.add(Crack_Measurement.convert([nowX, nowY]))
                queue.append([nowX, nowY])
                pointList.append([nowX, nowY])
        return pointList
    
    @staticmethod
    def crack_calculate(input_image):
        image = input_image.copy()
        img = np.copy(image)
        img = img.astype("int")

        points = []
        for i in range(img.shape[0]):
            for j in range(img.shape[1]):
                value = img[i, j]
                if value == 0:
                    points.append([i, j])
        points = np.array(points)
        nbrs = NearestNeighbors(n_neighbors=1, algorithm='kd_tree', metric='euclidean').fit(points)
        visited = set()

        cracks = []
        for i in range(img.shape[0]):
            for j in range(img.shape[1]):
                value = img[i, j]
                if value == 0 or Crack_Measurement.convert([i, j]) in visited:
                    continue
                visited.add(Crack_Measurement.convert([i, j]))
                points = Crack_Measurement.bfs(img, visited, i, j)
                points.append([i, j])
                if len(points) < 30:
                    continue
                points = np.array(points)
                distances, indices = nbrs.kneighbors(points)
                mx = 0.0
                for value in np.nditer(distances):
                    mx = max(value, mx)
                cracks.append(mx)
        return cracks
    
    @staticmethod
    def crack_calculate_optimized(input_image):
        # 确保裂缝为True（前景），背景为False
        img = input_image == 255

        # 使用连通组件分析找到所有裂缝
        labeled_img, num_features = label(img)

        # 如果没有裂缝直接返回空列表
        if num_features == 0:
            return []

        crack_widths = []
        for i in range(1, num_features + 1):
            # 选取单个裂缝
            crack = (labeled_img == i)

            # 对单个裂缝应用距离变换，这里直接对裂缝区域进行操作，无需取反
            distances = distance_transform_edt(crack)

            # 距离变换的最大值即为最大内切圆的半径，直径为半径的两倍
            max_diameter = 2 * np.max(distances)

            crack_widths.append(max_diameter)

        return crack_widths
    
    def get_measure_results(self):
        response_dicts = []
        for binary_image_path in self.binary_images_paths:
            binary_iamge = cv2.imread(binary_image_path,cv2.IMREAD_GRAYSCALE)
            response_dict = {}
            response_dict['area'],response_dict['length'],response_dict['avg_width'] = Crack_Measurement.get_crack_info( binary_iamge)
            all_max_width = Crack_Measurement.crack_calculate(binary_iamge)
            for i in range(len(all_max_width)):
                all_max_width[i] = round(all_max_width[i]*2,2)
            response_dict['all_max_width'] = all_max_width

            response_dicts.append(response_dict)
        return response_dicts

    @staticmethod
    def _crack_measure_(input_image):
        area,length, avg_width = Crack_Measurement.get_crack_info(input_image)
        all_max_width = Crack_Measurement.crack_calculate_optimized(input_image)
        for i in range(len(all_max_width)):
            all_max_width[i] = round(all_max_width[i]*2,2)
        res_dict = {}
        res_dict['area'],res_dict['length'],res_dict['avg_width'] = area,length, avg_width 
        res_dict['all_max_width'] = all_max_width

        return res_dict
    
    def mul_get_measure_results(self):
        with Pool(processes=8) as pool:
            args = [cv2.imread(binary_image_path,cv2.IMREAD_GRAYSCALE) for binary_image_path in self.binary_images_paths]
            response_dicts = pool.map(Crack_Measurement._crack_measure_,args)
        
        return response_dicts