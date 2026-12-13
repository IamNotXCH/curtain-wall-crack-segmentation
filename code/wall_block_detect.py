from ultralytics import YOLO
#from segment_anything import sam_model_registry, SamAutomaticMaskGenerator, SamPredictor
import numpy as np
import cv2
import torch
from matplotlib import pyplot as plt
from typing import Union,List
import math

class YOLO_Model:
    _instance = None
    _initialized = False

    def __new__(cls,model_path:str):
        if not cls._instance:
            print('新建YOLO单例')
            cls._instance = super(YOLO_Model, cls).__new__(cls)
        return cls._instance

    def __init__(self,model_path:str) -> None:
        if not self._initialized:
            self.model = YOLO(model_path)
            print('YOLO实例化成功')
            self._initialized = True



class Wall_Detect_Yolo:
    def __init__(self,model_path:str,predict_images_path,save=False,conf = 0.7):
        if isinstance(predict_images_path,str) :    #若单例存在，则不重复加载
            predict_images_path = [predict_images_path]
        self.model = YOLO_Model(model_path=model_path).model
        self.predict_images_path = predict_images_path
        self.save=save
        self.conf = conf
    
    def predict(self):
        '''
        功能:对图像列表的每一张图像进行幕墙块检测,生成obb和水平选择框列表
        generate: self.images_horizontal_boxes:List[List[Dict]]
                  self.images_obb_boxes:List[np.array(4,2)]
        return: self.images_horizontal_boxes
        '''
        results = self.model(self.predict_images_path,save = self.save,conf = self.conf)
        self.images_obb_boxes = [result.obb.xyxyxyxy.cpu().numpy().astype(np.int32) for result in results]  #图像列表的obb选择框集合
        images_obb_boxes = []
        self.images_horizontal_boxes = []    #图像列表的水平选择框集合  
        i = -1
        for index, boxes in enumerate(self.images_obb_boxes):
            new_boxes = np.empty((0,4,2), dtype=np.int32)
            i+=1
            pre_image = cv2.imread(self.predict_images_path[i])
            image_horizontal_boxes = []    #单张图像的水平选择框集合
            for box in boxes:
                horizontal_box = dict()
                # 计算原始的左上角和右下角坐标
                left_top = np.min(box, axis=0).astype(int)
                right_bottom = np.max(box, axis=0).astype(int)
                
                # 计算宽度和高度
                width = right_bottom[0] - left_top[0]
                height = right_bottom[1] - left_top[1]
                
                # 计算扩大的宽度和高度
                expand_width = width // 20
                expand_height = height // 20
                
                image_width = pre_image.shape[1]
                image_height  = pre_image.shape[0]
                
                #选择框过小则舍弃
                if width*height < image_width*image_height/50:
                    continue
                else:
                    new_boxes = np.append(new_boxes,values = np.array([box]),axis=0)
                
                # 更新左上角和右下角坐标
                new_left_top_x = max(0, left_top[0] - expand_width)
                new_left_top_y = max(0, left_top[1] - expand_height)
                new_right_bottom_x = min(image_width, right_bottom[0] + expand_width)
                new_right_bottom_y = min(image_height, right_bottom[1] + expand_height)
                
                horizontal_box['left_top'] = (new_left_top_x, new_left_top_y)
                horizontal_box['right_bottom'] = (new_right_bottom_x, new_right_bottom_y)
                
                image_horizontal_boxes.append(horizontal_box)
            
            images_obb_boxes.append(new_boxes)
            self.images_horizontal_boxes.append(image_horizontal_boxes)
           
        self.images_obb_boxes  = images_obb_boxes
        return self.images_horizontal_boxes,self.images_obb_boxes
            
    
    def get_image_with_box(self):
        '''
        功能:在原图像列表上，画出旋转矩形框和水平矩形框
        return:self.images_with_obb_boxes,self.images_with_horizontal_boxes:List[image]
        '''
        self.images_with_obb_boxes= []
        for index,boxes in enumerate(self.images_obb_boxes):
            seg_image = cv2.imread(self.predict_images_path[index])
            seg_image = cv2.cvtColor(seg_image,cv2.COLOR_BGR2RGB)
            for box in boxes:
                # 四个点的坐标
                p1 = tuple(box[0].astype(int))
                p2 = tuple(box[1].astype(int))
                p3 = tuple(box[2].astype(int))
                p4 = tuple(box[3].astype(int))
                # 绘制线条
                cv2.line(seg_image, p1, p2, color=(0, 255, 0), thickness=6)
                cv2.line(seg_image, p2, p3, color=(0, 255, 0), thickness=6)
                cv2.line(seg_image, p3, p4, color=(0, 255, 0), thickness=6)
                cv2.line(seg_image, p4, p1, color=(0, 255, 0), thickness=6)

            self.images_with_obb_boxes.append(seg_image)

        self.images_with_horizontal_boxes= []
        print(len(self.images_horizontal_boxes))
        for index,boxes in enumerate(self.images_horizontal_boxes):
            seg_image = cv2.imread(self.predict_images_path[index])
            seg_image = cv2.cvtColor(seg_image,cv2.COLOR_BGR2RGB)
            for box in boxes:
                cv2.rectangle(seg_image, box['left_top'], box['right_bottom'], (0, 3, 255), 6)

            self.images_with_horizontal_boxes.append(seg_image)

        return self.images_with_obb_boxes,self.images_with_horizontal_boxes
    
        