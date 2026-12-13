from multiprocessing import Pool,shared_memory
from ultralytics import YOLO
import sys
sys.path.append('/mnt/MobileSAM-master')
from mobile_sam import sam_model_registry, SamAutomaticMaskGenerator, SamPredictor
#from segment_anything import sam_model_registry, SamAutomaticMaskGenerator, SamPredictor
import numpy as np
import cv2
import torch
from matplotlib import pyplot as plt
from typing import Union,List
from skimage.transform import rescale
import math
import time
from PIL import Image, ImageDraw
import os

class SAM_Predictor:
    _instance = None
    _initialized = False

    def __new__(cls):
        if not cls._instance:
            print('新建SAM单例')
            cls._instance = super(SAM_Predictor, cls).__new__(cls)
        return cls._instance

    def __init__(self,sam_model_path='/mnt/MobileSAM-master/weights/mobile_sam.pt',device = 'cuda') -> None:
        if not self._initialized:
            sam = sam_model_registry["vit_t"](checkpoint = sam_model_path) # 载入模型
            sam.to(device = device) # 将模型移动到设备上
            sam.eval()
            print('SAM实例化成功')
            self.predictor = SamPredictor(sam)
            self._initialized = True

def sort_anns(anns):
    '''
    功能：按照一定规律对掩码数组排序
    args: anns:
    '''
    if len(anns) == 0:
        return
    
    result = []
    for ann in anns:
        m = ann
        color_mask = np.concatenate([np.random.random(3), [0.35]])
        
        indices=np.argwhere(m)
        if len(indices) == 0:
            continue
        y1,x1=np.min(indices,axis=0)
        y2,x2=np.max(indices,axis=0)
        
        center_x=(x1+x2)//2
        center_y=(y1+y2)//2
        result.append([center_x,center_y,ann])
        
    result.sort(key=lambda x:(x[0],x[1]))
    return result


def show_anns(anns):
    '''
    功能：在plt imshow的基础上，画上若干张掩码。这里掩码应该已经排序好
    args: anns:
    '''
    if len(anns) == 0:
        return
    ax = plt.gca()
    ax.set_autoscale_on(False)
    
    img = np.ones((anns[0].shape[0], anns[0].shape[1], 4))
    img[:,:,3] = 0
    index = 0
    result = []
    for ann in anns:
        index+=1
        m = ann
        color_mask = np.concatenate([np.random.random(3), [0.35]])
        
        img[m] = color_mask
        indices=np.argwhere(m)
#         indices=np.transpose(np.nonzero(m))
#         indices=[]
        if len(indices) == 0:
            index-=1
            continue
        y1,x1=np.min(indices,axis=0)
        y2,x2=np.max(indices,axis=0)
        
        center_x=(x1+x2)//2
        center_y=(y1+y2)//2
        result.append([center_x,center_y,ann])
        
    result.sort(key=lambda x:(x[0],x[1]))

    ax.imshow(img)
    index = 0
    for value in result:
        index+=1
        center_x = value[1]
        center_y = value[0]
        ax.text(center_y ,center_x, str(index), fontsize=18,horizontalalignment='center')
    return result

def show_mask(mask, ax, random_color=False):
    if random_color:
        color = np.concatenate([np.random.random(3), np.array([0.6])], axis=0)
    else:
        color = np.array([30/255, 144/255, 255/255, 0.6])
    h, w = mask.shape[-2:]
    mask_image = mask.reshape(h, w, 1) * color.reshape(1, 1, -1)
    ax.imshow(mask_image)
    
def show_points(coords, labels, ax, marker_size=375):
    pos_points = coords[labels==1]
    neg_points = coords[labels==0]
    ax.scatter(pos_points[:, 0], pos_points[:, 1], color='green', marker='*', s=marker_size, edgecolor='white', linewidth=1.25)
    ax.scatter(neg_points[:, 0], neg_points[:, 1], color='red', marker='*', s=marker_size, edgecolor='white', linewidth=1.25)   
    
def show_box(box, ax):
    x0, y0 = box[0], box[1]
    w, h = box[2] - box[0], box[3] - box[1]
    ax.add_patch(plt.Rectangle((x0, y0), w, h, edgecolor='green', facecolor=(0,0,0,0), lw=2))

def erosion(image, R=40):
    '''
    功能：小范围腐蚀原图像（的非黑色部分）
    '''
    # 在灰度图像上获取遮罩
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    mask = np.zeros_like(gray, dtype=np.uint8)
    contours, _ = cv2.findContours(gray, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(mask, contours, -1, (255), thickness=cv2.FILLED)

    # 腐蚀
    kernel_size=sum(image.shape[:2])//R
    kernel = np.ones((kernel_size, kernel_size), np.uint8)
    eroded_mask = cv2.erode(mask, kernel, iterations=1)
    eroded_mask = cv2.resize(eroded_mask, (image.shape[1], image.shape[0]))
    image = cv2.bitwise_and(image, image, mask=eroded_mask)
    return image

def find_corners(image):
    # 找平行四边形顶点
    h,w=image.shape[:2]
    left_up,left_down,right_up,right_down=[0,0],[0,h],[0,w],[h,w]
    flag=[0,0,0,0]
    for s in range(h+w):
        if all(val for val in flag):
            break
        for r in range(h+w):
            c=s-r
            if not flag[0] and r>=0 and c>=0 and r<h and c<w:
                pix=image[r,c]
                if not all(val==0 for val in pix):
                    left_up=c,r
                    flag[0]=1
            if not flag[1] and h-1-r>=0 and c>=0 and h-1-r<h and c<w:
                pix=image[h-1-r][c]
                if not all(val==0 for val in pix):
                    left_down=c,h-1-r
                    flag[1]=1
            if not flag[2] and r>=0 and w-1-c>=0 and r<h and w-1-c<w:
                pix=image[r][w-1-c]
                if not all(val==0 for val in pix):
                    right_up=w-1-c,r
                    flag[2]=1
            if not flag[3] and h-1-r>=0 and w-1-c>=0 and h-1-r<h and w-1-c<w:
                pix=image[h-1-r][w-1-c]
                if not all(val==0 for val in pix):
                    right_down=w-1-c,h-1-r
                    flag[3]=1
    
    if not all(val for val in flag):
        return image
    
    return [left_up, left_down, right_up, right_down]

def distance(p1, p2):
    return math.sqrt((p1[0]-p2[0])**2+(p1[1]-p2[1])**2)

def geometric_correction(image, corners, R=0.8):
    # 获取图形的长宽
    H=int(max(distance(corners[0],corners[1]),distance(corners[2],corners[3])))
    W=int(max(distance(corners[0],corners[2]),distance(corners[1],corners[3])))
    h=int(min(distance(corners[0],corners[1]),distance(corners[2],corners[3])))
    w=int(min(distance(corners[0],corners[2]),distance(corners[1],corners[3])))
    
    # 通过比较 h/H 和 w/W 与阈值 R 的大小，代码判断图形是否足够接近平行四边形。
    if h/H<R or w/W<R:
        return image

    # 进行变换 
    pts_src = np.array(corners, dtype=np.float32)
    pts_dst = np.array([[0, 0], [0, H], [W, 0], [W, H]], dtype=np.float32)
    matrix = cv2.getPerspectiveTransform(pts_src, pts_dst)    #计算透视变换矩阵
    result = cv2.warpPerspective(image, matrix, (W, H))    #应用上一步计算的透视变换矩阵，将图像中的指定平行四边形区域变换为一个规则的矩形
    return result

def remove_black(image):
    non_black_pixels = np.any(image != [0, 0, 0], axis=-1)
    average_color = np.mean(image[non_black_pixels], axis=0)
    image[~non_black_pixels]=average_color
    return image 
    
def calculate_angle(obb_box:np.array):
    '''
    计算obb_box的边和x水平轴之间的夹角的最小值
    '''
    p0 = obb_box[0]    #左上
    p1 = obb_box[1]    #左下
    p2 = obb_box[2]    #右下
    p3 = obb_box[3]    #右上

    edges = [obb_box[1]-obb_box[0], obb_box[2]-obb_box[1], obb_box[3]-obb_box[2], obb_box[0]-obb_box[3]]

    # 初始化最小夹角和对应的弧度
    min_abs_angle = np.pi  # 夹角的最大可能值
    min_angle_radians = 0  # 与x轴夹角绝对值最小的那个角度（弧度）

    for edge in edges:
        # 计算当前边与x轴的夹角弧度，使用arctan2
        angle_radians = np.arctan2(edge[1], edge[0])
        # 比较并更新最小夹角
        if np.abs(angle_radians) < min_abs_angle:
            min_abs_angle = np.abs(angle_radians)
            min_angle_radians = angle_radians  # 保存有方向的夹角弧度
        
    ro_angle_radians = min_angle_radians
    print(math.degrees(ro_angle_radians))
    
    return ro_angle_radians

def rotate_image(image:Image, angle_radians):
    # 旋转图像，expand=True表示旋转后扩展图像尺寸以容纳全部内容
    rotated_image = image.rotate(math.degrees(angle_radians), expand=True, fillcolor='black')
    return rotated_image

def rotate_point_around_center(cx, cy, angle, px, py):
    """根据中心(cx, cy)旋转点(px, py)"""
    s = math.sin(angle)
    c = math.cos(angle)
    
    # 将点(px, py)平移到原点
    px -= cx
    py -= cy

    # 旋转点
    xnew = px * c - py * s
    ynew = px * s + py * c

    # 再平移回去
    px = xnew + cx
    py = ynew + cy

    return [px, py]

def rotate_obb(image_path, obb_box, angle_radians):
    '''
    将image_path的图像和obb_box，根据angle_radians进行旋转
    '''
    # 图像尺寸和中心
    image = Image.open(image_path)
    w,h= image.size
    cx, cy = w / 2, h / 2
    
    # 旋转图像
    rotated_image = rotate_image(image, angle_radians)
    new_w,new_h = rotated_image.size
    new_cx, new_cy = new_w / 2, new_h / 2
    
    # 旋转OBB Box的每个点
    rotated_obb = [rotate_point_around_center(cx, cy, -angle_radians, point[0], point[1]) for point in obb_box]
    # 调整旋转后OBB Box的坐标，使其基于新图像的坐标系
    adjusted_obb = [[x - (cx - new_cx), y - (cy - new_cy)] for x, y in rotated_obb]
    
    rotated_image = np.array(rotated_image)
    adjusted_obb = np.array(adjusted_obb)

    left_top = np.min(adjusted_obb, axis=0)
    right_bottom = np.max(adjusted_obb, axis=0)

    adjusted_obb = np.array([left_top,[left_top[0],right_bottom[1]],right_bottom,[right_bottom[0],left_top[1]]]).astype(np.int32)
    return rotated_image,adjusted_obb
 
def rotate_point(x, y, angle, origin=(0, 0)):
    """
    Rotate a point counterclockwise by a given angle around a given origin.
    The angle should be given in radians.
    """
    ox, oy = origin
    px, py = x, y

    qx = ox + math.cos(angle) * (px - ox) - math.sin(angle) * (py - oy)
    qy = oy + math.sin(angle) * (px - ox) + math.cos(angle) * (py - oy)
    return qx, qy

def map_mask_back_to_original(rotated_mask, angle_radians,original_shape):
    '''
    将旋转后图像的掩码旋转回去
    '''
    original_height, original_width = original_shape
    rotated_height, rotated_width = rotated_mask.shape

    # 计算旋转前后图像中心的偏移
    original_center = (original_width / 2, original_height / 2)
    rotated_center = (rotated_width / 2, rotated_height / 2)

    # 创建一个空的布尔数组，用于存储映射回去的掩码
    original_mask = np.zeros(original_shape, dtype=bool)

    for y in range(rotated_height):
        for x in range(rotated_width):
            if rotated_mask[y, x]:
                # 计算当前点相对于旋转后图像中心的坐标
                point = (x, y)
                # 计算相对于原始图像中心的旋转前坐标
                rotated_point = rotate_point(point[0], point[1], angle_radians, rotated_center)
                # 考虑中心偏移进行调整
                original_point = (rotated_point[0] - rotated_center[0] + original_center[0], 
                                  rotated_point[1] - rotated_center[1] + original_center[1])
                
                # 将计算得到的坐标舍入为整数
                original_x, original_y = int(round(original_point[0])), int(round(original_point[1]))
                
                # 如果这个点在原始图像的范围内，更新掩码
                if 0 <= original_x < original_width and 0 <= original_y < original_height:
                    original_mask[original_y, original_x] = True
    
    return original_mask

def rotate_and_center_crop(rotated_mask, angle_radians, original_shape):
    # 将角度转换为度
    angle_degrees = math.degrees(angle_radians)
    
    # 计算旋转的中心点
    center = (rotated_mask.shape[1] // 2, rotated_mask.shape[0] // 2)
    
    # 根据旋转角度和中心计算旋转矩阵，进行逆向旋转
    M = cv2.getRotationMatrix2D(center, -angle_degrees, 1.0)

    # 将布尔掩码转换为OpenCV可以处理的形式
    rotated_mask_uint8 = np.uint8(rotated_mask * 255)
    
    # 执行反向旋转
    rotated_back_image = cv2.warpAffine(rotated_mask_uint8, M, (rotated_mask.shape[1], rotated_mask.shape[0]), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    # 计算裁剪的起始点
    x_start = center[0] - original_shape[1] // 2
    y_start = center[1] - original_shape[0] // 2
    
    # 从旋转回去的图像中裁剪出与原始尺寸对应的中心部分
    cropped_image = rotated_back_image[int(y_start):int(y_start + original_shape[0]), int(x_start):int(x_start + original_shape[1])]
    
    # 将裁剪后的图像转换为布尔掩码
    original_mask = cropped_image > 0
    
    return original_mask

class Wall_Segment_SAM: 
    def __init__(self,predict_images_path):
        if isinstance(predict_images_path,str):
            predict_images_path = [predict_images_path]
        self.predictor = SAM_Predictor().predictor
        self.predict_images_path  = predict_images_path


    def segment_with_obb_boxes(self,images_obb_boxes):
        image_num = len(self.predict_images_path)
        assert(image_num == len(images_obb_boxes))
        self.images_segment_masks = []    #待预测图像列表的分割掩码集合
        for i in range(image_num):
            image_segment_masks = []    #某张待预测图像的分割掩码集合
            seg_image_path = self.predict_images_path[i]
            seg_image = cv2.imread(seg_image_path,cv2.COLOR_BGR2RGB)
            obb_boxes = images_obb_boxes[i]
            print('框数',len(obb_boxes))
            for obb_box in obb_boxes:
                ro_angle_radians = calculate_angle(obb_box)
                rotated_image,adjusted_obb = rotate_obb(seg_image_path,obb_box,ro_angle_radians)
                left_top = np.min(adjusted_obb, axis=0)
                right_bottom = np.max(adjusted_obb, axis=0)
                
                sam_box = np.array([left_top[0],left_top[1],right_bottom[0],right_bottom[1]])
                # 找到长边的索引
                length_index = np.argmax(right_bottom - left_top)
                # 长边拉伸二十分之一
                stretch_amount = (right_bottom[length_index] - left_top[length_index]) / 20
                sam_box[length_index] -= stretch_amount
                if sam_box[length_index]<0:
                    sam_box[length_index] = 1
                sam_box[length_index+2] += stretch_amount
                if length_index==0 and sam_box[2] > rotated_image.shape[1]:
                    sam_box[2] = rotated_image.shape[1]-1
                if length_index==1 and sam_box[3] > rotated_image.shape[0]:
                    sam_box[3] = rotated_image.shape[0]-1
                
                short_index = np.argmin(right_bottom - left_top)
                # 短边缩短二十分之一
                stretch_amount = (right_bottom[short_index] - left_top[short_index]) / 20
                sam_box[short_index] += stretch_amount
                sam_box[short_index+2] -= stretch_amount

                sam_box_width = sam_box[2]-sam_box[0]
                sam_box_height = sam_box[3]-sam_box[1]
                # input_points = np.array([
                #     [sam_box[0]+]
                # ])

                self.predictor.set_image(rotated_image)
                print(sam_box)

                wall_mask, scores, logits = self.predictor.predict(
                    box=sam_box,
                    multimask_output=True,
                )
                wall_mask = wall_mask[2]

                original_mask = rotate_and_center_crop(wall_mask,ro_angle_radians,seg_image.shape[:2])
                original_mask = np.uint8(original_mask * 255)
                if np.sum(original_mask)<10:
                    print('error')
                    print(ro_angle_radians,seg_image.shape[:2])
                    plt.imsave('./error_rotate.png',rotated_image)
                kernel = np.ones((30,30), np.uint8)
                dilated_mask = cv2.dilate(original_mask, kernel, iterations=1)
                eroded_mask = cv2.erode(dilated_mask, kernel, iterations=1)
                original_mask = eroded_mask > 0
                
                image_segment_masks.append(original_mask)
                
            print('块数',len(image_segment_masks))
            image_segment_masks = [item[2] for item in sort_anns(image_segment_masks)]
            print('块数',len(image_segment_masks))
            self.images_segment_masks.append(image_segment_masks)


    def segment_with_horizontal_boxes(self,images_horizontal_boxes:List[List[dict]]):
        '''
        功能：接收YOLO检测得到的图像列表的水平矩形框列表，并据此进行幕墙块分割
        generate: images_segment_masks-List[List[mask]] 图像列表对应的掩码集合
        '''
        image_num = len(self.predict_images_path)
        assert(image_num == len(images_horizontal_boxes))
        self.images_segment_masks = []    #待预测图像列表的分割掩码集合
        for i in range(image_num):
            seg_image = cv2.imread(self.predict_images_path[i],cv2.COLOR_BGR2RGB)
            self.predictor.set_image(seg_image)
            image_segment_masks = []    #某张待预测图像的分割掩码集合
            for box in images_horizontal_boxes[i]:
                left_top = box['left_top']
                right_bottom = box['right_bottom']
                length = right_bottom[1]-left_top[1]
                height = right_bottom[0]-left_top[0]
                sam_box = np.array([left_top[0],left_top[1],right_bottom[0],right_bottom[1]])
                #根据选择框的倾斜性，给出一些排除点
                input_points = np.array([[left_top[0]+height//30,left_top[1]+length//30],[right_bottom[0]-height//30,right_bottom[1]-length//30]])
                input_labels = np.array([0,0])
                wall_mask, scores, logits = self.predictor.predict(
                    point_coords=input_points,
                    point_labels=input_labels,
                    box=sam_box,
                    multimask_output=True,
                )
 
                wall_mask = wall_mask[np.argmax(scores)]
                kernel_size = 100
                #先膨胀再腐蚀
                dilated = cv2.dilate(wall_mask.astype(np.uint8), np.ones((kernel_size, kernel_size), np.uint8), iterations=1)
                eroded = cv2.erode(dilated, np.ones((kernel_size, kernel_size), np.uint8), iterations=1)
                wall_mask = eroded.astype(bool)

                image_segment_masks.append(wall_mask)
            image_segment_masks = [item[2] for item in sort_anns(image_segment_masks)]
            self.images_segment_masks.append(image_segment_masks)
    
    def segment_with_points_and_boxes(self,input_point=None,input_label=None,input_box=None):
        seg_image = cv2.imread(self.predict_images_path[0])
        self.predictor.set_image(seg_image)
        print(input_point,input_label,input_box)
        wall_mask, scores, logits = self.predictor.predict(
                    point_coords=input_point,
                    point_labels=input_label,
                    box=input_box,
                    multimask_output=True,
        )
        
        wall_mask = wall_mask[np.argmax(scores)]
        temp_masks=[]
        print(len(self.images_segment_masks))
        if len(self.images_segment_masks) != 0:
            temp_masks=self.images_segment_masks[0].copy()
            
        mask_binary=wall_mask.astype(np.uint8)*255
        kernel=np.ones((50,50),np.uint8)
        mask_closed = cv2.morphologyEx(mask_binary, cv2.MORPH_CLOSE, kernel)
        mask_closed_boolean = mask_closed.astype(bool) 
        temp_masks.append(mask_closed_boolean)
        
        print(wall_mask)
        
        temp_masks=temp_masks[::-1]
        masksFiltered = [temp_masks[0]]

        allMask = rescale(temp_masks[0].copy(),0.2).astype(bool)        

        areaEps = 0.05
        maskEps = 0.4
        image_area = len(allMask) * len(allMask[0])
        print(len(temp_masks[0]),len(temp_masks[0][0]))
        i=0
        for info in temp_masks:
            i+=1
            if i==1:
                continue
                # 降低分辨率
            smallMask = rescale(info,0.2).astype(bool)

            # 计算 IoU
            intersection = np.logical_and(smallMask, allMask)
            iou = np.sum(intersection)/min(np.sum(smallMask),np.sum(allMask))
            print(iou,np.sum(intersection),np.sum(smallMask))

            allMask = np.logical_or(allMask,smallMask)
            if iou<maskEps and np.sum(smallMask)-np.sum(intersection) > image_area * 0.01:
                masksFiltered.append(info)

        temp_masks = [info.astype(bool) for info in masksFiltered]
        print(temp_masks)
        temp_masks=[item[2] for item in sort_anns(temp_masks)]
        self.images_segment_masks=[temp_masks]
        
    @staticmethod
    def _process_wall_block_(args):
        if len(args)==3:
            plt.figure()
            plt.imshow(args[0])
            show_anns(anns =args[1])
            plt.savefig(args[2],bbox_inches='tight')
        else:
            image,wall_block_mask,segment_result_folder ,i= args
            masking = image.copy()
            masking[~wall_block_mask] = 0
            indices = np.argwhere(wall_block_mask)
            y1, x1 = np.min(indices, axis=0)
            y2, x2 = np.max(indices, axis=0)
            masking = masking[y1:y2, x1:x2]
            masking = erosion(masking)
            corners = find_corners(masking)
            masking = remove_black(masking)
            masking = geometric_correction(masking, corners)
            plt.imsave(os.path.join(segment_result_folder,str(i)+'.png'),masking)
            return masking
    
    
    def _process_image_(self,image,image_segment_masks,segment_result_folder,segment_whole_image_path):
        with Pool(processes=8) as pool:
            b = time.time()
            args = [(image,image_segment_masks,segment_whole_image_path)]  #整体分割图像的路径
            i = 1
            for mask in image_segment_masks:
                args.append((image,mask,segment_result_folder,i))   #每一小块保存的路径
                i+=1

            wall_blocks_images = pool.map(self._process_wall_block_,args )
            e = time.time()
            print('图像矫正运行时间', e-b)
        
        return len(wall_blocks_images)-1



    def save_wall_block_images(self,segment_result_folder,segment_whole_image_path):
        '''
        功能：多进程并行计算：根据掩码，获得单张图像的若干幕墙块图像，并对其进行图像校正；同时根据掩码绘制整体分割图像
        返回值：待预测图像所含的块数列表
        '''
        block_nums = []
        for i in range(len(self.predict_images_path)):
            image = cv2.imread(self.predict_images_path[i])
            image = cv2.cvtColor(image,cv2.COLOR_BGR2RGB)
            block_num = self._process_image_(image,self.images_segment_masks[i],segment_result_folder,segment_whole_image_path)
            block_nums.append(block_num)
        return block_nums


    def show_image_with_masks(self):
        assert(len(self.images_segment_masks)==len(self.wall_blocks_images_lists))
        for i in range(len(self.predict_images_path)):
            image = cv2.imread(self.predict_images_path[i])
            plt.figure()
            plt.imshow(image)
            show_anns(anns = self.images_segment_masks[i])
            plt.show()
        
            for j in range(len(self.images_segment_masks[i])):
                wall_block_mask = self.images_segment_masks[i][j]
                fig,ax = plt.subplots(1, 2, figsize=(10, 5))
                masking=image.copy()
                masking[~wall_block_mask]=0
                indices=np.argwhere(wall_block_mask)
                y1,x1=np.min(indices,axis=0)
                y2,x2=np.max(indices,axis=0)
                masking=masking[y1:y2,x1:x2]
                ax[0].imshow(masking)

                wall_block_image = self.wall_blocks_images_lists[i][j]
                ax[1].imshow(wall_block_image)
                plt.show() 
                
    def get_wall_block_images(self):
        '''
        功能：根据掩码，获得单张图像的若干幕墙块图像，并对其进行图像校正
        '''
        self.wall_blocks_images_lists = []  #待分割图像列表的幕墙块图像集合
        for i in range(len(self.predict_images_path)):
            image = cv2.imread(self.predict_images_path[i])
            wall_blocks_images = []  #某待分割图像的幕墙块图像集合
            for wall_block_mask in self.images_segment_masks[i]:
                masking=image.copy()
                masking[~wall_block_mask]=0
                indices=np.argwhere(wall_block_mask)
                y1,x1=np.min(indices,axis=0)
                y2,x2=np.max(indices,axis=0)
                masking=masking[y1:y2,x1:x2]
                masking=erosion(masking)
                corners=find_corners(masking)
                masking=remove_black(masking)
                masking=geometric_correction(masking,corners)
                wall_blocks_images.append(masking)
            
            self.wall_blocks_images_lists.append(wall_blocks_images)
        return self.wall_blocks_images_lists
