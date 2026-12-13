"""Local post-processing helpers from the inspection backend."""

import cv2
import numpy as np


def check_same_pixel(image, center_pos, search_area):
    center_x,center_y=center_pos[0],center_pos[1]
    uniform_pixel_val=image[center_y,center_x]
    for x in range(center_x-search_area,center_x+search_area+1):
        for y in range(center_y-search_area,center_y+search_area+1):
            if image[y,x]!=uniform_pixel_val:
                return False
    return True


def cor(origin_image,binary_image):
    origin_gray = cv2.cvtColor(origin_image, cv2.COLOR_BGR2GRAY)
    segmented_gray = binary_image.copy()
    
    # 获取底色像素值
    height, width = origin_gray.shape
    print("height, width: ", height, width)
    search_area=5
    stride=50
    check_left_up=[0+search_area, 0+search_area]
    check_width=(width-1-search_area)-check_left_up[0]
    check_height=(height-1-search_area)-check_left_up[1]
    check_poses=[]
    check_pos=check_left_up.copy()
    while check_pos[0]<=width-1-search_area:
        check_poses.append(check_pos.copy())
        check_poses.append([check_pos[0],check_pos[1]+check_height])
        check_pos[0]=check_pos[0]+stride    
    check_pos=check_left_up.copy()
    while check_pos[1]<=height-1-search_area:
        check_poses.append(check_pos.copy())
        check_poses.append([check_pos[0]+check_width,check_pos[1]])
        check_pos[1]=check_pos[1]+stride
 
    # 遍历四个角的像素值
    color_fill_issue=False
    for i, (x, y) in enumerate(check_poses):
        if check_same_pixel(origin_gray, (x, y), search_area)==True:
            color_fill_issue=True
            # background_color=origin_gray[y, x]
            start_point=(x, y)
            flood_fill_mask = np.zeros((origin_gray.shape[0] + 2, origin_gray.shape[1] + 2), np.uint8)
            flood_fill_flags = 4 | (255 << 8)
            cv2.floodFill(origin_gray, flood_fill_mask, start_point, 0, 0, 0, flood_fill_flags)
    
    if color_fill_issue:
        # 将非填充区域全部置为白色，以防将裂缝也识别为边缘
        origin_gray[origin_gray > 0] = 255
        # 应用Canny边缘检测
        edges = cv2.Canny(origin_gray, 50, 200)
        # 定义膨胀的结构元素
        kernel = np.ones((60,60), np.uint8)  # 这里使用了20x20的正方形结构元素，大小可以根据需要调整
        dilated_edges = cv2.dilate(edges, kernel, iterations=1)  # iterations 控制膨胀的次数，可以根据需要调整

        # 用识别出来的填充色边缘去覆盖掉原分割后图像中检测出来的“裂缝”
        segmented_gray[dilated_edges==255]=0
        
        return segmented_gray
    else:
        return binary_image
