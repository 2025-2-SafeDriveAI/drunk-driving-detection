# geometry_utils.py (변경 없음, 원본 유지)

import cv2
import numpy as np
from config import *

# 아래 두 상수는 config에 없으므로, 여기서 계산하거나 config에서 가져와야 함.
# 여기서는 config의 상수들을 이용하여 계산이 필요합니다.
STANDARD_LANE_WIDTH_PX = LANE_WIDTH_M / PIXEL_TO_METER_FACTOR
HALF_LANE_WIDTH_PX = STANDARD_LANE_WIDTH_PX / 2

class HomographyTransformer:
    # ... (중략: __init__ 및 transform 메서드) ...
    def __init__(self):
        self.M = None
        self.Minv = None
        self.bev_initialized = False
        self.BEV_SCALE_FACTOR_PPM = 0.0
        self.src_points = None
        self.BEV_SIZE = BEV_SIZE

    def initialize_bev_params(self, width, height):
        """투영 행렬(M, Minv) 및 스케일 초기화"""
        if self.bev_initialized: return

        # 1. Source Points (원본 이미지)
        bottom_y = height - 10
        top_y = int(height * 0.6) # 소실점 부근
        
        # config 상수 사용
        half_lane = HALF_LANE_WIDTH_PX
        x_top_offset = width * 0.05
        
        src_points = np.float32([
            [width // 2 - x_top_offset, top_y],       # 좌상
            [width // 2 + x_top_offset, top_y],       # 우상
            [width // 2 - half_lane, bottom_y],       # 좌하
            [width // 2 + half_lane, bottom_y]        # 우하
        ])
        
        # ... (중략: 2~4단계) ...
        # 2. Destination Points (BEV)
        BEV_W, BEV_H = self.BEV_SIZE
        margin_x = (BEV_W - BEV_LANE_WIDTH_PX) / 2

        dst_points = np.float32([
            [margin_x, 0],         # 좌상
            [BEV_W - margin_x, 0],     # 우상
            [margin_x, BEV_H],         # 좌하
            [BEV_W - margin_x, BEV_H]  # 우하
        ])
        
        # 3. 행렬 계산
        self.M = cv2.getPerspectiveTransform(src_points, dst_points)
        self.Minv = cv2.getPerspectiveTransform(dst_points, src_points)
        
        # 4. 스케일 계산
        self.BEV_SCALE_FACTOR_PPM = BEV_LANE_WIDTH_PX / LANE_WIDTH_M
        
        self.bev_initialized = True
        self.src_points = src_points
        
        # ... (중략: transform_point_to_bev, transform_points_to_world, get_closest_lanes) ...
        
    def transform_point_to_bev(self, x, y):
        if not self.bev_initialized: return None
        pt_array = np.float32([[[x, y]]])
        bev_pt = cv2.perspectiveTransform(pt_array, self.M)[0][0]
        return bev_pt

    def transform_points_to_world(self, bev_points_list):
        if not self.bev_initialized or not bev_points_list: return []
        pts_array = np.array(bev_points_list, dtype=np.float32).reshape(-1, 1, 2)
        world_pts = cv2.perspectiveTransform(pts_array, self.Minv)
        return world_pts

    def get_closest_lanes(self, all_lanes_coords, mid_x, height):
        """
        차량 중심 기준 가장 가까운 차선 쌍 반환
        """
        # ... (로직 생략, 원본과 동일)
        lane_metrics = []
        for pts in all_lanes_coords:
             if len(pts) < 3: continue
             avg_x = np.mean(pts[:, 0])
             lane_metrics.append((avg_x, pts))

        left_candidates = [(x, pts) for (x, pts) in lane_metrics if x < mid_x]
        right_candidates = [(x, pts) for (x, pts) in lane_metrics if x > mid_x]

        left_lane = max(left_candidates, key=lambda t: t[0])[1] if left_candidates else None
        right_lane = min(right_candidates, key=lambda t: t[0])[1] if right_candidates else None

        result = []
        if left_lane is not None: result.append(left_lane)
        if right_lane is not None: result.append(right_lane)

        # 차선 폭 이상 시 가상 차선 생성 로직
        if len(result) == 2:
            if result[0][-1][0] > result[1][-1][0]: result.reverse()
            width_px = result[1][-1][0] - result[0][-1][0]
            
            # 여기서 STANDARD_LANE_WIDTH_PX와 HALF_LANE_WIDTH_PX 사용
            if width_px > (STANDARD_LANE_WIDTH_PX * 1.5):
                fallback_y = int(height * 0.9)
                fallback_left = np.array([[mid_x - HALF_LANE_WIDTH_PX, fallback_y], [mid_x - HALF_LANE_WIDTH_PX, height]], dtype=np.int32)
                fallback_right = np.array([[mid_x + HALF_LANE_WIDTH_PX, fallback_y], [mid_x + HALF_LANE_WIDTH_PX, height]], dtype=np.int32)
                return [fallback_left, fallback_right]

        return result