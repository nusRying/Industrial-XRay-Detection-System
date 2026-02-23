import cv2
import numpy as np
import os
import time
from datetime import datetime

class XRayDetector:
    def __init__(self, mock_hw=True):
        self.mock_hw = mock_hw
        self.scanning_status = False
        self.black_area_threshold = 1500
        self.sensitivity_px = 5
        self.prev_gs_plate = None
        self.prev_total_panel = 0
        
        # Hardware placeholders
        self.ni_task_ch1 = None
        self.ni_task_ch2 = None
        
        if not self.mock_hw:
            try:
                import nidaqmx
                from nidaqmx.constants import LineGrouping
                self.ni_task_ch1 = nidaqmx.Task()
                self.ni_task_ch1.do_channels.add_do_chan("Dev1/port0/line0")
                self.ni_task_ch2 = nidaqmx.Task()
                self.ni_task_ch2.do_channels.add_do_chan("Dev1/port0/line1")
            except Exception as e:
                print(f"Hardware init failed: {e}. Falling back to mock mode.")
                self.mock_hw = True

    def process_frame(self, frame):
        """
        Mirroring the logic from MATLAB's loop:
        1. Color filtering (Erde)
        2. Grayscale conversion
        3. Noise filtering (Average filter)
        4. Cropping
        5. Median filtering
        6. Sensitivity/Contrast adjustment
        7. Bounding box & Foreign object detection
        """
        if frame is None:
            return None, {}

        results = {
            "object_detected": False,
            "total_black_pixels": 0,
            "fo_amount": 0,
            "diff_cor": 1.0,
            "panel_diff": 0,
            "status_text": "No Foreign Object"
        }

        # 1. Erde (Soil) Filtering - Color thresholding
        # MATLAB: r:0-255, g:40-230, b:60-215
        # OpenCV is BGR
        lower_erde = np.array([60, 40, 0])
        upper_erde = np.array([215, 230, 255])
        mask_erde = cv2.inRange(frame, lower_erde, upper_erde)
        
        # Filter out soil: replace non- Erde pixels with white (255)
        fo_non_erde = frame.copy()
        fo_non_erde[mask_erde == 0] = [255, 255, 255]
        
        # 2. Convert to Grayscale
        gs = cv2.cvtColor(fo_non_erde, cv2.COLOR_BGR2GRAY)
        
        # 3. Noise filtering (Average filter 4x4)
        kernel = np.ones((4,4), np.float32)/16
        gs_fil = cv2.filter2D(gs, -1, kernel)
        
        # 4. Cropping (Mirroring MATLAB [2 52 xSub ySub])
        rows, cols = gs_fil.shape
        x_sub, y_sub = cols - 4, rows - 54
        gs_cropped = gs_fil[52:52+y_sub, 2:2+x_sub]
        frame_cropped = frame[52:52+y_sub, 2:2+x_sub]
        
        # 5. Median Filter [1 5]
        # medianBlur expects a single integer ksize
        gs_med = cv2.medianBlur(gs_cropped, 5) # Close to [1 5]
        
        # 6. Contrast Adjustment (imadjust in MATLAB)
        # MATLAB: [0.1 1] -> [0 1]
        gs_adjusted = cv2.normalize(gs_med, None, 0, 255, cv2.NORM_MINMAX)
        
        # 7. Plate Detection (Binarization & Filling)
        _, i_bw_panel = cv2.threshold(gs_adjusted, 127, 255, cv2.THRESH_BINARY_INV)
        kernel_fill = np.ones((5,5), np.uint8)
        i_bw_filled = cv2.morphologyEx(i_bw_panel, cv2.MORPH_CLOSE, kernel_fill)
        
        # Find plate contour
        contours, _ = cv2.findContours(i_bw_filled, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        gs_plate = gs_adjusted.copy()
        bbox = None
        if contours:
            largest_cnt = max(contours, key=cv2.contourArea)
            if cv2.contourArea(largest_cnt) > 5000: # Min area for plate
                x, y, w, h = cv2.boundingRect(largest_cnt)
                bbox = (x, y, w, h)
                
                # Isolate plate area for FO detection
                mask_plate = np.zeros_like(gs_adjusted)
                cv2.drawContours(mask_plate, [largest_cnt], -1, 255, -1)
                gs_plate[mask_plate == 0] = 255
        
        # 8. Foreign Object (FO) Detection
        # Logic: Pixels < threshold in the plate region
        # MATLAB: fo = (gsPlate > darkBoundaries)
        mean_intensity = np.mean(gs_plate[gs_plate < 252]) if np.any(gs_plate < 252) else 255
        boundaries = mean_intensity * (self.sensitivity_px / 100.0)
        dark_threshold = mean_intensity - boundaries
        
        fo_mask = cv2.threshold(gs_plate, dark_threshold, 255, cv2.THRESH_BINARY_INV)[1]
        
        # Morphological clean up
        kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        fo_clean = cv2.morphologyEx(fo_mask, cv2.MORPH_CLOSE, kernel_close)
        
        # Filter small noise (bwareafilt [200 10000])
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(fo_clean)
        final_fo_mask = np.zeros_like(fo_clean)
        total_black_pixels = 0
        
        fo_bboxes = []
        for i in range(1, num_labels):
            area = stats[i, cv2.CC_STAT_AREA]
            if 200 <= area <= 10000:
                final_fo_mask[labels == i] = 255
                total_black_pixels += area
                fo_bboxes.append(stats[i, :4]) # x, y, w, h

        # 9. Organic/Non-Organic logic
        # MATLAB: channel1Max = 190 (RED)
        # OpenCV BGR: frame_cropped[:,:,2] is Red
        non_org_mask = (frame_cropped[:,:,2] <= 190).astype(np.uint8) * 255
        se_metal = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        non_org_clean = cv2.morphologyEx(non_org_mask, cv2.MORPH_OPEN, se_metal)
        fo_amount = np.sum(non_org_clean == 255)

        # 10. Comparison with previous frame
        diff_cor = 1.0
        if self.prev_gs_plate is not None:
            # Correlation coefficient
            if gs_plate.shape == self.prev_gs_plate.shape:
                res = cv2.matchTemplate(gs_plate, self.prev_gs_plate, cv2.TM_CCOEFF_NORMED)
                diff_cor = res[0][0]
        
        total_panel = np.sum(gs_adjusted)
        panel_diff = total_panel - self.prev_total_panel
        
        # Final Decision
        results["total_black_pixels"] = total_black_pixels
        results["fo_amount"] = fo_amount
        results["diff_cor"] = diff_cor
        results["panel_diff"] = panel_diff
        
        if bbox:
            if diff_cor <= 0.95 and abs(panel_diff) > 600:
                if total_black_pixels > self.black_area_threshold or (fo_amount > 2500 and diff_cor <= 0.94):
                    results["object_detected"] = True
                    results["status_text"] = "FOREIGN OBJECT DETECTED"
                    self.trigger_hardware(True)
                else:
                    self.trigger_hardware(False)
        
        self.prev_gs_plate = gs_plate.copy()
        self.prev_total_panel = total_panel
        
        return results, {
            "original": frame_cropped,
            "processed": gs_plate,
            "fo_mask": final_fo_mask,
            "bbox": bbox,
            "fo_bboxes": fo_bboxes
        }

    def trigger_hardware(self, stop):
        if self.mock_hw:
            if stop:
                pass # print("MOCK HW: STOP CONVEYOR")
            return
            
        try:
            self.ni_task_ch1.write(bool(stop))
            # Watchdog logic would go here
        except Exception as e:
            print(f"Hardware write failed: {e}")

    def save_results(self, frame, status):
        curr_date = datetime.now().strftime('%Y-%m-%d')
        tag = "Bad" if status else "Good"
        folder = os.path.join("XRay_Results", curr_date, tag)
        os.makedirs(folder, exist_ok=True)
        
        filename = datetime.now().strftime('%Y-%m-%d %H-%M-%S-%f')[:-3] + ".png"
        path = os.path.join(folder, filename)
        cv2.imwrite(path, frame)
        return path
