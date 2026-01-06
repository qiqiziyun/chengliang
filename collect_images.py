import cv2
import os
import time
import numpy as np

def collect_images():
    # 创建保存图片的目录
    save_dir = "collected_images"
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
        print(f"已创建目录: {save_dir}")

    # 打开摄像头
    # 优先尝试 1 和 2 (外接)，最后才试 0 (内置)
    priority_indexes = [1, 2, 0]
    cap = None
    camera_index = -1
    
    for i in priority_indexes:
        print(f"正在尝试连接摄像头索引 {i} ...")
        # 强制使用 DirectShow 后端
        temp_cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
        
        if not temp_cap.isOpened():
             print(f"  -> DirectShow 失败，尝试默认后端...")
             temp_cap = cv2.VideoCapture(i)

        if temp_cap.isOpened():
            ret, _ = temp_cap.read()
            if ret:
                print(f"--> 成功打开摄像头索引: {i}")
                cap = temp_cap
                camera_index = i
                break
            else:
                print(f"--> 索引 {i} 打开了但无法读取画面")
                temp_cap.release()
        else:
            print(f"--> 无法打开摄像头索引 {i}")

    if cap is None:
        print("\n[错误] 未能找到任何可用的摄像头！")
        return

    print(f"最终使用摄像头索引: {camera_index}")
    
    # 设置分辨率
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    if not cap.isOpened():
        print("无法打开摄像头")
        return

    # 初始化变量用于稳定检测
    last_frame_gray = None
    stable_start_time = None
    last_save_time = 0
    has_captured_current_round = False # 防止单次稳定重复采集
    zero_ref_gray = None # 0.0 基准图 (灰度)
    
    # --- 参数设置 ---
    # 灵敏度：差异值阈值 (越小越灵敏，太大可能忽略微小晃动)
    # 改为 3.0，更严格，手轻微抖动也会被检测到，防止误拍手
    STABILITY_THRESHOLD = 3.0   
    
    # 稳定时长：需要保持稳定的时间 (秒)
    # 改为 2.5 秒，防止放东西过程中的短暂停顿被误判
    MIN_STABILITY_DURATION = 2.5 
    
    # 冷却时间：拍照后的冷却时间 (秒)
    SAVE_COOLDOWN = 3.0          
    
    ZERO_FILTER_THRESHOLD = 15.0
    
    # ROI 设置：只检测画面中央区域的稳定性，避免边缘背景干扰
    # 格式: (x_start_ratio, y_start_ratio, width_ratio, height_ratio)
    ROI_RECT = (0.25, 0.4, 0.5, 0.4) 

    print("开始自动采集图片...")
    print("模式：像素级稳定检测 (无OCR)")
    print("请将物品放置在秤上，当画面稳定不变时将自动拍照 (每轮只拍一张)")
    print("按 's' 键手动保存")
    print("按 'z' 键重置 0.0 基准")
    print("按 'q' 键退出")

    count = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            print("无法读取画面")
            break
            
        current_time = time.time()
        
        # 转灰度图
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # 提取 ROI (感兴趣区域) 进行检测
        h, w = gray.shape
        rx = int(w * ROI_RECT[0])
        ry = int(h * ROI_RECT[1])
        rw = int(w * ROI_RECT[2])
        rh = int(h * ROI_RECT[3])
        
        roi_gray = gray[ry:ry+rh, rx:rx+rw]
        
        # 高斯模糊，去除噪点干扰
        roi_blur = cv2.GaussianBlur(roi_gray, (21, 21), 0)
        
        diff_score = 0
        status_text = "Init..."
        status_color = (0, 0, 255)
        
        if last_frame_gray is None:
            last_frame_gray = roi_blur
        else:
            # 计算当前帧与上一帧的差异
            frame_delta = cv2.absdiff(last_frame_gray, roi_blur)
            diff_score = np.mean(frame_delta) # 计算平均差异值
            
            last_frame_gray = roi_blur # 更新上一帧
            
            # --- 稳定判定逻辑 ---
            if diff_score < STABILITY_THRESHOLD:
                # 画面变化很小，认为稳定
                if stable_start_time is None:
                    stable_start_time = current_time
                
                stable_duration = current_time - stable_start_time
                
                if stable_duration >= MIN_STABILITY_DURATION:
                    status_text = "Stable"
                    status_color = (0, 255, 0) # 绿色
                    
                    # 只有当前轮次未采集，且冷却时间已过
                    if not has_captured_current_round and (current_time - last_save_time > SAVE_COOLDOWN):
                        # --- 零点/重复 过滤逻辑 ---
                        is_zero_image = False
                        
                        if zero_ref_gray is None:
                            # 第一次稳定，默认为 0.0 参考图
                            zero_ref_gray = roi_blur.copy()
                            print("[系统] 已设置当前画面为 0.0 参考基准，不保存此图。")
                            is_zero_image = True
                        else:
                            # 计算与 0.0 参考图的差异
                            zero_diff = cv2.absdiff(zero_ref_gray, roi_blur)
                            zero_score = np.mean(zero_diff)
                            
                            if zero_score < ZERO_FILTER_THRESHOLD:
                                is_zero_image = True
                                print(f"[跳过] 判定为 0.0/空秤 (与基准差异: {zero_score:.2f})")
                            else:
                                print(f"[检测] 有效物品 (与基准差异: {zero_score:.2f})")

                        # 只有不是 0.0 图片才保存
                        if not is_zero_image:
                            timestamp = time.strftime("%Y%m%d_%H%M%S", time.localtime())
                            filename = os.path.join(save_dir, f"stable_{timestamp}_{count}.jpg")
                            cv2.imwrite(filename, frame)
                            print(f"[自动保存] 画面稳定 | 文件: {filename}")
                            count += 1
                            last_save_time = current_time
                            # 视觉反馈：闪一下白框
                            cv2.rectangle(frame, (0, 0), (w, h), (255, 255, 255), 10)
                        
                        # 无论是否保存，都标记本轮已处理，防止反复触发
                        has_captured_current_round = True 
                else:
                    status_text = f"Hold: {stable_duration:.1f}s"
                    status_color = (0, 255, 255) # 黄色
            else:
                # 画面在动
                stable_start_time = None
                status_text = f"Move: {diff_score:.1f}"
                status_color = (0, 0, 255) # 红色
                has_captured_current_round = False # 重置采集状态，允许下一次稳定时采集

        # --- 界面显示 ---
        # 画出 ROI 框 (绿色虚线框示意检测区域)
        cv2.rectangle(frame, (rx, ry), (rx+rw, ry+rh), (0, 255, 0), 1)
        cv2.putText(frame, "Detection Area", (rx, ry-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        
        # 显示状态和差异值
        cv2.putText(frame, f"{status_text} (Diff: {diff_score:.1f})", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, status_color, 2)
        
        cv2.imshow('Auto Image Collection', frame)

        if cv2.getWindowProperty('Auto Image Collection', cv2.WND_PROP_VISIBLE) < 1:
            print("窗口已关闭")
            break

        key = cv2.waitKey(1) & 0xFF
        if key == ord('s'):
            timestamp = time.strftime("%Y%m%d_%H%M%S", time.localtime())
            filename = os.path.join(save_dir, f"manual_{timestamp}_{count}.jpg")
            cv2.imwrite(filename, frame)
            print(f"手动保存: {filename}")
            count += 1
        elif key == ord('q'):
            print("退出采集")
            break
        elif key == ord('z'):
            zero_ref_gray = None
            print("[重置] 0.0 基准已清除，下次稳定时将重新校准。")

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    collect_images()
