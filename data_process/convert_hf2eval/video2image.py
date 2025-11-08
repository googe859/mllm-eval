# 在文件末尾添加以下代码
import cv2
import os
from tqdm import tqdm
from decord import VideoReader
import numpy as np
from multiprocessing import Pool, cpu_count

def extract_frames(video_info):
    """按指定fps提取视频帧并保存为jpg图片"""
    video_path, output_dir, fps = video_info
    
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    try:
        # 使用VideoReader打开视频
        vr = VideoReader(video_path)
        if len(vr) == 0:
            print(f"Error: 无法打开视频 {video_path}")
            return
        
        # 获取视频信息
        video_fps = vr.get_avg_fps()
        frame_interval = int(video_fps / fps)
        total_frames = len(vr)
        
        # 计算需要提取的帧的索引
        frame_indices = list(range(0, total_frames, frame_interval))
        frames = vr.get_batch(frame_indices).asnumpy()  # 转换为numpy数组
        
        # 保存帧
        for idx in range(len(frames)):
            # 转换为OpenCV格式（BGR）
            frame = frames[idx]
            frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            
            # 保存帧为jpg
            output_path = os.path.join(output_dir, f"frame_{idx:05d}.jpg")
            cv2.imwrite(output_path, frame)
    except Exception as e:
        print(f"处理视频 {video_path} 时出错: {str(e)}")
        return
def main():
    # 处理视频目录下的所有mp4文件
    video_dir = "/global_data/pretrain_intern/duyifan/dataset/VideoMME/videos"
    output_base_dir = "/global_data/pretrain_intern/duyifan/dataset/VideoMME/frames"

    # 获取所有mp4文件
    video_files = [f for f in os.listdir(video_dir) if f.endswith('.mp4')]
    
    # 准备进程池的参数
    process_args = []
    for video_file in video_files:
        video_path = os.path.join(video_dir, video_file)
        video_name = os.path.splitext(video_file)[0]
        output_dir = os.path.join(output_base_dir, video_name)
        process_args.append((video_path, output_dir, 1))  # fps=1
    
    # 使用进程池并行处理
    num_processes = max(1, cpu_count() - 2)  # 留出2个CPU核心给系统
    with Pool(num_processes) as pool:
        list(tqdm(
            pool.imap(extract_frames, process_args),
            total=len(process_args),
            desc="处理视频"
        ))

if __name__ == '__main__':
    main()