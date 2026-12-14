import argparse
import base64
import wave
import os
import sys
import atexit
import msvcrt
from datetime import datetime

def diagnostic(message):
    print(f'[{datetime.now().isoformat(timespec="milliseconds")}] {message}', flush=True)

diagnostic(f'Process started: pid={os.getpid()}')

# Windows releases the byte-range lock when the process exits, including on errors.
# The persistent file is only a lock anchor; it is not evidence of a running job.
if __name__ == '__main__':
    diagnostic('Lock acquisition started')
    _lock_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'nexus_benchmark.lock')
    _lock_file = open(_lock_path, 'a+b')
    try:
        _lock_file.seek(0)
        msvcrt.locking(_lock_file.fileno(), msvcrt.LK_NBLCK, 1)
        diagnostic('Lock acquired')
    except OSError:
        print('Another cooperating NexusAI benchmark holds the lock.', file=sys.stderr)
        _lock_file.close()
        sys.exit(2)
    def _release_benchmark_lock():
        try:
            _lock_file.seek(0)
            msvcrt.locking(_lock_file.fileno(), msvcrt.LK_UNLCK, 1)
        finally:
            _lock_file.close()
    atexit.register(_release_benchmark_lock)
diagnostic('Imports started')
from omegaconf import OmegaConf
import numpy as np
import cv2
diagnostic('Importing PyTorch')
import torch
diagnostic('PyTorch imported')
import glob
import pickle
import sys
from tqdm import tqdm
import copy
import json
from transformers import WhisperModel

from musetalk.utils.face_parsing import FaceParsing
from musetalk.utils.utils import datagen
from musetalk.utils.preprocessing import get_landmark_and_bbox, read_imgs
from musetalk.utils.blending import get_image_prepare_material, get_image_blending
from musetalk.utils.utils import load_all_model
from musetalk.utils.audio_processor import AudioProcessor

import shutil
import threading
import queue
import time
import subprocess

def checkpoint_memory(label):
    torch.cuda.synchronize(device)
    free, total = torch.cuda.mem_get_info(device)
    stats = torch.cuda.memory_stats(device)
    print(f"MEMORY {label}: allocated={torch.cuda.memory_allocated(device)/2**20:.1f} MiB reserved={torch.cuda.memory_reserved(device)/2**20:.1f} MiB free={free/2**20:.1f} MiB device_used={(total-free)/2**20:.1f} MiB inactive_split={stats.get('inactive_split_bytes.all.current', 0)/2**20:.1f} MiB", flush=True)
    if free < 768 * 2**20:
        raise RuntimeError('Memory guard: less than 768 MiB free')
from contextlib import nullcontext
from collections import Counter
from torch.nn.attention import SDPBackend, sdpa_kernel
diagnostic('Imports completed')


def fast_check_ffmpeg():
    try:
        subprocess.run(["ffmpeg", "-version"], capture_output=True, check=True)
        return True
    except:
        return False


def video2imgs(vid_path, save_path, ext='.png', cut_frame=10000000):
    cap = cv2.VideoCapture(vid_path)
    count = 0
    while True:
        if count > cut_frame:
            break
        ret, frame = cap.read()
        if ret:
            cv2.imwrite(f"{save_path}/{count:08d}.png", frame)
            count += 1
        else:
            break


def osmakedirs(path_list):
    for path in path_list:
        os.makedirs(path) if not os.path.exists(path) else None


@torch.no_grad()
class Avatar:
    def __init__(self, avatar_id, video_path, bbox_shift, batch_size, preparation):
        self.avatar_id = avatar_id
        self.video_path = video_path
        self.bbox_shift = bbox_shift
        # 根据版本设置不同的基础路径
        if args.version == "v15":
            self.base_path = f"./results/{args.version}/avatars/{avatar_id}"
        else:  # v1
            self.base_path = f"./results/avatars/{avatar_id}"
            
        self.avatar_path = self.base_path
        self.full_imgs_path = f"{self.avatar_path}/full_imgs"
        self.coords_path = f"{self.avatar_path}/coords.pkl"
        self.latents_out_path = f"{self.avatar_path}/latents.pt"
        self.video_out_path = f"{self.avatar_path}/vid_output/"
        self.mask_out_path = f"{self.avatar_path}/mask"
        self.mask_coords_path = f"{self.avatar_path}/mask_coords.pkl"
        self.avatar_info_path = f"{self.avatar_path}/avator_info.json"
        self.avatar_info = {
            "avatar_id": avatar_id,
            "video_path": video_path,
            "bbox_shift": bbox_shift,
            "version": args.version
        }
        self.preparation = preparation
        self.batch_size = batch_size
        self.idx = 0
        self.init()

    def init(self):
        if self.preparation:
            if os.path.exists(self.avatar_path):
                response = input(f"{self.avatar_id} exists, Do you want to re-create it ? (y/n)")
                if response.lower() == "y":
                    shutil.rmtree(self.avatar_path)
                    print("*********************************")
                    print(f"  creating avator: {self.avatar_id}")
                    print("*********************************")
                    osmakedirs([self.avatar_path, self.full_imgs_path, self.video_out_path, self.mask_out_path])
                    self.prepare_material()
                else:
                    self.input_latent_list_cycle = torch.load(self.latents_out_path)
                    with open(self.coords_path, 'rb') as f:
                        self.coord_list_cycle = pickle.load(f)
                    input_img_list = glob.glob(os.path.join(self.full_imgs_path, '*.[jpJP][pnPN]*[gG]'))
                    input_img_list = sorted(input_img_list, key=lambda x: int(os.path.splitext(os.path.basename(x))[0]))
                    self.frame_list_cycle = read_imgs(input_img_list)
                    with open(self.mask_coords_path, 'rb') as f:
                        self.mask_coords_list_cycle = pickle.load(f)
                    input_mask_list = glob.glob(os.path.join(self.mask_out_path, '*.[jpJP][pnPN]*[gG]'))
                    input_mask_list = sorted(input_mask_list, key=lambda x: int(os.path.splitext(os.path.basename(x))[0]))
                    self.mask_list_cycle = read_imgs(input_mask_list)
            else:
                print("*********************************")
                print(f"  creating avator: {self.avatar_id}")
                print("*********************************")
                osmakedirs([self.avatar_path, self.full_imgs_path, self.video_out_path, self.mask_out_path])
                self.prepare_material()
        else:
            if not os.path.exists(self.avatar_path):
                print(f"{self.avatar_id} does not exist, you should set preparation to True")
                sys.exit()

            with open(self.avatar_info_path, "r") as f:
                avatar_info = json.load(f)

            if avatar_info['bbox_shift'] != self.avatar_info['bbox_shift']:
                response = input(f" 【bbox_shift】 is changed, you need to re-create it ! (c/continue)")
                if response.lower() == "c":
                    shutil.rmtree(self.avatar_path)
                    print("*********************************")
                    print(f"  creating avator: {self.avatar_id}")
                    print("*********************************")
                    osmakedirs([self.avatar_path, self.full_imgs_path, self.video_out_path, self.mask_out_path])
                    self.prepare_material()
                else:
                    sys.exit()
            else:
                self.input_latent_list_cycle = torch.load(self.latents_out_path)
                with open(self.coords_path, 'rb') as f:
                    self.coord_list_cycle = pickle.load(f)
                input_img_list = glob.glob(os.path.join(self.full_imgs_path, '*.[jpJP][pnPN]*[gG]'))
                input_img_list = sorted(input_img_list, key=lambda x: int(os.path.splitext(os.path.basename(x))[0]))
                self.frame_list_cycle = read_imgs(input_img_list)
                with open(self.mask_coords_path, 'rb') as f:
                    self.mask_coords_list_cycle = pickle.load(f)
                input_mask_list = glob.glob(os.path.join(self.mask_out_path, '*.[jpJP][pnPN]*[gG]'))
                input_mask_list = sorted(input_mask_list, key=lambda x: int(os.path.splitext(os.path.basename(x))[0]))
                self.mask_list_cycle = read_imgs(input_mask_list)

    def prepare_material(self):
        print("preparing data materials ... ...")
        with open(self.avatar_info_path, "w") as f:
            json.dump(self.avatar_info, f)

        if os.path.isfile(self.video_path):
            video2imgs(self.video_path, self.full_imgs_path, ext='png')
        else:
            print(f"copy files in {self.video_path}")
            files = os.listdir(self.video_path)
            files.sort()
            files = [file for file in files if file.split(".")[-1] == "png"]
            for filename in files:
                shutil.copyfile(f"{self.video_path}/{filename}", f"{self.full_imgs_path}/{filename}")
        input_img_list = sorted(glob.glob(os.path.join(self.full_imgs_path, '*.[jpJP][pnPN]*[gG]')))

        print("extracting landmarks...")
        coord_list, frame_list = get_landmark_and_bbox(input_img_list, self.bbox_shift)
        input_latent_list = []
        idx = -1
        # maker if the bbox is not sufficient
        coord_placeholder = (0.0, 0.0, 0.0, 0.0)
        for bbox, frame in zip(coord_list, frame_list):
            idx = idx + 1
            if bbox == coord_placeholder:
                continue
            x1, y1, x2, y2 = bbox
            if args.version == "v15":
                y2 = y2 + args.extra_margin
                y2 = min(y2, frame.shape[0])
                coord_list[idx] = [x1, y1, x2, y2]  # 更新coord_list中的bbox
            crop_frame = frame[y1:y2, x1:x2]
            resized_crop_frame = cv2.resize(crop_frame, (256, 256), interpolation=cv2.INTER_LANCZOS4)
            latents = vae.get_latents_for_unet(resized_crop_frame)
            input_latent_list.append(latents)

        self.frame_list_cycle = frame_list + frame_list[::-1]
        self.coord_list_cycle = coord_list + coord_list[::-1]
        self.input_latent_list_cycle = input_latent_list + input_latent_list[::-1]
        self.mask_coords_list_cycle = []
        self.mask_list_cycle = []

        for i, frame in enumerate(tqdm(self.frame_list_cycle)):
            cv2.imwrite(f"{self.full_imgs_path}/{str(i).zfill(8)}.png", frame)

            x1, y1, x2, y2 = self.coord_list_cycle[i]
            if args.version == "v15":
                mode = args.parsing_mode
            else:
                mode = "raw"
            mask, crop_box = get_image_prepare_material(frame, [x1, y1, x2, y2], fp=fp, mode=mode)

            cv2.imwrite(f"{self.mask_out_path}/{str(i).zfill(8)}.png", mask)
            self.mask_coords_list_cycle += [crop_box]
            self.mask_list_cycle.append(mask)

        with open(self.mask_coords_path, 'wb') as f:
            pickle.dump(self.mask_coords_list_cycle, f)

        with open(self.coords_path, 'wb') as f:
            pickle.dump(self.coord_list_cycle, f)

        torch.save(self.input_latent_list_cycle, os.path.join(self.latents_out_path))

    def process_frames(self, res_frame_queue, video_len, skip_save_images):
        print(video_len)
        frame_processing_total = 0.0
        processed_frame_count = 0
        self.captured_frames = []
        self.first_frame_latency = None
        writer = None
        self.video_writer_error = None
        while True:
            if self.idx >= video_len:
                break
            try:
                res_frame = res_frame_queue.get(block=True, timeout=1)
            except queue.Empty:
                continue

            frame_start = time.perf_counter()
            cycle_index = self.idx + getattr(self, 'stream_frame_offset', 0)
            bbox = self.coord_list_cycle[cycle_index % (len(self.coord_list_cycle))]
            ori_frame = copy.deepcopy(self.frame_list_cycle[cycle_index % (len(self.frame_list_cycle))])
            x1, y1, x2, y2 = bbox
            try:
                res_frame = cv2.resize(res_frame.astype(np.uint8), (x2 - x1, y2 - y1))
            except:
                continue
            mask = self.mask_list_cycle[cycle_index % (len(self.mask_list_cycle))]
            mask_crop_box = self.mask_coords_list_cycle[cycle_index % (len(self.mask_coords_list_cycle))]
            combine_frame = get_image_blending(ori_frame,res_frame,bbox,mask,mask_crop_box)

            if getattr(self, 'stream_output_dir', None):
                frame_number = self.stream_frame_offset + self.idx
                frame_path = os.path.join(self.stream_output_dir, f'frame_{frame_number:08d}.jpg')
                if not cv2.imwrite(frame_path, combine_frame):
                    self.video_writer_error = 'Failed to write streaming frame'
                    break
                print('NEXUS_STREAM ' + json.dumps({'event': 'frame', 'index': frame_number,
                      'path': frame_path, 'seconds_since_start': time.perf_counter() - self.stream_started}), flush=True)

            if skip_save_images is False:
                cv2.imwrite(f"{self.avatar_path}/tmp/{str(self.idx).zfill(8)}.png", combine_frame)
            if args.capture_output:
                self.captured_frames.append(combine_frame.copy())
            if getattr(self, 'direct_video_output', None):
                try:
                    if writer is None:
                        height, width = combine_frame.shape[:2]
                        writer = cv2.VideoWriter(self.direct_video_output, cv2.VideoWriter_fourcc(*'mp4v'), self.direct_video_fps, (width, height))
                        if not writer.isOpened():
                            raise RuntimeError('Cannot open direct video writer')
                    writer.write(combine_frame)
                except Exception as exc:
                    self.video_writer_error = str(exc)
                    break
            self.idx = self.idx + 1
            frame_processing_total += time.perf_counter() - frame_start
            processed_frame_count += 1
            if processed_frame_count == 1:
                self.first_frame_latency = time.perf_counter() - self.inference_start_time

        if writer is not None:
            writer.release()
        self.frame_processing_total = frame_processing_total
        self.processed_frame_count = processed_frame_count

    @torch.no_grad()
    def inference(self, audio_path, out_vid_name, fps, skip_save_images):
        os.makedirs(self.avatar_path + '/tmp', exist_ok=True)
        print("start inference")
        diagnostic('Audio processing started')
        if args.offload_whisper and next(whisper.parameters()).device.type != device.type:
            restore_start = time.perf_counter()
            whisper.to(device=device, dtype=weight_dtype)
            checkpoint_memory('Whisper restored for audio')
            print(f'Whisper restore seconds: {time.perf_counter()-restore_start:.3f}', flush=True)
        ############################################## extract audio feature ##############################################
        start_time = time.time()
        # Extract audio features
        whisper_input_features, librosa_length = audio_processor.get_audio_feature(audio_path, weight_dtype=weight_dtype)
        whisper_chunks = audio_processor.get_whisper_chunk(
            whisper_input_features,
            device,
            weight_dtype,
            whisper,
            librosa_length,
            fps=fps,
            audio_padding_length_left=args.audio_padding_length_left,
            audio_padding_length_right=args.audio_padding_length_right,
        )
        print(f"processing audio:{audio_path} costs {(time.time() - start_time) * 1000}ms")
        diagnostic('Audio processing completed')
        checkpoint_memory('audio extracted')
        if args.offload_whisper:
            offload_start = time.perf_counter()
            whisper.to('cpu')
            checkpoint_memory('Whisper offloaded')
            print(f'Whisper offload seconds: {time.perf_counter()-offload_start:.3f}', flush=True)
        ############################################## inference batch by batch ##############################################
        video_num = len(whisper_chunks)
        res_frame_queue = queue.Queue()
        self.idx = 0
        batches = list(datagen(
            whisper_chunks,
            self.input_latent_list_cycle,
            self.batch_size,
            delay_frame=getattr(self, 'stream_frame_offset', 0)
        ))
        res_frame_list = []

        prep_total = 0.0
        unet_total = 0.0
        vae_total = 0.0
        queue_total = 0.0
        frame_count = 0

        torch.cuda.reset_peak_memory_stats(device)

        backend_map = {
            "flash": SDPBackend.FLASH_ATTENTION,
            "efficient": SDPBackend.EFFICIENT_ATTENTION,
            "cudnn": SDPBackend.CUDNN_ATTENTION,
            "math": SDPBackend.MATH,
        }

        def run_unet(audio_batch, latent_batch, profile=False):
            if args.timing_mode == "components":
                torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            audio_feature_batch = pe(audio_batch.to(device))
            latent_batch = latent_batch.to(device=device, dtype=unet.model.dtype)
            if args.channels_last:
                latent_batch = latent_batch.contiguous(memory_format=torch.channels_last)
            if args.timing_mode == "components":
                torch.cuda.synchronize(device)
            t1 = time.perf_counter()
            backend_context = (
                sdpa_kernel(backend_map[args.attention_backend])
                if args.attention_backend != "auto" else nullcontext()
            )

            def forward():
                with backend_context:
                    return unet.model(
                        latent_batch,
                        timesteps,
                        encoder_hidden_states=audio_feature_batch
                    ).sample

            if profile:
                with torch.profiler.profile(
                    activities=[
                        torch.profiler.ProfilerActivity.CPU,
                        torch.profiler.ProfilerActivity.CUDA,
                    ],
                    record_shapes=True,
                    profile_memory=True,
                ) as profiler:
                    if args.inference_mode:
                        with torch.inference_mode():
                            pred_latents = forward()
                    else:
                        pred_latents = forward()
                print("\n--- Attention profiler operators ---")
                for event in profiler.key_averages(group_by_input_shape=True):
                    name = event.key.lower()
                    if any(token in name for token in (
                        "scaled_dot_product", "flash", "efficient_attention",
                        "cudnn", "softmax", "bmm"
                    )):
                        print(
                            f"{event.key} | input_shapes={event.input_shapes} | "
                            f"calls={event.count} | cuda_ms={event.cuda_time_total / 1000:.3f}"
                        )
                print("--- Top CUDA operators ---")
                print(profiler.key_averages().table(
                    sort_by="cuda_time_total", row_limit=20
                ))
            elif args.inference_mode:
                with torch.inference_mode():
                    pred_latents = forward()
            else:
                pred_latents = forward()

            if not getattr(self, '_unet_memory_reported', False):
                checkpoint_memory('first UNet forward')
                self._unet_memory_reported = True

            if args.timing_mode == "components":
                torch.cuda.synchronize(device)
            t2 = time.perf_counter()
            return pred_latents, (t0, t1, t2)

        def decode(pred_latents):
            pred_latents = pred_latents.to(device=device, dtype=vae.vae.dtype)
            if args.channels_last:
                pred_latents = pred_latents.contiguous(memory_format=torch.channels_last)
            recon = vae.decode_latents(pred_latents)
            if not getattr(self, '_vae_memory_reported', False):
                checkpoint_memory('first VAE decode')
                self._vae_memory_reported = True
            if args.timing_mode == "components":
                torch.cuda.synchronize(device)
            return recon

        if args.warmup_iterations:
            warm_audio, warm_latent = batches[0]
            for _ in range(args.warmup_iterations):
                warm_prediction, _ = run_unet(warm_audio, warm_latent)
                _ = decode(warm_prediction)
            torch.cuda.synchronize(device)
            print(f"Warmed up with {args.warmup_iterations} UNet/VAE iterations")

        self.inference_start_time = time.perf_counter()
        diagnostic('Inference started')
        process_thread = threading.Thread(
            target=self.process_frames,
            args=(res_frame_queue, video_num, skip_save_images)
        )
        process_thread.start()
        start_time = self.inference_start_time

        for i, (whisper_batch, latent_batch) in enumerate(tqdm(batches, total=len(batches), disable=True)):
            if args.timing_mode == "components":
                torch.cuda.synchronize(device)
            pred_latents, (t0, t1, t2) = run_unet(
                whisper_batch,
                latent_batch,
                profile=args.profile_attention and i == 0
            )
            recon = decode(pred_latents)
            t3 = time.perf_counter()
            for res_frame in recon:
                res_frame_queue.put(res_frame)
            t4 = time.perf_counter()
            if args.timing_mode == "components":
                prep_total += t1 - t0
                unet_total += t2 - t1
                vae_total += t3 - t2
                queue_total += t4 - t3
            frame_count += len(recon)

        torch.cuda.synchronize(device)
        producer_end = time.perf_counter()
        process_thread.join()
        if self.video_writer_error:
            raise RuntimeError('Direct video output failed: ' + self.video_writer_error)
        consumer_end = time.perf_counter()
        checkpoint_memory('inference complete')
        total_time = consumer_end - start_time
        overall_fps = frame_count / total_time if total_time > 0 else 0.0

        print("\n========== NEXUSAI PERFORMANCE PROFILE ==========")
        print(f"Generated frames: {frame_count}")
        print(f"Frames processed: {self.processed_frame_count}")
        if args.timing_mode == "components":
            print(f"Batch preparation: {prep_total:.3f} seconds")
            print(f"UNet inference: {unet_total:.3f} seconds")
            print(f"VAE decoding and transfer: {vae_total:.3f} seconds")
        print(f"Frame processing: {self.frame_processing_total:.3f} seconds")
        if args.timing_mode == "components":
            print(f"Queue insertion: {queue_total:.3f} seconds")
        print(f"Consumer remaining wait: {consumer_end - producer_end:.3f} seconds")
        print(f"Total generation time: {total_time:.3f} seconds")
        print(f"Overall throughput: {overall_fps:.2f} FPS")
        print(f"First-frame latency: {self.first_frame_latency:.3f} seconds")
        print(f"Peak allocated VRAM: {torch.cuda.max_memory_allocated(device) / 1024**2:.2f} MB")
        print(f"Peak reserved VRAM: {torch.cuda.max_memory_reserved(device) / 1024**2:.2f} MB")
        print("=================================================\n")

        if args.capture_output:
            np.savez_compressed(args.capture_output, frames=np.stack(self.captured_frames))
            print(f"Captured output frames: {args.capture_output}")

        return {
            "total_time": total_time,
            "fps": overall_fps,
            "first_frame_latency": self.first_frame_latency,
            "unet_time": unet_total if args.timing_mode == "components" else None,
            "vae_time": vae_total if args.timing_mode == "components" else None,
            "peak_allocated_mb": torch.cuda.max_memory_allocated(device) / 1024**2,
            "peak_reserved_mb": torch.cuda.max_memory_reserved(device) / 1024**2,
        }
        if args.skip_save_images is True:
            print('Total process time of {} frames without saving images = {}s'.format(
                video_num,
                total_time))
        else:
            print('Total process time of {} frames including saving images = {}s'.format(
                video_num,
                total_time))

        if out_vid_name is not None and args.skip_save_images is False:
            # optional
            cmd_img2video = f"ffmpeg -y -v warning -r {fps} -f image2 -i {self.avatar_path}/tmp/%08d.png -vcodec libx264 -vf format=yuv420p -crf 18 {self.avatar_path}/temp.mp4"
            print(cmd_img2video)
            os.system(cmd_img2video)

            output_vid = os.path.join(self.video_out_path, out_vid_name + ".mp4")  # on
            cmd_combine_audio = f"ffmpeg -y -v warning -i {audio_path} -i {self.avatar_path}/temp.mp4 {output_vid}"
            print(cmd_combine_audio)
            os.system(cmd_combine_audio)

            os.remove(f"{self.avatar_path}/temp.mp4")
            shutil.rmtree(f"{self.avatar_path}/tmp")
            print(f"result is save to {output_vid}")
        print("\n")


if __name__ == "__main__":
    '''
    This script is used to simulate online chatting and applies necessary pre-processing such as face detection and face parsing in advance. During online chatting, only UNet and the VAE decoder are involved, which makes MuseTalk real-time.
    '''

    parser = argparse.ArgumentParser()
    parser.add_argument("--version", type=str, default="v15", choices=["v1", "v15"], help="Version of MuseTalk: v1 or v15")
    parser.add_argument("--ffmpeg_path", type=str, default="./ffmpeg-4.4-amd64-static/", help="Path to ffmpeg executable")
    parser.add_argument("--gpu_id", type=int, default=0, help="GPU ID to use")
    parser.add_argument("--vae_type", type=str, default="sd-vae", help="Type of VAE model")
    parser.add_argument("--unet_config", type=str, default="./models/musetalk/musetalk.json", help="Path to UNet configuration file")
    parser.add_argument("--unet_model_path", type=str, default="./models/musetalk/pytorch_model.bin", help="Path to UNet model weights")
    parser.add_argument("--whisper_dir", type=str, default="./models/whisper", help="Directory containing Whisper model")
    parser.add_argument("--inference_config", type=str, default="configs/inference/realtime.yaml")
    parser.add_argument("--bbox_shift", type=int, default=0, help="Bounding box shift value")
    parser.add_argument("--result_dir", default='./results', help="Directory for output results")
    parser.add_argument("--extra_margin", type=int, default=10, help="Extra margin for face cropping")
    parser.add_argument("--fps", type=int, default=25, help="Video frames per second")
    parser.add_argument("--audio_padding_length_left", type=int, default=2, help="Left padding length for audio")
    parser.add_argument("--audio_padding_length_right", type=int, default=2, help="Right padding length for audio")
    parser.add_argument("--batch_size", type=int, default=20, help="Batch size for inference")
    parser.add_argument("--output_vid_name", type=str, default=None, help="Name of output video file")
    parser.add_argument("--use_saved_coord", action="store_true", help='Use saved coordinates to save time')
    parser.add_argument("--saved_coord", action="store_true", help='Save coordinates for future use')
    parser.add_argument("--parsing_mode", default='jaw', help="Face blending parsing mode")
    parser.add_argument("--left_cheek_width", type=int, default=90, help="Width of left cheek region")
    parser.add_argument("--right_cheek_width", type=int, default=90, help="Width of right cheek region")
    parser.add_argument("--skip_save_images",
                       action="store_true",
                       help="Whether skip saving images for better generation speed calculation",
                       )
    parser.add_argument("--channels_last", action="store_true",
                        help="Use channels-last memory format for UNet and VAE inference")
    parser.add_argument("--cudnn_benchmark", action="store_true",
                        help="Benchmark cuDNN kernels for fixed inference shapes")
    parser.add_argument("--unet_eval", action="store_true",
                        help="Set the UNet to evaluation mode")
    parser.add_argument("--inference_mode", action="store_true",
                        help="Run UNet forwards under torch.inference_mode()")
    parser.add_argument("--attention_backend",
                        choices=["auto", "flash", "efficient", "cudnn", "math"],
                        default="auto",
                        help="Force a PyTorch SDPA backend, or use automatic selection")
    parser.add_argument("--timing_mode", choices=["components", "total"],
                        default="components",
                        help="Use synchronized component timing or low-overhead total timing")
    parser.add_argument("--warmup_iterations", type=int, default=0,
                        help="Run discarded UNet/VAE warm-up iterations before timing")
    parser.add_argument("--profile_attention", action="store_true",
                        help="Capture PyTorch operator shapes and selected CUDA kernels")
    parser.add_argument("--capture_output", type=str, default=None,
                        help="Save composed output frames as a compressed NPZ for comparison")
    parser.add_argument("--trials", type=int, default=1,
                        help="Run sequential inference trials in one process")
    parser.add_argument('--cpu_fp16_load', action='store_true')
    parser.add_argument('--reference_fp32_transfer', action='store_true', help='Load checkpoints on CPU, transfer FP32 and convert to FP16 on GPU for reference validation')
    parser.add_argument('--offload_whisper', action='store_true')
    parser.add_argument('--worker', action='store_true', help='Keep models and avatar loaded; accept newline-delimited JSON requests on stdin')

    args = parser.parse_args()
    if args.warmup_iterations < 0:
        parser.error("--warmup_iterations must be non-negative")
    if args.trials < 1:
        parser.error("--trials must be at least one")

    # Configure ffmpeg path
    if not fast_check_ffmpeg():
        print("Adding ffmpeg to PATH")
        # Choose path separator based on operating system
        path_separator = ';' if sys.platform == 'win32' else ':'
        os.environ["PATH"] = f"{args.ffmpeg_path}{path_separator}{os.environ['PATH']}"
        if not fast_check_ffmpeg():
            print("Warning: Unable to find ffmpeg, please ensure ffmpeg is properly installed")

    # Set computing device
    diagnostic('CUDA initialization started')
    device = torch.device(f"cuda:{args.gpu_id}" if torch.cuda.is_available() else "cpu")
    diagnostic(f'CUDA initialization completed: {device}')
    if args.cudnn_benchmark:
        torch.backends.cudnn.benchmark = True
        print("cuDNN benchmark enabled")

    checkpoint_memory('before models')
    if args.cpu_fp16_load or args.reference_fp32_transfer:
        from musetalk.models.unet import PositionalEncoding
        from musetalk.models.vae import VAE
        from diffusers import UNet2DConditionModel, AutoencoderKL
        from types import SimpleNamespace
        import torchvision.transforms as transforms
        pe = PositionalEncoding(d_model=384).half().to(device)
        checkpoint_memory('positional encoding')
        with open(args.unet_config) as f:
            model = UNet2DConditionModel(**json.load(f))
        diagnostic('UNet checkpoint loading started')
        state = torch.load(args.unet_model_path, map_location='cpu', weights_only=True)
        model.load_state_dict(state)
        del state
        if args.reference_fp32_transfer:
            diagnostic('Reference UNet FP32 GPU transfer started')
            model = model.to(device)
            checkpoint_memory('reference UNet FP32 transfer')
            model = model.half()
            torch.cuda.empty_cache()
        else:
            diagnostic('UNet CPU FP16 conversion started')
            model = model.half()
            diagnostic('UNet GPU transfer started')
            model = model.to(device)
        unet = SimpleNamespace(model=model)
        diagnostic('UNet GPU transfer completed')
        checkpoint_memory('UNet CPU load FP16 transfer')
        vae = VAE.__new__(VAE)
        diagnostic('VAE checkpoint loading started')
        vae_model = AutoencoderKL.from_pretrained(os.path.join('models', args.vae_type))
        if args.reference_fp32_transfer:
            diagnostic('Reference VAE FP32 GPU transfer started')
            vae_model = vae_model.to(device)
            checkpoint_memory('reference VAE FP32 transfer')
            vae.vae = vae_model.half()
            torch.cuda.empty_cache()
        else:
            diagnostic('VAE CPU FP16 conversion started')
            vae_model = vae_model.half()
            diagnostic('VAE GPU transfer started')
            vae.vae = vae_model.to(device)
        diagnostic('VAE GPU transfer completed')
        vae.device = device
        vae.scaling_factor = vae.vae.config.scaling_factor
        vae.transform = transforms.Normalize(mean=[0.5]*3, std=[0.5]*3)
        vae._resized_img = 256
        vae._mask_tensor = vae.get_mask_tensor()
        checkpoint_memory('VAE CPU load FP16 transfer')
    else:
        vae, unet, pe = load_all_model(unet_model_path=args.unet_model_path, vae_type=args.vae_type, unet_config=args.unet_config, device=device)
        checkpoint_memory('existing combined model loader')
    timesteps = torch.tensor([0], device=device)

    pe = pe.half().to(device)
    vae.vae = vae.vae.half().to(device)
    unet.model = unet.model.half().to(device)
    print(f"UNet training mode before eval option: {unet.model.training}")
    if args.unet_eval:
        unet.model.eval()
        print("UNet evaluation mode enabled")
    if args.channels_last:
        vae.vae.to(memory_format=torch.channels_last)
        unet.model.to(memory_format=torch.channels_last)
        print("Channels-last memory format enabled for UNet and VAE")
    processor_counts = Counter(
        type(module.processor).__name__
        for module in unet.model.modules()
        if hasattr(module, "processor")
    )
    print(f"UNet attention processors: {dict(processor_counts)}")
    print(f"UNet training mode for inference: {unet.model.training}")

    # Initialize audio processor and Whisper model
    audio_processor = AudioProcessor(feature_extractor_path=args.whisper_dir)
    weight_dtype = unet.model.dtype
    diagnostic('Whisper checkpoint loading started')
    whisper = WhisperModel.from_pretrained(args.whisper_dir)
    whisper = whisper.to(device=device, dtype=weight_dtype).eval()
    whisper.requires_grad_(False)
    checkpoint_memory('Whisper loaded')

    # Initialize face parser with configurable parameters based on version
    if args.version == "v15":
        fp = FaceParsing(
            left_cheek_width=args.left_cheek_width,
            right_cheek_width=args.right_cheek_width
        )
    else:  # v1
        fp = FaceParsing()

    inference_config = OmegaConf.load(args.inference_config)
    print(inference_config)

    for avatar_id in inference_config:
        data_preparation = inference_config[avatar_id]["preparation"]
        video_path = inference_config[avatar_id]["video_path"]
        if args.version == "v15":
            bbox_shift = 0
        else:
            bbox_shift = inference_config[avatar_id]["bbox_shift"]
        diagnostic('Avatar cache loading started')
        avatar = Avatar(
            avatar_id=avatar_id,
            video_path=video_path,
            bbox_shift=bbox_shift,
            batch_size=args.batch_size,
            preparation=data_preparation)
        diagnostic('Avatar cache loading completed')
        checkpoint_memory('avatar cache loaded')

        if args.worker:
            print('NEXUS_WORKER ' + json.dumps({'event': 'ready'}), flush=True)
            stream_buffer = bytearray()
            stream_sequence = 0
            stream_window = 0
            stream_directory = None

            def render_stream_window(pcm):
                wav_path = os.path.join(stream_directory, f'audio_{stream_window:06d}.wav')
                with wave.open(wav_path, 'wb') as wav:
                    wav.setnchannels(1)
                    wav.setsampwidth(2)
                    wav.setframerate(16000)
                    wav.writeframes(pcm)
                avatar.stream_output_dir = stream_directory
                avatar.stream_frame_offset = stream_window * 25
                avatar.direct_video_output = None
                args.capture_output = None
                metrics = avatar.inference(wav_path, None, args.fps, True)
                print('NEXUS_STREAM ' + json.dumps({'event': 'window_complete', 'window': stream_window,
                      'seconds_since_start': time.perf_counter() - avatar.stream_started, 'metrics': metrics}), flush=True)

            # Drain stdin while inference runs; bounded capacity limits memory.
            # Commands are still processed in order by the inference thread.
            incoming = queue.Queue(maxsize=8)
            def read_commands():
                for input_line in sys.stdin:
                    incoming.put(input_line)
                incoming.put(None)
            threading.Thread(target=read_commands, daemon=True).start()
            while True:
                line = incoming.get()
                if line is None:
                    break
                try:
                    request = json.loads(line)
                    if request.get('action') == 'shutdown':
                        print('NEXUS_WORKER ' + json.dumps({'event': 'shutdown'}), flush=True)
                        break
                    if request.get('action') == 'stream_start':
                        if stream_directory is not None:
                            raise ValueError('A stream has already started')
                        if args.fps != 25:
                            raise ValueError('This experiment supports 25 FPS only')
                        stream_directory = os.path.abspath(request['output_dir'])
                        os.makedirs(stream_directory, exist_ok=False)
                        stream_buffer.clear()
                        stream_sequence = 0
                        stream_window = 0
                        avatar.stream_started = time.perf_counter()
                        print('NEXUS_STREAM ' + json.dumps({'event': 'started'}), flush=True)
                        continue
                    if request.get('action') == 'audio_chunk':
                        if stream_directory is None or request.get('sequence') != stream_sequence:
                            raise ValueError('Stream not started or audio chunks out of order')
                        pcm = base64.b64decode(request['pcm_base64'], validate=True)
                        if not pcm or len(pcm) % 2 or len(pcm) > 16000:
                            raise ValueError('Expected mono PCM16 chunk of at most 500 ms at 16 kHz')
                        stream_sequence += 1
                        stream_buffer.extend(pcm)
                        print('NEXUS_STREAM ' + json.dumps({'event': 'accepted', 'sequence': stream_sequence - 1}), flush=True)
                        while len(stream_buffer) >= 32000:
                            render_stream_window(bytes(stream_buffer[:32000]))
                            del stream_buffer[:32000]
                            stream_window += 1
                        continue
                    if request.get('action') == 'stream_end':
                        if stream_directory is None:
                            raise ValueError('Stream not started')
                        if len(stream_buffer) >= 1280:
                            render_stream_window(bytes(stream_buffer))
                        elif stream_buffer:
                            raise ValueError('Final audio is shorter than one video frame')
                        print('NEXUS_STREAM ' + json.dumps({'event': 'complete',
                              'seconds_since_start': time.perf_counter() - avatar.stream_started}), flush=True)
                        stream_buffer.clear()
                        stream_directory = None
                        avatar.stream_output_dir = None
                        avatar.stream_frame_offset = 0
                        continue
                    audio_path = os.path.abspath(request['audio_path'])
                    direct = bool(request.get('video_output'))
                    capture_path = os.path.abspath(request['video_output'] if direct else request['capture_output'])
                    if not os.path.isfile(audio_path):
                        raise ValueError('Audio file does not exist')
                    if os.path.exists(capture_path):
                        raise ValueError('Capture output already exists')
                    args.capture_output = None if direct else capture_path
                    avatar.direct_video_output = capture_path if direct else None
                    avatar.direct_video_fps = args.fps
                    started = time.perf_counter()
                    result = avatar.inference(audio_path, None, args.fps, True)
                    print('NEXUS_WORKER ' + json.dumps({'event': 'result', 'id': request.get('id'), 'elapsed': time.perf_counter() - started, 'metrics': result}), flush=True)
                except Exception as exc:
                    print('NEXUS_WORKER ' + json.dumps({'event': 'error', 'error': str(exc)}), flush=True)
            break

        audio_clips = inference_config[avatar_id]["audio_clips"]
        for audio_num, audio_path in audio_clips.items():
            print("Inferring using:", audio_path)
            trial_results = []
            capture_output = args.capture_output
            for trial in range(1, args.trials + 1):
                print(f"Trial {trial}/{args.trials}")
                if capture_output and args.trials > 1:
                    root, extension = os.path.splitext(capture_output)
                    args.capture_output = f"{root}.trial-{trial}{extension or '.npz'}"
                trial_results.append(avatar.inference(
                    audio_path,
                    audio_num,
                    args.fps,
                    args.skip_save_images
                ))
            args.capture_output = capture_output
            if len(trial_results) > 1:
                fps_values = [result["fps"] for result in trial_results]
                print(
                    "Trial summary: "
                    f"median FPS={float(np.median(fps_values)):.2f}, "
                    f"median total={float(np.median([r['total_time'] for r in trial_results])):.3f}s, "
                    f"median first-frame latency={float(np.median([r['first_frame_latency'] for r in trial_results])):.3f}s"
                )
