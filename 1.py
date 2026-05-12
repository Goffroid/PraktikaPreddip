import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import torch
import torch.nn as nn
import torch.nn.functional as F
import librosa
from scipy.signal import butter, lfilter
from collections import deque
import sys
import os


class FastLocNet(nn.Module):
    def __init__(self, input_channels=3, freq_bins=129, hidden_size=128, num_layers=2):
        super().__init__()
        self.conv1 = nn.Conv2d(input_channels, 32, kernel_size=(3,3), padding=1)
        self.bn1   = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=(3,3), padding=1)
        self.bn2   = nn.BatchNorm2d(64)
        self.conv3 = nn.Conv2d(64, 64, kernel_size=(3,3), padding=1)
        self.bn3   = nn.BatchNorm2d(64)
        
        self.gru = nn.GRU(input_size=64, hidden_size=hidden_size,
                          num_layers=num_layers, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(0.3)
        self.fc_az = nn.Linear(hidden_size * 2, 1)
        self.fc_el = nn.Linear(hidden_size * 2, 1)

    def forward(self, x):
        x = x.permute(0, 3, 1, 2)
        out = F.relu(self.bn1(self.conv1(x)))
        out = F.relu(self.bn2(self.conv2(out)))
        out = F.relu(self.bn3(self.conv3(out)))
        out = out.mean(dim=3)
        out = out.permute(0, 2, 1)
        out, _ = self.gru(out)
        out = self.dropout(out[:, -1, :])
        az = self.fc_az(out).squeeze(-1)
        el = self.fc_el(out).squeeze(-1)
        return az, el


class MicrophoneArray:
    def __init__(self, d=0.1):
        self.d = d
        self.positions = np.array([
            [ d/2,  d/2, 0.0],
            [ d/2, -d/2, 0.0],
            [-d/2,  d/2, 0.0],
            [-d/2, -d/2, 0.0]
        ])
        self.num_mics = 4

class VirtualRoom:
    def __init__(self, room_dim=(5,4,3), mic_pos=(2.5,2.0,1.5), fs=16000, c=343.0):
        self.room_dim = np.array(room_dim)
        self.mic_pos = np.array(mic_pos)
        self.fs = fs
        self.c = c
        self.mic_array = MicrophoneArray(d=0.1)

    def get_direction(self, src_pos):
        vec = src_pos - self.mic_pos
        dist = np.linalg.norm(vec)
        if dist < 1e-6:
            return 0.0, 0.0
        vec_n = vec / dist
        azimuth = np.arctan2(vec_n[1], vec_n[0])
        elevation = np.arcsin(vec_n[2])
        return np.degrees(azimuth), np.degrees(elevation)

    def generate_reverberation(self, signal, src_pos, rt60=0.3):
        num_echoes = 6
        reverb_signal = np.zeros_like(signal)
        for _ in range(num_echoes):
            delay = np.random.randint(10, int(0.1 * self.fs))
            amp = np.random.uniform(0.1, 0.5) * np.exp(-delay / (self.fs * rt60))
            if delay < len(signal):
                reverb_signal[delay:] += amp * signal[:-delay]
        mix = signal + reverb_signal
        max_val = np.max(np.abs(mix))
        if max_val > 0:
            mix = 0.7 * mix / max_val
        return mix

    def propagate(self, src_signal, src_pos):
        az, el = self.get_direction(src_pos)
        az_rad, el_rad = np.deg2rad(az), np.deg2rad(el)
        direction = np.array([np.cos(el_rad)*np.cos(az_rad),
                              np.cos(el_rad)*np.sin(az_rad),
                              np.sin(el_rad)])
        delays = np.dot(self.mic_array.positions, direction) / self.c
        num_samples = len(src_signal)
        channels = []
        for delay in delays:
            shift_samples = int(round(delay * self.fs))
            if shift_samples >= 0:
                shifted = np.pad(src_signal, (shift_samples, 0), mode='constant')[:num_samples]
            else:
                shifted = np.pad(src_signal, (0, -shift_samples), mode='constant')[-num_samples:]
            shifted_with_reverb = self.generate_reverberation(shifted, src_pos)
            channels.append(shifted_with_reverb)
        return np.array(channels, dtype=np.float32)


def generate_source_signal(duration_sec, fs=16000, f0=1000, bandwidth=500):
    t = np.arange(int(duration_sec * fs)) / fs
    tone = 0.5 * np.sin(2 * np.pi * f0 * t)
    noise = np.random.randn(len(t))
    b, a = butter(6, [f0-bandwidth, f0+bandwidth], btype='bandpass', fs=fs)
    noise = lfilter(b, a, noise)
    noise = noise / np.max(np.abs(noise)) * 0.3
    signal = tone + noise
    return signal.astype(np.float32)


class FeatureExtractor:
    def __init__(self, n_fft=256, hop_length=160, seq_len=30, fs=16000):
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.seq_len = seq_len
        self.fs = fs

    def compute_ipd(self, multichannel_audio):
        num_channels = multichannel_audio.shape[0]
        specs = []
        for ch in range(num_channels):
            S = librosa.stft(multichannel_audio[ch], n_fft=self.n_fft,
                             hop_length=self.hop_length).astype(np.complex64)
            specs.append(S)
        specs = np.stack(specs, axis=0)
        ipd_list = []
        for ch in range(1, num_channels):
            phase_diff = np.angle(specs[0] * np.conj(specs[ch]))
            ipd_list.append(phase_diff)
        ipd = np.stack(ipd_list, axis=-1)  # (F, T, 3)
        ipd = np.transpose(ipd, (1, 0, 2))  # (T, F, 3)
        return ipd.astype(np.float32)

    def extract_sequence(self, audio, buffer_deque=None):
        ipd_full = self.compute_ipd(audio)
        if buffer_deque is not None:
            for i in range(ipd_full.shape[0]):
                buffer_deque.append(ipd_full[i])
            if len(buffer_deque) >= self.seq_len:
                ipd_seq = np.stack(list(buffer_deque)[-self.seq_len:], axis=0)
                return torch.tensor(ipd_seq).unsqueeze(0), True
            else:
                pad = self.seq_len - len(buffer_deque)
                ipd_seq = np.pad(np.stack(list(buffer_deque), axis=0),
                                 ((pad,0),(0,0),(0,0)), mode='constant')
                return torch.tensor(ipd_seq).unsqueeze(0), False
        else:
            if ipd_full.shape[0] >= self.seq_len:
                ipd_seq = ipd_full[-self.seq_len:]
                return torch.tensor(ipd_seq).unsqueeze(0), True
            else:
                pad = self.seq_len - ipd_full.shape[0]
                ipd_seq = np.pad(ipd_full, ((pad,0),(0,0),(0,0)), mode='constant')
                return torch.tensor(ipd_seq).unsqueeze(0), False


class KalmanFilter:
    def __init__(self, dt=0.1, process_noise=1e-4, measurement_noise=1e-1):
        self.dt = dt
        self.x = np.zeros((4, 1))
        self.P = np.eye(4) * 0.1
        self.F = np.array([[1, 0, dt, 0],
                           [0, 1, 0, dt],
                           [0, 0, 1, 0],
                           [0, 0, 0, 1]])
        self.H = np.array([[1, 0, 0, 0],
                           [0, 1, 0, 0]])
        self.Q = np.eye(4) * process_noise
        self.R = np.eye(2) * measurement_noise

    def update(self, measurement):
        z = np.array(measurement).reshape((2,1))
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        y = z - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(4) - K @ self.H) @ self.P
        return self.x[0,0], self.x[1,0]


class PolarVisualizer:
    def __init__(self):
        self.fig, self.ax = plt.subplots(subplot_kw={'projection': 'polar'}, figsize=(6,6))
        self.ax.set_theta_zero_location('N')
        self.ax.set_theta_direction(-1)
        self.ax.set_ylim(0, 1)
        self.ax.set_title("Акустический пеленгатор (виртуальная демонстрация)", pad=20)

    def update(self, frame_data):
        true_az, true_el, pred_az, pred_el = frame_data
        
        self.ax.clear()
        self.ax.set_theta_zero_location('N')
        self.ax.set_theta_direction(-1)
        self.ax.set_ylim(0, 1)
        self.ax.set_title("Акустический пеленгатор (виртуальная демонстрация)", pad=20)
        
        self.ax.annotate('', xy=(np.deg2rad(true_az), 0.9), xytext=(0,0),
                         arrowprops=dict(arrowstyle='->', color='green', lw=2, alpha=0.7))
        self.ax.text(np.deg2rad(true_az), 0.95, f'Ист: {true_az:.1f}°', color='green', ha='center')
        self.ax.annotate('', xy=(np.deg2rad(pred_az), 0.7), xytext=(0,0),
                         arrowprops=dict(arrowstyle='->', color='red', lw=2, alpha=0.8))
        self.ax.text(np.deg2rad(pred_az), 0.8, f'Пред: {pred_az:.1f}°', color='red', ha='center')
        return []

    def animate(self, data_gen):
        ani = animation.FuncAnimation(self.fig, self.update, frames=data_gen,
                                      blit=False, interval=100, save_count=200)
        plt.show()


def main():
    print("Загрузка модели...")
    model_path = 'fastlocnet_lite.pth'
    if not os.path.exists(model_path):
        print(f"Ошибка: модель {model_path} не найдена.")
        sys.exit(1)

    FS = 16000
    N_FFT = 256
    HOP_LENGTH = 160
    SEQ_LEN = 30
    FREQ_BINS = N_FFT // 2 + 1

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = FastLocNet(input_channels=3, freq_bins=FREQ_BINS).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    print("Модель загружена.")

    room = VirtualRoom(room_dim=(5,4,3), mic_pos=(2.5,2.0,1.5), fs=FS)
    extractor = FeatureExtractor(n_fft=N_FFT, hop_length=HOP_LENGTH, seq_len=SEQ_LEN, fs=FS)
    kf = KalmanFilter(dt=0.1)
    ipd_buffer = deque(maxlen=SEQ_LEN)

    vis = PolarVisualizer()

    total_time = 20
    chunk_duration = 0.2
    radius = 1.5
    center = room.mic_pos.copy()
    angular_speed = 2 * np.pi / 10

    def data_generator():
        nonlocal ipd_buffer
        start_time = 0.0
        while start_time < total_time:
            angle = angular_speed * start_time
            src_x = center[0] + radius * np.cos(angle)
            src_y = center[1] + radius * np.sin(angle)
            src_z = center[2]
            src_pos = np.array([src_x, src_y, src_z])
            true_az, true_el = room.get_direction(src_pos)

            src_signal = generate_source_signal(chunk_duration, fs=FS, f0=1000, bandwidth=500)
            mic_signals = room.propagate(src_signal, src_pos)

            ipd_tensor, ready = extractor.extract_sequence(mic_signals, buffer_deque=ipd_buffer)
            if ready:
                with torch.no_grad():
                    ipd_tensor = ipd_tensor.to(device)
                    pred_az, pred_el = model(ipd_tensor)
                    pred_az = pred_az.item()
                    pred_el = pred_el.item()
                filt_az, filt_el = kf.update([pred_az, pred_el])
            else:
                filt_az, filt_el = 0.0, 0.0

            error_az = abs(true_az - filt_az)
            print(f"t={start_time:5.2f} | Ист: {true_az:6.2f}° | "
                  f"Пред: {filt_az:6.2f}° | Ошибка: {error_az:5.2f}°")

            yield true_az, true_el, filt_az, filt_el
            start_time += chunk_duration

    print("Запуск симуляции. Закройте окно графика для выхода.")
    vis.animate(data_generator)

if __name__ == "__main__":
    main()