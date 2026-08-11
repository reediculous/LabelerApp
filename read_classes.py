import os
from typing import Callable
import zipfile
import numpy as np
import re
import matplotlib.pyplot as plt


class NpzFileIterator:
    def __init__(self, directory, skip=0):
        """
        Инициализирует итератор с возможностью пропустить файлы в начале.

        Args:
            directory (str): Путь к каталогу с файлами .npz
            skip (int): Число файлов, которые нужно пропустить с начала
        """
        self.directory = directory
        self.capacitor_current_amp = 1.478774e-04 # TODO: remove hard-coding
        self.capacitor_current_delay = -7.068553539992742e-06
        # Sort the files alphanumerically
        self._files = sorted([file for file in os.listdir(directory) if file.endswith('.npz')])

        # Validate skip parameter
        if skip < 0:
            raise ValueError("Skip value cannot be negative")
        if skip > len(self._files):
            raise ValueError(f"Skip value ({skip}) exceeds the number of available files ({len(self._files)})")

        # Set the index to the skip position
        self._index = skip

        # Store the original skip value for reference
        self.skipped = skip

    def __iter__(self):
        return self

    def __next__(self):
        while self._index < len(self._files):
            file = self._files[self._index]
            self._index += 1

            # Extract the voltage and frequency from the filename
            match = re.search(r'(\d+)Ohm_(\d+)V_(\d+)kHz', file)
            if match:
                resistance = int(match.group(1))
                voltage = int(match.group(2))
                frequency = int(match.group(3))
            else:
                print(f"Warning: Skipping file '{file}' - filename does not match expected pattern.")
                continue

            # Load the data from the file
            filepath = os.path.join(self.directory, file)
            try:
                data = np.load(filepath)['data']

                v = data[1]
                t = data[0]
                i = data[2] / 50

                v_peak_idx = np.argmax(v)
                t_v_peak = t[v_peak_idx]
                t_c_peak = t_v_peak + self.capacitor_current_delay

                if len(t) == 0:
                    continue

                omega = 2 * np.pi * 30000  # angular frequency, rad/s

                # Sine phase: we want the peak of the sine at t_c_peak_s
                # sin(ω t + φ) peaks at t_c_peak_s ->
                # ω * t_c_peak_s + φ = π/2 ==> φ = π/2 - ω*t_c_peak_s
                phi = np.pi/2 - omega * t_c_peak

                capacitor_current = self.capacitor_current_amp * np.sin(omega * t + phi)

                data = {
                    't': t,
                    'v': v,
                    'i': i,
                    'ci': capacitor_current
                }
                return voltage, frequency, data, filepath
            except zipfile.BadZipfile:
                print(f"Warning: Skipping corrupted file '{file}'")
                continue

        raise StopIteration

    def reset(self, skip=None):
        """
        Сбрасывает итератор с необязательным новым значением skip.

        Args:
            skip (int, optional): Новое число файлов для пропуска.
                Если None, используется исходное значение skip.
        """
        if skip is None:
            skip = self.skipped

        if skip < 0:
            raise ValueError("Skip value cannot be negative")
        if skip > len(self._files):
            raise ValueError(f"Skip value ({skip}) exceeds the number of available files ({len(self._files)})")

        self._index = skip
        self.skipped = skip


class FileProcessor:
    '''
    Для обработки одного файла
    '''
    def __init__(
        self,
        batch_size: int,
        file_data: dict,
        filter_func: Callable = None,
        overlap_size: int = 0
    ) -> None:
        self.batch_size = batch_size
        self.data = file_data
        self.overlap_size = overlap_size
        if filter_func is not None:
            self.filter = filter_func
        else:
            self.filter = lambda _: True
        # Temp
        self.noise_only_stats = {
            'max': []
        }
        self.conf_matrix = {
            'True Positive': 0,
            'True Negative': 0,
            'False Positive': 0,
            'False Negative': 0
        }
        self.reference = [
           29,
            34,
            42,
            43,
            44,
            54,
            138,
            142,
            151,
            152,
            153,
            157,
            162,
            164,
            175,
            260,
            261,
            266,
            360,
            376,
            377,
            383,
            391,
            404,
            481,
            482,
            494,
            496,
            589,
            595,
            599,
            604,
            613,
            615,
            620,
            633,
        ]

    def split_into_batches(self):
        result = []
        data_length = len(self.data['t'])
        batch_num = 0
        for i in range(0, data_length, self.batch_size):
            batch_num += 1
            start = max(i - self.overlap_size, 0)
            end = min(i + self.batch_size + self.overlap_size, data_length)

            batch_current_t = self.data['t'][start:end]
            batch_current_i = self.data['i'][start:end]
            batch_current_ci = self.data['ci'][start:end]
            batch_current_v = self.data['v'][start:end]

            if self.filter(batch_current_i) and batch_num in self.reference:
                self.conf_matrix['True Positive'] += 1
            if self.filter(batch_current_i) and batch_num not in self.reference:
                self.conf_matrix['False Positive'] += 1
            if not self.filter(batch_current_i) and batch_num in self.reference:
                self.conf_matrix['False Negative'] += 1
            if not self.filter(batch_current_i) and batch_num not in self.reference:
                self.conf_matrix['True Negative'] += 1

            if batch_num - 1 not in self.reference:
                self.noise_only_stats['max'].append(
                    np.mean(np.abs(batch_current_i[100::]))
                )

            verdict, potential_events = self.filter(batch_current_i)

            if verdict:
                result.append({
                    't': batch_current_t,
                    'i': batch_current_i,
                    'v': batch_current_v,
                    'ci': batch_current_ci,
                    'batch_index': batch_num,
                    'global_index': start,
                    'potential_events': potential_events
                })

        for k in self.conf_matrix:
            print(f"{k}: {self.conf_matrix[k]}")
        print(np.max(self.noise_only_stats['max']))
        return result
