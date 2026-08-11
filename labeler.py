from PyQt5.QtWidgets import QApplication, QMainWindow, QVBoxLayout, QWidget, QPushButton, QMessageBox
from PyQt5.QtCore import Qt, QTimer
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
import sys
import os
import numpy as np
import json
from config_loader import load_config, exe_dir_path
from read_classes import NpzFileIterator, FileProcessor
from scipy.optimize import curve_fit
from scipy.integrate import trapezoid
from state_saver import load_state, save_state

global t_peak


def two_modes_hist(y, bins='fd'):
    """
    Оценивает два наиболее частых уровня y по гистограмме.

    bins:
    - 'fd' -> правило Freedman–Diaconis (устойчивый выбор по умолчанию для непрерывных данных)
    - или int (например, 80) для фиксированного числа бинов.
    Возвращает (low_mode, high_mode) или (None, None), если оценить нельзя.
    """
    y = np.asarray(y)
    y = y[np.isfinite(y)]
    if y.size == 0:
        return None, None

    hist, edges = np.histogram(y, bins=bins)
    if hist.size == 0 or np.count_nonzero(hist) == 0:
        return None, None

    # Get indices of the top k (=2) bins by count
    k = min(2, hist.size)
    top_idx = np.argpartition(hist, -k)[-k:]
    # Sort those top bins by descending count
    top_idx = top_idx[np.argsort(hist[top_idx])[::-1]]

    centers = 0.5 * (edges[:-1] + edges[1:])
    modes = centers[top_idx]

    if modes.size == 1:
        return modes[0], modes[0]  # only one mode found

    low, high = np.sort(modes)
    return float(low), float(high)


def block_average(y, window):
    N = len(y)
    y = np.asarray(y)
    # Number of full blocks
    num_blocks = (N + window - 1) // window
    indices = np.arange(N)
    y_binned = np.empty_like(y)
    for k in range(num_blocks):
        start = k * window
        end = min(start + window, N)
        avg = np.mean(y[start:end])
        y_binned[start:end] = avg
    return y_binned


def calculate_auto_corr_function(batch_data):
    batch_data = np.asarray(batch_data)
    n = len(batch_data)

    # Remove mean
    signal = batch_data - np.mean(batch_data)

    # Calculate auto-correlation for each lag
    auto_corr = np.zeros(n)

    for lag in range(n):
        if lag == 0:
            auto_corr[lag] = np.sum(signal * signal)
        else:
            auto_corr[lag] = np.sum(signal[:-lag] * signal[lag:])

    return auto_corr * 100


def filter_data(data, voltage=2200, params=None):
    low, high = two_modes_hist(data, bins='fd')
    noise_bandwidth = high - low
    high_threshold = high + 1.5*noise_bandwidth
    low_threshold = low - 1.5*noise_bandwidth

    if np.max(data) > high_threshold:
        return True, []
    if np.min(data) < low_threshold:
        return True, []

    if params is None:
        params = {
            1600: {
                'h_threshold': 0.01,
                'chunk_size': 15,
                'overlap': 10,
                'q_threshold': 0.15,
            },
            1800: {
                'h_threshold': 0.025,
                'chunk_size': 50,
                'overlap': 14,
                'q_threshold': 0.007515,
            },
            2000: {
                'h_threshold': 0.02,
                'chunk_size': 15,
                'overlap': 10,
                'q_threshold': 0.15,
            },
            2200: {
                'h_threshold': 0.02,
                'chunk_size': 20,
                'overlap': 11,
                'q_threshold': 0.0101,
            }
        }

    data = np.asarray(data)
    data_shifted = data - 0.0000525

    chunk_size = params[voltage]['chunk_size']
    overlap = params[voltage]['overlap']
    q_threshold = params[voltage]['q_threshold']

    step = chunk_size - overlap

    result = False
    potential_events = []

    # --- 1. Area-based detection ---
    for start in range(0, len(data_shifted) - chunk_size + 1, step):
        chunk_start = start
        chunk_end = start + chunk_size
        chunk = data_shifted[chunk_start:chunk_end]
        area = np.trapz(chunk)
        if abs(area) > q_threshold:
            result = True
            potential_events.append([chunk_start, chunk_end])
    return result, potential_events

def combined_function(t, A, k, lambda_):
    global t_peak
    sigmoid = np.exp(-k * (t - t_peak))
    exponential = np.where(t > t_peak, np.exp(-lambda_ * (t - t_peak)), 1)
    return A * sigmoid * exponential

def total(t, A1, A2, k1, k2, l1, l2):
    return combined_function(t, A1, k1, l1) + combined_function(t, A2, k2, l2)

class InteractivePlotter(QMainWindow):
    def __init__(self, reader, selection_file_path):
        super().__init__()
        self.reader = reader
        self.current_batches = []
        self.current_batch_index = 0
        self.selected_points = []
        self.start_point = None
        self.batch_index_to_save = None
        self.fitted_line = None
        self.selection_file_path = selection_file_path

        # Store current file information
        self.current_file = None
        self.batch_size = 500
        self.overlap_size = 50

        # Dictionary to store selections organized by file
        self.file_selections = {}

        # Add zoom window attributes
        self.zoom_window = None
        self.zoom_size = 0.00000003  # Size of the zoom window in seconds

        # ==== NEW: Track which axvlines and their texts correspond to which region ====
        self.selection_lines = []

        self.initUI()
        self.load_next_file()

    def initUI(self):
        self.setWindowTitle('Interactive Plot')
        self.setGeometry(100, 100, 800, 600)

        main_widget = QWidget()
        self.setCentralWidget(main_widget)
        layout = QVBoxLayout(main_widget)

        self.figure = Figure()
        self.canvas = FigureCanvas(self.figure)
        layout.addWidget(self.canvas)

        # Create buttons
        button_layout = QVBoxLayout()

        self.next_button = QPushButton('Next Plot')
        self.next_button.clicked.connect(self.next_plot)
        button_layout.addWidget(self.next_button)

        self.save_button = QPushButton('Save Selections')
        self.save_button.clicked.connect(self.save_selections)
        button_layout.addWidget(self.save_button)

        layout.addLayout(button_layout)

        # Connect mouse events
        self.canvas.mpl_connect('button_press_event', self.on_click)
        self.canvas.mpl_connect('motion_notify_event', self.on_mouse_move)

        self.ax = self.figure.add_subplot(111)
        self.ax_v = self.ax.twinx()

        # Enable key press events
        self.setFocusPolicy(Qt.StrongFocus)

    def closeEvent(self, event):
        self.save_selections()
        if self.current_file is not None:
            save_state(self.current_file)
        super().closeEvent(event)

    def fit_and_plot_curve(self, start_idx):
        end_idx = start_idx + 150  # Minimum 100 points

        t_data = self.current_t[start_idx:end_idx]
        y_data = self.current_i[start_idx:end_idx]

        global t_peak
        t_peak = t_data[np.argmax(y_data)]
        c_peak = np.max(y_data)
        initial_guess = [
            c_peak, c_peak, 5, 5, 1, 1
        ]
        try:
            popt, _ = curve_fit(total, t_data, y_data, p0=initial_guess, maxfev=10000)
            y_fit = total(t_data, *popt)
            if self.fitted_line is not None:
                self.fitted_line.pop(0).remove()
            self.fitted_line = self.ax.plot(t_data, y_fit, 'm--', label='Fitted Curve')
            self.canvas.draw()
        except RuntimeError as e:
            print(f"Fitting error: {e}")

    def keyPressEvent(self, event):
        if event.key() == Qt.Key_Space:
            if len(self.selection_lines) > 0:
                print(self.current_batch_index + 1)
            self.next_plot()
        super().keyPressEvent(event)

    def load_next_file(self):
        if self.current_file is not None:
            self.save_selections()
            save_state(self.current_file)
        try:
            v, f, data, file = next(self.reader)
            self.current_file = file
            if self.current_file not in self.file_selections:
                self.file_selections[self.current_file] = {
                    'file_name': self.current_file,
                    'batch_size': self.batch_size,
                    'overlap_size': self.overlap_size,
                    'selections': []
                }
            fp = FileProcessor(
                self.batch_size, data,
                filter_func=filter_data,
                overlap_size=self.overlap_size
            )
            self.current_batches = fp.split_into_batches()
            self.current_batch_index = 0
            self.plot_current_batch()
        except StopIteration:
            print("No more files to process")
            self.save_selections()
            self.close()

    def plot_current_batch(self):
        self.ax.clear()
        self.ax_v.clear()

        batch = self.current_batches[self.current_batch_index]
        self.current_t = batch['t']
        self.current_i = batch['i']
        self.current_ci = batch['ci']
        self.current_acf = calculate_auto_corr_function(self.current_i)
        self.current_acf = self.current_acf[::-1]
        self.current_v = batch['v']
        self.batch_index_to_save = batch['batch_index']
        batch_start_idx = batch['global_index']
        batch_end_idx = batch_start_idx + len(self.current_t)

        # Plot main data
        self.ax.plot(self.current_t, self.current_i)
        self.ax.plot(self.current_t, self.current_ci)

        self.ax_v.step(self.current_t, self.current_v, color='black', linewidth=1, alpha=0.7)
        #self.ax_v.set_ylabel('Voltage')
        self.ax_v.tick_params(axis='y', labelcolor='black')
        self.ax_v.set_ylim(-3500, 3500)
        box_kw = dict(facecolor='white', edgecolor='blue', alpha=0, pad=0.5)
        v_left = np.mean(self.current_v[0:10])
        v_right = np.mean(self.current_v[-1:-11:-1])
        t_diff = self.current_t[1] - self.current_t[0]
        self.ax_v.annotate(
            f"{v_left:.2f}", xy=(self.current_t[0] - 20 * t_diff, self.current_v[0] + 100), xytext=(4, 0),
            textcoords='offset points', ha='left', va='center',
            color='black', fontsize=8, bbox=box_kw
        )
        self.ax_v.annotate(
            f"{v_right:.2f}", xy=(self.current_t[-1] + 20 * t_diff, self.current_v[-1] + 100), xytext=(4, 0),
            textcoords='offset points', ha='right', va='center',
            color='black', fontsize=8, bbox=box_kw
        )

        self.ax.step(self.current_t, (self.current_acf * 2.5) - 0.001, color='r', linewidth=1.5, alpha=0.5)

        #self.ax.step(self.current_t, self.smoothed_i, color='red', linewidth=0.8, alpha=0.6, label="5-point Step Avg")
        #self.ax.step(self.current_t, [np.mean(self.current_i) - 0.01] * len(self.current_t), color='green', linewidth=0.5, alpha=0.5)

        if 'potential_events' in batch:
            for (event_start, event_end) in batch['potential_events']:
                event_start_t = self.current_t[max(0, event_start)]
                event_end_t = self.current_t[min(event_end, len(self.current_t) - 1)]
                self.ax.axvspan(event_start_t, event_end_t, color='blue', alpha=0.12, zorder=1)

        self.ax.set_ylim((-0.1 / 50, 0.3 / 50))

        # Draw noise hint
        low, high = two_modes_hist(self.current_i, bins='fd')

        eps = 1e-12
        color = '#9370DB'

        # Draw lines
        self.ax.axhline(low, color=color, linestyle='-', linewidth=0.3, alpha=0.65, zorder=5)
        if abs(high - low) > eps:
            self.ax.axhline(high, color=color, linestyle='-', linewidth=0.3, alpha=0.65, zorder=5)
            # Fill between with transparency; behind other overlays
            self.ax.axhspan(low, high, color=color, alpha=0.12, zorder=0)

        # Color overlap areas
        if self.overlap_size > 0:
            if self.current_batch_index > 0:
                self.ax.axvspan(self.current_t[0],
                                self.current_t[self.overlap_size],
                                color='red', alpha=0.1)
            if self.current_batch_index < len(self.current_batches) - 1:
                self.ax.axvspan(self.current_t[-self.overlap_size],
                                self.current_t[-1],
                                color='red', alpha=0.1)

        self.ax.set_title(f"File: {self.current_file}\nBatch: {batch['batch_index']}")

        # ==== UPDATED: Track axvline/text objects with their region for deletion ====
        self.selection_lines = []
        for start, end in self.selected_points:
            # --- Improved: start line (thick, bright green), labeled ---
            l1 = self.ax.axvline(x=start, color='#00ff00', linestyle='--', linewidth=2.5, picker=5, zorder=10)
            yloc = np.max(self.current_i) + 0.05
            t1 = self.ax.text(start, yloc, "start", color='#00cc00', fontsize=9, fontweight='bold',
                            ha='center', va='bottom', zorder=15, bbox=dict(facecolor='white', edgecolor='none', alpha=0.5, pad=1))
            # --- Improved: end line (thick, bright red), labeled ---
            l2 = self.ax.axvline(x=end, color='#ff3333', linestyle='--', linewidth=2.5, picker=5, zorder=10)
            t2 = self.ax.text(end, yloc, "end", color='#ff3333', fontsize=9, fontweight='bold',
                            ha='center', va='bottom', zorder=15, bbox=dict(facecolor='white', edgecolor='none', alpha=0.5, pad=1))
            self.selection_lines.append((l1, t1, (start, end), 'start'))
            self.selection_lines.append((l2, t2, (start, end), 'end'))

        # === NEW: Show previous-batch (and overlapping) selections in ORANGE ===
        # Only show "other" selections not currently in self.selected_points
        selections = self.file_selections.get(self.current_file, {}).get('selections', [])
        for region in selections:
            start_idx = region['start_index']
            end_idx = region['end_index']

            # Only draw if region overlaps current batch window
            if end_idx >= batch_start_idx and start_idx < batch_end_idx:
                # Map to local indices in current batch
                local_start = max(start_idx, batch_start_idx) - batch_start_idx
                local_end = min(end_idx, batch_end_idx-1) - batch_start_idx
                # Make sure within bounds
                if 0 <= local_start < len(self.current_t) and 0 <= local_end < len(self.current_t):
                    t_start = self.current_t[local_start]
                    t_end = self.current_t[local_end]
                    # Don't draw if this selection is already in self.selected_points (prevents duplication)
                    # Compare by time, with a small tolerance for floating point rounding
                    already_selected = any(
                        abs(sel_start - t_start) < 1e-10 and abs(sel_end - t_end) < 1e-10
                        for (sel_start, sel_end) in self.selected_points
                    )
                    if not already_selected:
                        # Show as orange region, thin lines and text
                        self.ax.axvspan(t_start, t_end, color='orange', alpha=0.10, zorder=0)
                        self.ax.axvline(t_start, color='orange', linestyle=':', alpha=0.6, linewidth=1.2)
                        self.ax.axvline(t_end, color='orange', linestyle=':', alpha=0.6, linewidth=1.2)
                        self.ax.text((t_start+t_end)/2, np.max(self.current_i) + 0.04, "prev",
                                    color='orange', fontsize=8, ha='center', va='bottom', fontstyle='italic', alpha=0.7)

        # Remove old zoom window if it exists
        if self.zoom_window is not None:
            self.zoom_window.remove()

        # Create new zoom window
        self.zoom_window = inset_axes(self.ax,
                                    width="30%",
                                    height="30%",
                                    loc='upper right')
        self.zoom_window.set_facecolor((1, 1, 1, 0.25))
        self.zoom_window.set_xlabel('Time (s)')
        self.zoom_window.set_ylabel('Current')
        self.zoom_window.set_ylim((
            np.min(self.current_i),
            np.max(self.current_i)
        ))

        self.canvas.draw()

    def on_mouse_move(self, event):
        if event.inaxes not in (self.ax, self.ax_v) or not hasattr(self, 'current_t'):
            return

        try:
            x = event.xdata
            y = event.ydata

            if x is None or y is None:
                return

            self.zoom_window.clear()
            half_width = self.zoom_size / 2
            x_min = x - half_width
            x_max = x + half_width
            mask = (self.current_t >= x_min) & (self.current_t <= x_max)
            if not any(mask):
                return
            zoom_t = self.current_t[mask]
            zoom_i = self.current_i[mask]
            self.zoom_window.plot(zoom_t, zoom_i, 'b-')
            self.zoom_window.step(zoom_t, [np.mean(self.current_i) - 0.01] * len(zoom_t), where='mid', color='green', linewidth=1, alpha=0.3)
            if self.fitted_line is not None:
                fitted_line = self.fitted_line[0]
                fitted_t = fitted_line.get_xdata()
                fitted_i = fitted_line.get_ydata()
                fitted_mask = (fitted_t >= x_min) & (fitted_t <= x_max)
                if any(fitted_mask):
                    zoom_fitted_t = fitted_t[fitted_mask]
                    zoom_fitted_i = fitted_i[fitted_mask]
                    self.zoom_window.plot(zoom_fitted_t, zoom_fitted_i, 'c--')
            self.zoom_window.axvline(x=x, color='r', linestyle=':')
            y_min = min(self.current_i)
            y_max = max(self.current_i)
            padding = (y_max - y_min) * 0.1
            if padding == 0:
                padding = 0.1
            self.zoom_window.set_ylim(y_min - padding, y_max + padding)
            self.zoom_window.set_xlim(x_min, x_max)
            self.zoom_window.grid(True, linestyle=':')
            self.figure.canvas.draw_idle()
            self.figure.canvas.flush_events()
        except Exception as e:
            print(f"Error in zoom update: {e}")

    def on_click(self, event):
        if event.inaxes not in (self.ax, self.ax_v):
            return
        x = event.xdata

        # === CHANGED/ADDED ===: Do not allow right-click deletion if region is unclosed
        if event.button == 3:  # Right click
            if self.start_point is not None:
                # Show a message box if user tries to remove while having unclosed region
                QMessageBox.warning(self, "Unclosed Region",
                                    "You cannot delete a region while you have an unclosed region.\n"
                                    "Please finish or clear the unclosed region first.")
                return

            region_to_delete = self._find_region_near_line(x)
            if region_to_delete is not None:
                # Remove the region from selected_points
                if region_to_delete in self.selected_points:
                    self.selected_points.remove(region_to_delete)
                # Remove from file_selections as well
                sel = self.file_selections.get(self.current_file, {}).get('selections', [])
                current_batch = self.current_batches[self.current_batch_index]
                t = self.current_t
                start, end = region_to_delete
                start_idx = np.abs(t - start).argmin()
                end_idx = np.abs(t - end).argmin()
                global_start_idx = current_batch['global_index'] + start_idx
                global_end_idx = current_batch['global_index'] + end_idx

                sel[:] = [item for item in sel if not (
                    abs(item['start_index'] - global_start_idx) <= 2 and
                    abs(item['end_index'] - global_end_idx) <= 2
                )]
                self.file_selections[self.current_file]['selections'] = sel
                self.plot_current_batch()  # Redraw
                return

        # ---------- Usual region selection (left click) ----------
        if self.start_point is None:
            self.start_point = x
            start_idx = np.abs(self.current_t - x).argmin()
            self.fit_and_plot_curve(start_idx)
            # -- ADD: Draw temp start line as thick green with label for feedback --
            vline = self.ax.axvline(x=x, color='#00ff00', linestyle='--', linewidth=2.5, zorder=10)
            yloc = np.max(self.current_i) + 0.05
            t_start = self.ax.text(x, yloc, "start", color='#00cc00', fontsize=9, fontweight='bold',
                                   ha='center', va='bottom', zorder=15, bbox=dict(facecolor='white', edgecolor='none', alpha=0.5, pad=1))
            # Remove temp line and label on region close or redraw
            self.canvas.draw()
        else:
            end_point = x
            # -- ADD: Draw end line as thick red with label --
            vline = self.ax.axvline(x=x, color='#ff3333', linestyle='--', linewidth=2.5, zorder=10)
            yloc = np.max(self.current_i) + 0.05
            t_end = self.ax.text(x, yloc, "end", color='#ff3333', fontsize=9, fontweight='bold',
                                 ha='center', va='bottom', zorder=15, bbox=dict(facecolor='white', edgecolor='none', alpha=0.5, pad=1))
            self.selected_points.append((self.start_point, end_point))
            # Find indices
            start_idx = np.abs(self.current_t - self.start_point).argmin()
            end_idx = np.abs(self.current_t - end_point).argmin()
            current_batch = self.current_batches[self.current_batch_index]
            global_start_idx = current_batch['global_index'] + start_idx
            global_end_idx = current_batch['global_index'] + end_idx
            self.file_selections[self.current_file]['selections'].append({
                'start_index': int(global_start_idx),
                'end_index': int(global_end_idx)
            })
            self.start_point = None
            if self.fitted_line is not None:
                self.fitted_line.pop(0).remove()
                self.fitted_line = None
            self.plot_current_batch()

    # --------- NEW ---------
    def _find_region_near_line(self, x, tolerance=0.000001):
        """
        Если клик по x близок к границе области, возвращает (start, end) этой области,
        иначе None. tolerance задаётся в единицах оси x.
        """
        # Check all lines
        min_dist = float("inf")
        closest_region = None
        for line, text, (start, end), which in self.selection_lines:
            xpos = start if which == 'start' else end
            dist = abs(x - xpos)
            if dist < tolerance and dist < min_dist:
                min_dist = dist
                closest_region = (start, end)
        return closest_region
    # -----------------------

    def next_plot(self):
        # === CHANGED/ADDED === Don't allow to continue if region unclosed
        if self.start_point is not None:
            QMessageBox.warning(self, "Unclosed Region",
                "There is an unclosed region. Please finish the selection before continuing to the next plot.")
            return

        self.selected_points = []
        if self.fitted_line is not None:
            self.fitted_line.pop(0).remove()
            self.fitted_line = None
        self.current_batch_index += 1
        if self.current_batch_index >= len(self.current_batches):
            self.load_next_file()
        else:
            self.plot_current_batch()

    def save_selections(self):
        if not self.file_selections:
            print("No selections to save")
            return
        output_file = self.selection_file_path
        existing_selections = {}
        if os.path.exists(output_file):
            try:
                with open(output_file, 'r') as f:
                    existing_data = json.load(f)
                    for item in existing_data:
                        if 'file_name' in item:
                            existing_selections[item['file_name']] = item
            except json.JSONDecodeError:
                print(f"Warning: Could not parse existing {output_file}, creating new file")
            except Exception as e:
                print(f"Error reading existing selections: {e}")
        for file_name, selection_data in self.file_selections.items():
            existing_selections[file_name] = selection_data
        selections_list = list(existing_selections.values())
        with open(output_file, 'w') as f:
            json.dump(selections_list, f, indent=4)
        print(f"Saved selections for {len(selections_list)} files to {output_file}")

def main():
    app = QApplication(sys.argv)
    config = load_config()
    directory = config.get("data_folder", "novel_data")
    if not os.path.isabs(directory):
        directory = exe_dir_path(directory)
    selection_file = config.get("selections_file", "selections.json")
    if not os.path.isabs(selection_file):
        selection_file = exe_dir_path(selection_file)
    state = load_state()
    skip = 0
    if state and 'last_file' in state:
        last_file = state['last_file']
        files = sorted([file for file in os.listdir(directory) if file.endswith('.npz')])
        last_file_name = os.path.basename(last_file)
        if last_file_name in files:
            skip = files.index(last_file_name)
            print(f"Resuming from file: {last_file_name}")
    reader = NpzFileIterator(directory, skip)
    ex = InteractivePlotter(reader, selection_file)
    ex.show()
    sys.exit(app.exec_())

if __name__ == '__main__':
    main()
