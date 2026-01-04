"""
Core data processing utilities for SkySense
Handles signal resampling, preprocessing, and ULog parsing
"""
import numpy as np
import pandas as pd
from pyulog import ULog
from typing import Dict, List, Optional, Tuple, Any
from pathlib import Path
from scipy import signal, interpolate
import warnings
warnings.filterwarnings('ignore')


class DataProcessor:
    """Core data processing utilities for flight log analysis"""
    
    def __init__(self, target_freq: float = 20.0):
        """
        Initialize data processor
from pathlib import Path
        
        Args:
            target_freq: Target frequency for resampling (Hz), default 20Hz (50ms)
        """
        self.target_freq = target_freq
        self.target_dt = 1.0 / target_freq
        
    def load_ulog(self, log_path: str) -> ULog:
        """Load ULog file and return ULog object"""
        try:
            return ULog(log_path)
        except Exception as e:
            raise ValueError(f"Failed to load ULog file {log_path}: {e}")

    def load_csv_datasets(self, csv_path: str) -> Dict[str, pd.DataFrame]:
        """
        Load CSV files from a directory or single CSV file and return a dict of DataFrames keyed by filename stem.

        Expected: CSV files should contain a 'timestamp' column in seconds (or microseconds which will be converted).
        If timestamp column is missing, the file's row index will be used to create a timestamp using the processor's target_freq.

        Args:
            csv_path: Path to a directory containing CSVs or a single CSV file.

        Returns:
            dict: { '<stem>': DataFrame }
        """
        p = Path(csv_path)

        if not p.exists():
            raise FileNotFoundError(f"CSV path not found: {csv_path}")

        files = []
        if p.is_dir():
            files = list(p.glob('*.csv'))
        elif p.is_file() and p.suffix.lower() == '.csv':
            files = [p]
        else:
            raise ValueError(f"Unsupported path: {csv_path}")

        datasets: Dict[str, pd.DataFrame] = {}

        for f in files:
            try:
                df = pd.read_csv(f)
            except Exception as e:
                print(f"Warning: Could not read CSV {f}: {e}")
                continue

            # Normalize timestamp
            if 'timestamp' not in df.columns:
                # Try common alternatives
                alt_cols = [c for c in df.columns if c.lower() in ('time', 't', 'ts')]
                if alt_cols:
                    df = df.rename(columns={alt_cols[0]: 'timestamp'})
                else:
                    # create timestamp from index using target_freq
                    df['timestamp'] = np.arange(len(df)) / self.target_freq

            # Convert microseconds -> seconds if values look large
            try:
                max_ts = float(df['timestamp'].abs().max())
                if max_ts > 1e6:
                    df['timestamp'] = df['timestamp'] / 1e6
            except Exception:
                pass

            # Ensure numeric columns are numeric where possible
            for col in df.columns:
                if col == 'timestamp':
                    continue
                # attempt conversion
                try:
                    df[col] = pd.to_numeric(df[col], errors='ignore')
                except Exception:
                    pass

            # Sort by timestamp
            df = df.sort_values('timestamp').reset_index(drop=True)

            # Resample to target frequency for non-IMU data
            stem = f.stem
            if stem == 'sensor_gyro' or stem.lower().startswith('gyro'):
                datasets[stem] = df
            else:
                datasets[stem] = self.resample_to_frequency(df)

        return datasets
    def load_csv_datasets(self, path: str) -> Dict[str, pd.DataFrame]:
        """
        Load datasets from a CSV file or directory of CSV files.

        - If `path` is a directory: read each CSV and use the filename (stem) as topic name.
        - If `path` is a file: read the CSV and try to infer common PX4 topic datasets
          (sensor_gyro, vehicle_attitude, vehicle_local_position, battery_status, actuator_outputs)

        Returns a dict mapping topic name -> DataFrame (with at least a 'timestamp' column in seconds).
        """
        p = Path(path)

        def _normalize_timestamps(df: pd.DataFrame) -> pd.DataFrame:
            # Accept 'timestamp', 'time', or 't' as timestamp column
            for col in ['timestamp', 'time', 't']:
                if col in df.columns:
                    ts = df[col].astype(float)
                    # If timestamps look like microseconds (very large), convert to seconds
                    if ts.max() > 1e6:
                        ts = ts / 1e6
                    df['timestamp'] = ts
                    return df
            # If no timestamp column, try to create one as index-based seconds
            df = df.reset_index()
            df['timestamp'] = df['index'].astype(float) / self.target_freq
            return df

        datasets: Dict[str, pd.DataFrame] = {}

        if p.is_dir():
            for csv_file in p.glob('*.csv'):
                try:
                    df = pd.read_csv(csv_file)
                    df = _normalize_timestamps(df)
                    topic = csv_file.stem
                    datasets[topic] = df
                except Exception as e:
                    print(f"Warning: Could not read {csv_file}: {e}")
            return datasets

        # Single CSV file: attempt to infer topics from columns
        try:
            df = pd.read_csv(p)
        except Exception as e:
            raise ValueError(f"Failed to read CSV {path}: {e}")

        df = _normalize_timestamps(df)

        # Heuristic mappings
        colset = set(c.lower() for c in df.columns)

        # Sensor gyro: look for gyro_x/gyro_y/gyro_z or gx/gy/gz
        gyro_cols = [c for c in df.columns if any(k in c.lower() for k in ['gyro_x', 'gyro_y', 'gyro_z', 'gx', 'gy', 'gz'])]
        if gyro_cols:
            datasets['sensor_gyro'] = df[['timestamp'] + gyro_cols].copy()

        # Attitude: roll, pitch, yaw
        att_cols = [c for c in df.columns if any(k in c.lower() for k in ['roll', 'pitch', 'yaw'])]
        if att_cols:
            datasets['vehicle_attitude'] = df[['timestamp'] + att_cols].copy()

        # Local position: vx, vy, vz
        pos_cols = [c for c in df.columns if any(k in c.lower() for k in ['vx', 'vy', 'vz'])]
        if pos_cols:
            datasets['vehicle_local_position'] = df[['timestamp'] + pos_cols].copy()

        # Battery: voltage, current
        batt_cols = [c for c in df.columns if any(k in c.lower() for k in ['voltage', 'current', 'current_a'])]
        if batt_cols:
            datasets['battery_status'] = df[['timestamp'] + batt_cols].copy()

        # Actuator outputs: output_0, output_1, etc or pwm columns
        actuator_cols = [c for c in df.columns if 'output' in c.lower() or 'pwm' in c.lower()]
        if actuator_cols:
            datasets['actuator_outputs'] = df[['timestamp'] + actuator_cols].copy()

        # If nothing matched, return the entire CSV as a generic dataset
        if not datasets:
            datasets['generic'] = df

        return datasets
    
    def extract_dataset(self, ulog: ULog, topic_name: str) -> Optional[pd.DataFrame]:
        """
        Extract dataset from ULog for a specific topic
        
        Args:
            ulog: ULog object
            topic_name: Name of the topic to extract
            
        Returns:
            DataFrame with timestamp and data columns
        """
        try:
            dataset = ulog.get_dataset(topic_name)
            if dataset is None:
                return None
                
            # Convert to DataFrame
            data = {}
            data['timestamp'] = dataset.data['timestamp'] / 1e6  # Convert to seconds
            
            # Add all other fields
            for field_name in dataset.data.keys():
                if field_name != 'timestamp':
                    data[field_name] = dataset.data[field_name]
                    
            df = pd.DataFrame(data)
            return df.sort_values('timestamp')
            
        except Exception as e:
            print(f"Warning: Could not extract topic {topic_name}: {e}")
            return None
    
    def resample_to_frequency(self, df: pd.DataFrame, freq: float = None) -> pd.DataFrame:
        """
        Resample DataFrame to target frequency using interpolation
        
        Args:
            df: Input DataFrame with 'timestamp' column
            freq: Target frequency (Hz), uses instance default if None
            
        Returns:
            Resampled DataFrame
        """
        if freq is None:
            freq = self.target_freq
            
        if df is None or len(df) == 0:
            return df
            
        # Create uniform time grid
        t_start = df['timestamp'].iloc[0]
        t_end = df['timestamp'].iloc[-1]
        dt = 1.0 / freq
        
        # Generate uniform time points
        t_uniform = np.arange(t_start, t_end + dt, dt)
        
        # Interpolate all numeric columns
        result = {'timestamp': t_uniform}
        
        for col in df.columns:
            if col == 'timestamp':
                continue
                
            # Skip non-numeric columns
            if not pd.api.types.is_numeric_dtype(df[col]):
                continue
                
            # Remove NaN values for interpolation
            valid_mask = ~df[col].isna()
            if valid_mask.sum() < 2:
                continue
                
            t_valid = df['timestamp'][valid_mask]
            y_valid = df[col][valid_mask]
            
            # Interpolate
            try:
                interp_func = interpolate.interp1d(
                    t_valid, y_valid, 
                    kind='linear', 
                    fill_value='extrapolate',
                    bounds_error=False
                )
                result[col] = interp_func(t_uniform)
            except Exception as e:
                print(f"Warning: Could not interpolate column {col}: {e}")
                continue
                
        return pd.DataFrame(result)
    
    def compute_moving_stats(self, series: pd.Series, window_sec: float, 
                           stats: List[str] = ['mean', 'std', 'rms']) -> pd.DataFrame:
        """
        Compute moving window statistics
        
        Args:
            series: Input time series
            window_sec: Window size in seconds
            stats: List of statistics to compute ('mean', 'std', 'rms', 'max', 'min')
            
        Returns:
            DataFrame with computed statistics
        """
        # Convert window to samples
        window_samples = int(window_sec * self.target_freq)
        
        result = {}
        
        if 'mean' in stats:
            result['mean'] = series.rolling(window_samples, center=True).mean()
        if 'std' in stats:
            result['std'] = series.rolling(window_samples, center=True).std()
        if 'rms' in stats:
            result['rms'] = np.sqrt(series.rolling(window_samples, center=True).apply(lambda x: (x**2).mean()))
        if 'max' in stats:
            result['max'] = series.rolling(window_samples, center=True).max()
        if 'min' in stats:
            result['min'] = series.rolling(window_samples, center=True).min()
        if 'median' in stats:
            result['median'] = series.rolling(window_samples, center=True).median()
            
        return pd.DataFrame(result)
    
    def smooth_signal(self, series: pd.Series, method: str = 'median', window_sec: float = 0.5) -> pd.Series:
        """
        Smooth signal using various methods
        
        Args:
            series: Input signal
            method: Smoothing method ('median', 'mean', 'gaussian')
            window_sec: Window size in seconds
            
        Returns:
            Smoothed signal
        """
        window_samples = int(window_sec * self.target_freq)
        
        if method == 'median':
            return series.rolling(window_samples, center=True).median()
        elif method == 'mean':
            return series.rolling(window_samples, center=True).mean()
        elif method == 'gaussian':
            # Use scipy gaussian filter
            sigma = window_samples / 6  # 3-sigma window
            return pd.Series(
                signal.gaussian_filter1d(series.values, sigma, mode='nearest'),
                index=series.index
            )
        else:
            raise ValueError(f"Unknown smoothing method: {method}")
    
    def compute_attitude_errors(self, attitude_df: pd.DataFrame, setpoint_df: pd.DataFrame) -> pd.DataFrame:
        """
        Compute attitude tracking errors in degrees
        
        Args:
            attitude_df: DataFrame with attitude data (roll, pitch, yaw in radians)
            setpoint_df: DataFrame with attitude setpoints (roll_sp, pitch_sp, yaw_sp)
            
        Returns:
            DataFrame with error metrics
        """
        # Resample both to same frequency
        att_resampled = self.resample_to_frequency(attitude_df)
        sp_resampled = self.resample_to_frequency(setpoint_df)
        
        # Merge on timestamp
        merged = pd.merge_asof(att_resampled.sort_values('timestamp'), 
                              sp_resampled.sort_values('timestamp'), 
                              on='timestamp', suffixes=('', '_sp'))
        
        # Convert to degrees and compute errors
        errors = {}
        errors['timestamp'] = merged['timestamp']
        
        if 'roll' in merged.columns and 'roll_sp' in merged.columns:
            errors['e_roll'] = np.degrees(merged['roll'] - merged['roll_sp'])
        if 'pitch' in merged.columns and 'pitch_sp' in merged.columns:
            errors['e_pitch'] = np.degrees(merged['pitch'] - merged['pitch_sp'])
        if 'yaw' in merged.columns and 'yaw_sp' in merged.columns:
            # Handle yaw wrapping
            yaw_error = merged['yaw'] - merged['yaw_sp']
            yaw_error = np.arctan2(np.sin(yaw_error), np.cos(yaw_error))
            errors['e_yaw'] = np.degrees(yaw_error)
            
        # Compute tilt error (combined roll/pitch)
        if 'e_roll' in errors and 'e_pitch' in errors:
            errors['tilt_err'] = np.sqrt(errors['e_roll']**2 + errors['e_pitch']**2)
            
        return pd.DataFrame(errors)
    
    def compute_psd(self, signal_data: np.ndarray, fs: float, nperseg: int = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute Power Spectral Density using Welch method
        
        Args:
            signal_data: Input signal
            fs: Sampling frequency
            nperseg: Length of each segment for Welch method
            
        Returns:
            Tuple of (frequencies, power_spectral_density)
        """
        if nperseg is None:
            nperseg = min(len(signal_data) // 8, int(5 * fs))  # 5 second segments
            
        frequencies, psd = signal.welch(
            signal_data, 
            fs=fs, 
            nperseg=nperseg,
            noverlap=nperseg//2,
            detrend='linear'
        )
        
        return frequencies, psd
    
    def detect_bursts(self, condition: pd.Series, min_duration_sec: float, timestamps: Optional[pd.Series] = None) -> List[Tuple[float, float]]:
        """
        Detect continuous bursts where condition is True for minimum duration
        
        Args:
            condition: Boolean series indicating condition
            min_duration_sec: Minimum duration in seconds
            
        Returns:
            List of (start_time, end_time) tuples
        """
        # Improved implementation:
        # - Works with boolean Series where timestamps can be provided (preferred)
        # - If the Series index is numeric (RangeIndex) we fall back to sample-index -> time using target_freq
        # - Returns list of (start_time_s, end_time_s) in seconds (absolute timestamps when possible)

        min_samples = max(1, int(min_duration_sec * self.target_freq))

        if condition is None or len(condition) == 0:
            return []

        # Ensure boolean numpy array
        cond_arr = condition.astype(bool).to_numpy()

        # Find rising/falling edges
        # Pad with zero at both ends to catch edges at boundaries
        padded = np.r_[0, cond_arr.view(np.int8), 0]
        diff = np.diff(padded)
        starts_idx = np.where(diff == 1)[0]
        ends_idx = np.where(diff == -1)[0] - 1  # inclusive end index

        bursts = []
        # If explicit timestamps are provided, use them (preferred)
        ts_values = None
        if timestamps is not None:
            # align or convert to numpy
            try:
                ts_values = timestamps.to_numpy()
            except Exception:
                ts_values = None

        # Determine if index values look like timestamps (float/datetime)
        index_values = condition.index.to_numpy()
        index_is_timestamps = (not isinstance(condition.index, pd.RangeIndex)) and ts_values is None

        for s_idx, e_idx in zip(starts_idx, ends_idx):
            duration_samples = e_idx - s_idx + 1
            if duration_samples < min_samples:
                continue

            # Compute start/end times
            # Prefer explicit timestamps if available
            if ts_values is not None and len(ts_values) > max(e_idx, s_idx):
                start_time = float(ts_values[s_idx])
                end_time = float(ts_values[e_idx])
            elif index_is_timestamps:
                try:
                    start_time = float(index_values[s_idx])
                    end_time = float(index_values[e_idx])
                except Exception:
                    # fallback to sample index based timing
                    start_time = s_idx / self.target_freq
                    end_time = e_idx / self.target_freq
            else:
                # RangeIndex -> use sample index mapped to seconds (relative)
                start_time = s_idx / self.target_freq
                end_time = e_idx / self.target_freq

            bursts.append((start_time, end_time))

        return bursts
    
    def merge_nearby_bursts(self, bursts: List[Tuple[float, float]], 
                           max_gap_sec: float = 1.0) -> List[Tuple[float, float]]:
        """
        Merge bursts that are separated by less than max_gap_sec
        
        Args:
            bursts: List of (start_time, end_time) tuples
            max_gap_sec: Maximum gap to merge
            
        Returns:
            List of merged bursts
        """
        if len(bursts) <= 1:
            return bursts
            
        merged = []
        current_start, current_end = bursts[0]
        
        for start, end in bursts[1:]:
            if start - current_end <= max_gap_sec:
                # Merge with current burst
                current_end = end
            else:
                # Start new burst
                merged.append((current_start, current_end))
                current_start, current_end = start, end
                
        merged.append((current_start, current_end))
        return merged