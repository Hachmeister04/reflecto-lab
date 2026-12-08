from dataclasses import dataclass, field
from typing import Optional
import numpy as np

from constants import (
    DEFAULT_NPERSEG, DEFAULT_NOVERLAP, DEFAULT_NFFT,
    DEFAULT_BACKGROUND_METHOD, DEFAULT_BACKGROUND_WINDOW, DEFAULT_BACKGROUND_SVD_COMPONENTS,
    DEFAULT_FILTER_LOW, DEFAULT_FILTER_HIGH, DEFAULT_BURST_SIZE,
    DEFAULT_START_TIME, DEFAULT_END_TIME, DEFAULT_TIMESTEP,
    DEFAULT_DENSITY_CUTOFF, DEFAULT_CUSTOM_DENSITY_CUTOFF_MULTIPLIER
)


@dataclass
class SpectrogramParams:
    nperseg: int = DEFAULT_NPERSEG
    noverlap: int = DEFAULT_NOVERLAP
    nfft: int = DEFAULT_NFFT
    subtract_background: bool = False
    subtract_dispersion: Optional[bool] = None
    background_sweep: int = 0
    background_burst_size: int = DEFAULT_BURST_SIZE
    background_method: str = DEFAULT_BACKGROUND_METHOD
    background_window: int = DEFAULT_BACKGROUND_WINDOW
    background_svd_components: int = DEFAULT_BACKGROUND_SVD_COMPONENTS

    @property
    def subtracts_spectrogram_background(self):
        """Background is subtracted from the power spectrogram (classic method)."""
        return self.subtract_background and self.background_method == 'spectrogram'

    @property
    def subtracts_coherent_background(self):
        """Background is removed from the raw sweeps before the spectrogram."""
        return self.subtract_background and self.background_method != 'spectrogram'

    def to_config_dict(self):
        return {
            'nperseg': self.nperseg,
            'noverlap': self.noverlap,
            'nfft': self.nfft,
            'subtract background': self.subtract_background,
            'background method': self.background_method,
            'background window': self.background_window,
            'background svd components': self.background_svd_components,
            'subtract dispersion': self.subtract_dispersion,
            'background sweep': self.background_sweep,
            'background burst size (odd)': self.background_burst_size
        }

    @classmethod
    def from_config_dict(cls, d):
        return cls(
            nperseg=d['nperseg'],
            noverlap=d['noverlap'],
            nfft=d['nfft'],
            subtract_background=d['subtract background'],
            subtract_dispersion=d['subtract dispersion'],
            background_sweep=d.get('background sweep', 0),
            background_burst_size=d.get('background burst size (odd)', None),
            background_method=d.get('background method', DEFAULT_BACKGROUND_METHOD),
            background_window=d.get('background window', DEFAULT_BACKGROUND_WINDOW),
            background_svd_components=d.get('background svd components', DEFAULT_BACKGROUND_SVD_COMPONENTS),
        )


@dataclass
class FilterRange:
    low: float = DEFAULT_FILTER_LOW
    high: float = DEFAULT_FILTER_HIGH

    def to_config_list(self):
        return [self.low, self.high]

    def to_rpspy(self):
        """The [low, high] pair rpspy expects."""
        return [self.low, self.high]

    @classmethod
    def from_config_list(cls, lst):
        return cls(low=lst[0], high=lst[1])


@dataclass
class FrequencyExclusion:
    """A 1D probing-frequency interval dropped from the merged profile curve.

    Applied per side, after peak-finding: points whose probing frequency falls in
    [low, high] are removed in compute_aggregated_delays and interpolated over.
    Contrast with SpectrogramMask, which blanks spectrogram pixels beforehand.
    """
    low: float = 0.0
    high: float = 0.0
    t_min: float = 0.0
    t_max: float = 10.0
    enabled: bool = True

    def to_config_list(self):
        return [self.low, self.high, self.t_min, self.t_max]

    def to_rpspy(self):
        """The [low, high, t_min, t_max] list rpspy expects."""
        return [self.low, self.high, self.t_min, self.t_max]

    @classmethod
    def from_config_list(cls, lst):
        # Loaded exclusions are always enabled.
        if len(lst) == 4:
            print("Loading frequency exclusion with 4 values:", lst)
            return cls(low=lst[0], high=lst[1], t_min=lst[2], t_max=lst[3], enabled=True)
        elif len(lst) == 2:
            print("Loading frequency exclusion with 2 values:", lst)
            return cls(low=lst[0], high=lst[1], t_min=0.0, t_max=10.0, enabled=True) # for backward compatibility with old configs that don't have t_min and t_max
        else:
            raise ValueError("Expected 2 or 4 values in the list")


@dataclass
class SpectrogramMask:
    """A 2D box of the beat-frequency spectrogram blanked before peak-finding.

    Applied per band and side, before the maximum beat frequency is found, so the
    masked values simply never win the peak fit. Contrast with FrequencyExclusion,
    which drops whole probing-frequency columns from the final curve afterwards.

    The (t_min, t_max) range is shot/discharge time in seconds and gates which
    sweeps the mask applies to. (f_prob_min, f_prob_max) is the probing-frequency
    extent (spectrogram x-axis) and (f_beat_min, f_beat_max) the beat-frequency
    extent (spectrogram y-axis).
    """
    t_min: float = 0.0
    t_max: float = 0.0
    f_prob_min: float = 0.0
    f_prob_max: float = 0.0
    f_beat_min: float = 0.0
    f_beat_max: float = 0.0
    enabled: bool = True

    def to_config_list(self):
        return [
            self.t_min, self.t_max,
            self.f_prob_min, self.f_prob_max,
            self.f_beat_min, self.f_beat_max,
            self.enabled,
        ]

    def to_rpspy(self):
        """The flat box rpspy expects: [t_min, t_max, f_prob_min, f_prob_max, f_beat_min, f_beat_max]."""
        return [
            self.t_min, self.t_max,
            self.f_prob_min, self.f_prob_max,
            self.f_beat_min, self.f_beat_max,
        ]

    @classmethod
    def from_config_list(cls, lst):
        return cls(
            t_min=lst[0], t_max=lst[1],
            f_prob_min=lst[2], f_prob_max=lst[3],
            f_beat_min=lst[4], f_beat_max=lst[5],
            enabled=lst[6] if len(lst) > 6 else True,
        )


@dataclass
class InitFileData:
    name: str = ''
    time: Optional[np.ndarray] = field(default=None, repr=False)
    position: Optional[np.ndarray] = field(default=None, repr=False)


@dataclass
class InitValues:
    type: str = 'Default (recommended)'
    custom_value: float = 0.0
    file: InitFileData = field(default_factory=InitFileData)
    current_value: float = 0.0


@dataclass
class BeatFrequencyData:
    f_probe: Optional[np.ndarray] = field(default=None, repr=False)
    y_beatf: Optional[np.ndarray] = field(default=None, repr=False)
    y_beat_time: Optional[np.ndarray] = field(default=None, repr=False)
    df_dt: Optional[float] = None


@dataclass
class CurrentSweepData:
    data: Optional[np.ndarray] = field(default=None, repr=False)
    x_data: Optional[np.ndarray] = field(default=None, repr=False)
    signal_type: str = 'real'


@dataclass
class CurrentFFTData:
    f: Optional[np.ndarray] = field(default=None, repr=False)
    fs: Optional[float] = None
    f_beat: Optional[np.ndarray] = field(default=None, repr=False)
    t: Optional[np.ndarray] = field(default=None, repr=False)
    f_probe: Optional[np.ndarray] = field(default=None, repr=False)
    unfiltered_Sxx: Optional[np.ndarray] = field(default=None, repr=False)
    Sxx: Optional[np.ndarray] = field(default=None, repr=False)


@dataclass
class CurrentDisplayData:
    y_beatf: Optional[np.ndarray] = field(default=None, repr=False)
    y_dis: Optional[np.ndarray] = field(default=None, repr=False)
    y_beat_time: Optional[np.ndarray] = field(default=None, repr=False)
    df_dt: Optional[float] = None


@dataclass
class AggregatedDelayData:
    f_probe: Optional[np.ndarray] = field(default=None, repr=False)
    beat_time: Optional[np.ndarray] = field(default=None, repr=False)


@dataclass
class DetectorSelection:
    band: str = 'K'
    side: str = 'HFS'
    sweep: int = 0
    burst_size: int = DEFAULT_BURST_SIZE


@dataclass
class ReconstructionInput:
    shot: int = 0
    file_path: str = ''
    spect_params: dict = field(default_factory=dict)
    filters: dict = field(default_factory=dict)
    frequency_exclusions: dict = field(default_factory=dict)
    spectrogram_masks: dict = field(default_factory=dict)
    # Bands to reconstruct, (name, side, dtype) each. None leaves the choice to rpspy.
    used_bands: Optional[list] = None
    # The shot whose linearization tables are used. None means the shot itself.
    linearization_shot: Optional[int] = None
    burst_size: int = DEFAULT_BURST_SIZE
    background_burst_size: int = DEFAULT_BURST_SIZE
    start_time: float = DEFAULT_START_TIME
    end_time: float = DEFAULT_END_TIME
    time_step: float = DEFAULT_TIMESTEP
    density_cutoff_times: Optional[np.ndarray] = None
    density_cutoff_values: Optional[np.ndarray] = None
    custom_density_cutoff: bool = False #TODO: remove this variable
    density_cutoff_value: float = DEFAULT_DENSITY_CUTOFF #TODO: remove this variable
    density_cutoff_multiplier: float = DEFAULT_CUSTOM_DENSITY_CUTOFF_MULTIPLIER
    write_private_shotfile: bool = False
    write_public_shotfile: bool = False
    write_hdf5: bool = True
    hdf5_destination_path: Optional[str] = None
    get_init_hfs: object = None
    get_init_lfs: object = None
