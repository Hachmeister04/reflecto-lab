import logging
import json
import numpy as np
from concurrent.futures import ThreadPoolExecutor
import scipy.constants as cst
import rpspy

from constants import (
    BANDS, SIDES,
    DEFAULT_LINEARIZATION_SWEEP,
    DEFAULT_START_TIME, DEFAULT_END_TIME, DEFAULT_TIMESTEP, 
    DEFAULT_CUSTOM_DENSITY_CUTOFF, DEFAULT_DENSITY_CUTOFF, DEFAULT_CUSTOM_DENSITY_CUTOFF_MULTIPLIER
)
from model.shot_inspection import ShotInspection
from model.state import (
    SpectrogramParams, FilterRange, FrequencyExclusion, SpectrogramMask,
    InitValues, InitFileData, BeatFrequencyData,
    CurrentSweepData, CurrentFFTData, CurrentDisplayData,
    AggregatedDelayData, DetectorSelection,
)
from utils.helpers import cached_get_auto_linearization_from_shares, r_to_rho

logger = logging.getLogger(__name__)

# Names of the bands recorded as I/Q signals, from the definition in rpspy
COMPLEX_BANDS = frozenset(b.name for b in rpspy.MAX_BANDS if b.dtype == 'complex')


class ShotModel:
    """Pure data model for reflectometry analysis. No PyQt dependency."""

    def __init__(self):
        # Shot identity
        self.shot = 0
        self.file_path = ''
        self.time_stamps = None

        # Linearization: the shot whose tables are used for every band. The shot itself, unless the user
        # chose another because its own tables lack entries for a band.
        self.linearization_reference_shot = 0

        # Bands: a list of rpspy.BandSignal (name, side, dtype). The raw signals that the shot has, and
        # the ones among them that are processed (they have linearization entries, and were not left out
        # by the user). The per-detector state below exists for every band the diagnostic can have, but
        # only the used ones are read and processed.
        self.raw_bands = []
        self.used_bands = []

        # Per-detector state: Dict[side][band]
        self.spect_params = {
            side: {
                band: SpectrogramParams(
                    # The dispersion is subtracted by default on the I/Q bands (V and W)
                    subtract_dispersion=band in COMPLEX_BANDS
                ) for band in BANDS
            } for side in SIDES
        }
        self.filters = {
            side: {band: FilterRange() for band in BANDS} for side in SIDES
        }
        self.beat_frequencies = {
            side: {band: BeatFrequencyData() for band in BANDS} for side in SIDES
        }
        self.background_spectrograms = {
            side: {band: None for band in BANDS} for side in SIDES
        }

        # Per-side 1D probing-frequency intervals dropped from the merged profile
        self.frequency_exclusions = {side: [] for side in SIDES}
        self.init_values = {side: InitValues() for side in SIDES}

        # Per-detector (band+side) 2D spectrogram boxes blanked before peak-finding
        self.spectrogram_masks = {side: {band: [] for band in BANDS} for side in SIDES}

        # Current detector selection
        self.detector = DetectorSelection()

        # Reconstruction time range
        self.reconstruction_start_time = DEFAULT_START_TIME
        self.reconstruction_end_time = DEFAULT_END_TIME
        self.reconstruction_time_step = DEFAULT_TIMESTEP

        # Current computed data
        self.current_sweep = CurrentSweepData()
        self.current_fft = CurrentFFTData()
        self.current_display = CurrentDisplayData()
        self.current_band = None  # rpspy.Band of the current detector, see compute_band_burst

        # Aggregated delay data
        self.aggregated_hfs = AggregatedDelayData()
        self.aggregated_lfs = AggregatedDelayData()

        # Cached shot-level data
        self.sampling_frequency = None

        # Persistent thread pool for parallel computation
        self._executor = ThreadPoolExecutor(max_workers=4)

        # Limiter/initialization
        self.inner_limiter = 0.0
        self.outer_limiter = 0.0
        self.hfs_gd_at_zero_fp = 0.0
        self.lfs_gd_at_zero_fp = 0.0
        self.get_init = None

        # Custom density cutoff
        self.custom_density_cutoff = DEFAULT_CUSTOM_DENSITY_CUTOFF 
        self.custom_density_cutoff_value = DEFAULT_DENSITY_CUTOFF
        self.custom_density_cutoff_multiplier = DEFAULT_CUSTOM_DENSITY_CUTOFF_MULTIPLIER
        #self.density_cutoff_times = None
        #self.density_cutoff_values = None

    # --- Shot loading ---

    def load_shot_from_path(self, file_path, linearization_shot=None):
        """Load shot from file path, with all the bands that can be processed.

        Raises FileNotFoundError/ValueError on failure. See `inspect_shot` and `load_shot`
        to choose the bands.
        """
        from utils.helpers import get_shot_from_path
        self.load_shot(self.inspect_shot(get_shot_from_path(file_path), file_path, linearization_shot))

    def load_shot_from_number(self, shot, linearization_shot=None):
        """Load shot by number, with all the bands that can be processed. Raises FileNotFoundError on failure."""
        from utils.helpers import get_path_from_shot
        self.load_shot(self.inspect_shot(shot, get_path_from_shot(shot), linearization_shot))

    def inspect_shot(self, shot, file_path, linearization_shot=None):
        """What a shot has: raw signals, and the entries of each band in the linearization tables.

        Does not change the model. The tables are those of `linearization_shot`, which defaults to `shot`
        itself. Tables that cannot be read do not raise: they are reported by the inspection (a band
        cannot be processed without them).

        Raises:
            FileNotFoundError: if the folder has no timestamps, or none of the bands.
        """
        rpspy.get_timestamps(shot, file_path)
        raw_bands = rpspy.get_available_bands(shot, file_path)
        if not raw_bands:
            raise FileNotFoundError(f"Shot {shot} has no band signals in {file_path}")

        linearization_shot = shot if linearization_shot is None else int(linearization_shot)
        try:
            table_entries, table_error = rpspy.get_linearization_table_entries(linearization_shot), None
        except FileNotFoundError as e:
            table_entries, table_error = {}, str(e)
        return ShotInspection(shot, file_path, linearization_shot, list(raw_bands), table_entries, table_error)

    def load_shot(self, inspection, selected=None):
        """Make the inspected shot the loaded one, processing the `selected` bands.

        Parameters:
            inspection: ShotInspection from `inspect_shot`.
            selected: set of (band name, side), or None for all the bands that can be processed.
                The ones that cannot (no raw signal, no linearization entries) are ignored.

        Raises:
            ValueError: if no band is left to process. Nothing changes if it raises.
        """
        usable = inspection.usable_bands()
        used_bands = usable if selected is None else [b for b in usable if (b.name, b.side) in selected]
        if not used_bands:
            if not usable:
                raise ValueError(
                    f"No band of shot {inspection.shot} can be processed: none has entries in the "
                    f"linearization tables of shot {inspection.linearization_shot}.")
            raise ValueError("No band is selected.")

        self.shot = inspection.shot
        self.file_path = inspection.file_path
        self.linearization_reference_shot = inspection.linearization_shot
        self.raw_bands = list(inspection.raw_bands)
        self.used_bands = used_bands

        # What was computed for the previous shot must not be taken for this one's
        # (a band that the previous shot had and this one does not)
        self.beat_frequencies = {side: {band: BeatFrequencyData() for band in BANDS} for side in SIDES}
        self.background_spectrograms = {side: {band: None for band in BANDS} for side in SIDES}

    def linearization_shotfile_dir(self):
        """Folder of the shot of the linearization, when it is not the shot itself: left to rpspy to find."""
        return self.file_path if self.linearization_reference_shot == self.shot else None

    # --- Bands in use ---

    @property
    def used_band_names(self):
        """Names of the bands that are processed on any side, in the order of BANDS."""
        return [name for name in BANDS if any(b.name == name for b in self.used_bands)]

    def bands_on_side(self, side):
        """Names of the bands that are processed on `side`, in the order of BANDS."""
        return [name for name in BANDS if any(b.name == name and b.side == side for b in self.used_bands)]

    @property
    def used_sides(self):
        """Sides that have at least one band that is processed, in the order of SIDES."""
        return [side for side in SIDES if self.bands_on_side(side)]

    def post_load_init(self):
        """Run after successful shot load: backgrounds, limiters, timestamps."""
        self.sampling_frequency = rpspy.get_sampling_frequency(self.shot, self.file_path)
        self.time_stamps = rpspy.get_timestamps(self.shot, self.file_path)
        self.prewarm_shot_wide_data()
        self.compute_all_backgrounds()
        self._init_default_limiters()

    def _init_default_limiters(self):
        """Set default limiter positions from rpspy."""
        self.inner_limiter = rpspy.get_reflectometry_limiter_position('hfs')
        self.hfs_gd_at_zero_fp = 2 * (self.inner_limiter - rpspy.get_antenna_position('hfs')) / cst.c
        self.init_values['HFS'].current_value = self.inner_limiter

        self.outer_limiter = rpspy.get_reflectometry_limiter_position('lfs')
        self.lfs_gd_at_zero_fp = 2 * (rpspy.get_antenna_position('lfs') - self.outer_limiter) / cst.c
        self.init_values['LFS'].current_value = self.outer_limiter

    # --- Initialization ---

    def initialize_limiters(self, side, timestamp, update_all_sides=True, define_init_funcs=False):
        """Compute limiter positions based on init_values.

        Args:
            side: Current active side ('HFS' or 'LFS').
            timestamp: Current sweep timestamp.
            update_all_sides: If True, also process 'From file' init for both sides.
            define_init_funcs: If True, create self.get_init closure.
        """
        iv = self.init_values[side]

        if iv.type == 'Default (recommended)':
            if side == 'HFS':
                self.inner_limiter = rpspy.get_reflectometry_limiter_position('hfs')
                self.hfs_gd_at_zero_fp = 2 * (self.inner_limiter - rpspy.get_antenna_position('hfs')) / cst.c
            elif side == 'LFS':
                self.outer_limiter = rpspy.get_reflectometry_limiter_position('lfs')
                self.lfs_gd_at_zero_fp = 2 * (rpspy.get_antenna_position('lfs') - self.outer_limiter) / cst.c

        elif iv.type == 'Custom':
            if side == 'HFS':
                self.inner_limiter = iv.custom_value
                self.hfs_gd_at_zero_fp = 2 * (self.inner_limiter - rpspy.get_antenna_position('hfs')) / cst.c
            elif side == 'LFS':
                self.outer_limiter = iv.custom_value
                self.lfs_gd_at_zero_fp = 2 * (rpspy.get_antenna_position('lfs') - self.outer_limiter) / cst.c

        if update_all_sides:
            for s in SIDES:
                ivs = self.init_values[s]
                if ivs.type == 'From file' and ivs.file.name != '':
                    limiter = np.interp(timestamp, ivs.file.time, ivs.file.position)
                    if s == 'HFS':
                        self.inner_limiter = limiter
                        self.hfs_gd_at_zero_fp = 2 * (self.inner_limiter - rpspy.get_antenna_position('hfs')) / cst.c
                        ivs.current_value = self.inner_limiter
                    if s == 'LFS':
                        self.outer_limiter = limiter
                        self.lfs_gd_at_zero_fp = 2 * (rpspy.get_antenna_position('lfs') - self.outer_limiter) / cst.c
                        ivs.current_value = self.outer_limiter

        if side == 'HFS':
            self.init_values[side].current_value = self.inner_limiter
        elif side == 'LFS':
            self.init_values[side].current_value = self.outer_limiter

        if define_init_funcs:
            def get_init(s, time):
                if self.init_values[s].type == 'From file':
                    return np.interp(time, self.init_values[s].file.time, self.init_values[s].file.position)
                else:
                    return self.inner_limiter if s == 'HFS' else self.outer_limiter
            self.get_init = get_init

    def get_current_limiter_value(self, side):
        """Get the current limiter value for the given side."""
        if side == 'HFS':
            return self.inner_limiter
        return self.outer_limiter

    # --- Processing ---
    #
    # Everything below calls the same rpspy functions that rpspy.full_profile_reconstruction
    # runs, on the same settings, for a single instant. Do not reimplement a processing step
    # here: the preview would silently stop matching the reconstruction.

    @staticmethod
    def signal_type(band, side):
        return rpspy.get_band_dtype(band, side)

    def _background_burst_size(self, sp):
        """Burst size of the background, which defaults to the burst size of the signal."""
        return sp.background_burst_size if sp.background_burst_size is not None else self.detector.burst_size

    def _current_time(self):
        """Time of the sweep being looked at, as the single instant rpspy processes."""
        return np.array([self.time_stamps[self.detector.sweep]])

    def prewarm_shot_wide_data(self):
        """Read, in parallel, what rpspy needs from the whole shot and caches.

        The probing-frequency axis of each band comes from the linearization tables of the
        whole shot, and the noise filter of the HFS profile from the whole Q-HFS signal. The
        first request of each takes a while, which is better spent at load than at the first plot.
        """
        futures = [
            self._executor.submit(rpspy.get_common_frequency_axis, self.linearization_reference_shot, band)
            for band in self.used_band_names
        ]
        futures.append(self._executor.submit(rpspy.get_qhfs_signal_deviation, self.shot, self.file_path))
        for f in futures:
            f.result()

    # --- Sweep computation ---

    def compute_sweep(self):
        """Compute linearized sweep data for current detector."""
        import time as _time
        d = self.detector
        signal_type = self.signal_type(d.band, d.side)

        _t0 = _time.perf_counter()
        data = rpspy.get_band_signal(
            self.shot, self.file_path, d.band, d.side, signal_type, d.sweep
        )[0]
        data -= 2**11 if signal_type == 'real' else (2**11 + 1j * 2**11)
        _t1 = _time.perf_counter()

        table = cached_get_auto_linearization_from_shares(self.linearization_reference_shot, d.band, d.sweep)
        _t2 = _time.perf_counter()

        x_data, data = rpspy.linearize(table, data, new_x=rpspy.get_common_frequency_axis(self.linearization_reference_shot, d.band))
        _t3 = _time.perf_counter()

        logger.info(
            "  compute_sweep: get_band_signal=%.1fms linearization_cache=%.1fms linearize=%.1fms",
            (_t1 - _t0) * 1000, (_t2 - _t1) * 1000, (_t3 - _t2) * 1000,
        )

        self.current_sweep = CurrentSweepData(
            data=data,
            x_data=x_data,
            signal_type=signal_type,
        )

    # --- Spectrogram computation ---

    def compute_band_burst(self, band, side, sweep, burst_size, sp):
        """Burst-averaged spectrogram of a band and side around `sweep`.

        If `sp` selects a coherent background method, the background is removed from the
        linearized sweeps before the spectrogram, as in the reconstruction.

        Returns:
            rpspy.Band: with `burst_spectrogram` of shape (1, n_beat, n_probe), the axes
            `x` (probing frequency) and `y` (beat frequency), `frequency` (linearized sweep axis),
            `sweep_rate`, `dispersion` and `tau_offset`.
        """
        all_sweeps, burst_mode = rpspy.burst_windows(sweep, burst_size)
        preprocess = None
        if sp.subtracts_coherent_background:
            preprocess = self._coherent_background_preprocess(band, side, all_sweeps, sp)
        return rpspy.band_burst_spectrogram(
            self.shot, band, side, self.signal_type(band, side), all_sweeps, burst_mode,
            subtract_dispersion=bool(sp.subtract_dispersion),
            nperseg=sp.nperseg, noverlap=sp.noverlap, nfft=sp.nfft,
            shotfile_dir=self.file_path, shot_linearization=self.linearization_reference_shot,
            linearization_shotfile_dir=self.linearization_shotfile_dir(),
            preprocess=preprocess,
        )

    def _coherent_background_preprocess(self, band, side, all_sweeps, sp):
        """`preprocess` for rpspy.band_burst_spectrogram that removes a coherent background.

        Mirrors rpspy.batch_processing: other sweeps are read and linearized, each with its own
        table, onto the band's common frequency axis, then the background is removed from the
        linearized sweeps of the burst.
        """
        signal_type = self.signal_type(band, side)

        def preprocess(signal, frequency_linear):
            def load_range(start, count):
                raw = rpspy.get_band_signal(self.shot, self.file_path, band, side, signal_type, start, count)
                raw_frequency = rpspy.get_linearization(
                    self.linearization_reference_shot, np.arange(start, start + count), band,
                    shotfile_dir=self.linearization_shotfile_dir(), use_lookup_table=True,
                )
                _, lin = rpspy.linearize(raw_frequency, raw, new_x=frequency_linear)
                return lin - (2**11 + 1j * 2**11 if np.iscomplexobj(lin) else 2**11)

            return rpspy.remove_background(
                signal, all_sweeps, sp.background_method, load_range, len(self.time_stamps),
                reference_sweep=sp.background_sweep, reference_burst_size=self._background_burst_size(sp),
                window=sp.background_window, n_components=sp.background_svd_components,
            )

        return preprocess

    def compute_group_delay(self, band_data, band, side, spectrogram, copy):
        """Group delay of one band and side at the current sweep.

        Args:
            band_data: rpspy.Band from compute_band_burst.
            spectrogram: (1, n_beat, n_probe) spectrogram, already background-subtracted if desired.
            copy: Leave `spectrogram` untouched.

        Returns:
            tuple: (group delay, beat frequency), each of shape (1, n_probe).
        """
        filt = self.filters[side][band]
        masks = [m.to_rpspy() for m in self.spectrogram_masks[side][band] if m.enabled]
        return rpspy.find_group_delay(
            spectrogram, band_data, filt.low, filt.high,
            masks=masks, times=self._current_time(), copy=copy,
        )

    def _spectrogram_for_group_delay(self, band_data, band, side):
        """The spectrogram the group delay is found on: background-subtracted if enabled.

        Only the spectrogram method subtracts here; coherent methods were already applied
        to the sweeps in compute_band_burst.
        """
        if self.spect_params[side][band].subtracts_spectrogram_background:
            return rpspy.subtract_background(band_data.burst_spectrogram, self.background_spectrograms[side][band])
        return band_data.burst_spectrogram

    def compute_current_fft(self):
        """Compute the spectrogram for current detector selection."""
        d = self.detector
        sp = self.spect_params[d.side][d.band]
        band_data = self.compute_band_burst(d.band, d.side, d.sweep, d.burst_size, sp)
        self.current_band = band_data
        self.current_fft = CurrentFFTData(
            f=band_data.frequency, fs=band_data.sampling_frequency, f_beat=band_data.y,
            f_probe=band_data.x, unfiltered_Sxx=band_data.burst_spectrogram[0],
        )

    # --- Beat frequency ---

    def compute_one_beatf(self, band, side):
        """Update beat freq data for one band/side."""
        d = self.detector
        if side == d.side and band == d.band:
            fft = self.current_fft
            disp = self.current_display
            self.beat_frequencies[side][band] = BeatFrequencyData(
                f_probe=fft.f_probe, y_beatf=disp.y_beatf,
                y_beat_time=disp.y_beat_time, df_dt=disp.df_dt,
            )
        else:
            self.beat_frequencies[side][band] = self._compute_one_beatf_result(band, side)

    def _compute_one_beatf_result(self, band, side):
        """Compute beat freq for one non-current band/side. Returns result (thread-safe)."""
        d = self.detector
        sp = self.spect_params[side][band]
        band_data = self.compute_band_burst(band, side, d.sweep, d.burst_size, sp)
        spectrogram = self._spectrogram_for_group_delay(band_data, band, side)
        tau, beat_frequency = self.compute_group_delay(band_data, band, side, spectrogram, copy=False)

        return BeatFrequencyData(
            f_probe=band_data.x, y_beatf=beat_frequency[0],
            y_beat_time=tau[0], df_dt=band_data.sweep_rate,
        )

    def compute_all_beatf(self):
        """Update beat frequencies for all the detectors of the shot in parallel."""
        import time as _time
        _t_start = _time.perf_counter()
        d = self.detector

        # Current detector — instant, uses cached FFT/display data
        self.compute_one_beatf(d.band, d.side)

        # Remaining detectors — run in parallel
        others = [
            (b.name, b.side) for b in self.used_bands
            if not (b.side == d.side and b.name == d.band)
        ]

        futures = {
            self._executor.submit(self._compute_one_beatf_result, band, side): (band, side)
            for band, side in others
        }
        for future in futures:
            band, side = futures[future]
            self.beat_frequencies[side][band] = future.result()

        _t_end = _time.perf_counter()
        logger.info("  all_beatf: %.1fms (%d detectors parallel)", (_t_end - _t_start) * 1000, len(others))

    # --- Background ---

    def compute_background(self, band, side):
        """Calculate and store background spectrogram."""
        sp = self.spect_params[side][band]
        self.background_spectrograms[side][band] = rpspy.background_spectrogram(
            self.shot, band, side, self.signal_type(band, side),
            sp.background_sweep, self._background_burst_size(sp),
            subtract_dispersion=bool(sp.subtract_dispersion),
            nperseg=sp.nperseg, noverlap=sp.noverlap, nfft=sp.nfft,
            shotfile_dir=self.file_path, shot_linearization=self.linearization_reference_shot,
            linearization_shotfile_dir=self.linearization_shotfile_dir(),
            n_sweeps=len(self.time_stamps),
        )

    def compute_all_backgrounds(self):
        """Calculate backgrounds for all the bands of the shot."""
        for b in self.used_bands:
            self.compute_background(b.name, b.side)

    # --- Profile ---

    def _limiter(self, side, time):
        """Initialization position at `time`, as rpspy.full_profile_reconstruction asks for it."""
        if self.get_init is not None:
            return self.get_init(side, time)
        return self.inner_limiter if side == 'HFS' else self.outer_limiter

    def _invert_current(self):
        """Merge the group delay of the detectors of the shot and invert it, as the reconstruction does."""
        t = self._current_time()
        bands = {
            side: [
                (self.beat_frequencies[side][band].f_probe, self.beat_frequencies[side][band].y_beat_time[None, :])
                for band in self.bands_on_side(side)
            ] for side in SIDES
        }
        exclusions = {
            side: [e.to_rpspy() for e in self.frequency_exclusions[side] if e.enabled] for side in SIDES
        }
        return rpspy.reconstruct_profiles(
            t, bands['HFS'], bands['LFS'], exclusions,
            inner_limiter=self._limiter('HFS', t), outer_limiter=self._limiter('LFS', t),
        )

    def compute_aggregated_delays(self, timestamp):
        """Build aggregated delay arrays for HFS and LFS: the points the profile is built from."""
        profiles = self._invert_current()
        for agg_data, fp, gd in [
            (self.aggregated_hfs, profiles.fp_hfs, profiles.gd_hfs[0]),
            (self.aggregated_lfs, profiles.fp_lfs, profiles.gd_lfs[0]),
        ]:
            valid = ~np.isnan(gd)
            agg_data.f_probe = fp[valid]
            agg_data.beat_time = gd[valid]

    def compute_profile(self, coordinate_mode, timestamp):
        """Compute density profile.

        The profile is what the reconstruction produces for this instant, before the density
        cutoff: the points above the cutoff are returned too so they can be shown differently.

        Returns:
            tuple: (r_HFS, ne_HFS, r_LFS, ne_LFS)
        """
        profiles = self._invert_current()

        # Same discard of noisy HFS profiles as in the reconstruction
        rpspy.apply_qhfs_noise_filter(
            self.shot, self.file_path, profiles.times, profiles.f_hfs, profiles.r_hfs, profiles.gds_hfs,
        )

        out = []
        # Each side has its own density axis
        for r, ne, side in ((profiles.r_hfs[0], profiles.ne_hfs, 'HFS'), (profiles.r_lfs[0], profiles.ne_lfs, 'LFS')):
            valid = np.isfinite(r)
            r, ne = r[valid], ne[valid]
            if coordinate_mode == 'rho-poloidal':
                r = r_to_rho(timestamp, r, self.shot, side)
            out += [r, ne]

        return tuple(out)

    # --- Display data (for current spectrogram view) ---

    def compute_current_display(self):
        """Compute dispersion and beat frequency for the current detector view."""
        d = self.detector
        band_data = self.current_band
        sp = self.spect_params[d.side][d.band]

        spectrogram = self._spectrogram_for_group_delay(band_data, d.band, d.side)
        tau, beat_frequency = self.compute_group_delay(band_data, d.band, d.side, spectrogram, copy=True)

        # What is drawn: where the background is larger than the signal, show the lowest signal
        # instead, so that a logarithmic scale can be drawn. Not used to find the group delay.
        shown = spectrogram[0]
        if sp.subtracts_spectrogram_background:
            shown = np.clip(shown, a_min=np.min(band_data.burst_spectrogram), a_max=np.inf)
        self.current_fft.Sxx = shown

        self.current_display = CurrentDisplayData(
            y_beatf=beat_frequency[0],
            y_dis=band_data.dispersion,
            y_beat_time=tau[0],
            df_dt=band_data.sweep_rate,
        )

    # --- Reconstruction time grid ---

    def reconstruction_sweeps(self):
        """Sweeps at which a reconstruction with the current settings is computed."""
        _, central_sweeps, _ = rpspy.burst_mode_handler(
            self.time_stamps, self.reconstruction_start_time, self.reconstruction_end_time,
            self.reconstruction_time_step, self.detector.burst_size,
        )
        return central_sweeps

    def snap_to_reconstruction_grid(self, sweep, previous):
        """Sweep of the reconstruction grid to show when the user moves to `sweep`.

        A small move (less than the spacing of the grid) goes to the next grid sweep in the
        direction of the move, so that scrolling one sweep at a time steps through the grid
        instead of sticking to the sweep it started from. A larger move goes to the nearest
        grid sweep.

        Args:
            sweep: Sweep the user asked for.
            previous: Sweep that was shown before.
        """
        grid = np.asarray(self.reconstruction_sweeps())
        if sweep in grid:
            return int(sweep)

        spacing = np.max(np.diff(grid)) if len(grid) > 1 else np.inf
        if 0 < abs(sweep - previous) < spacing:
            if sweep > previous:
                above = grid[grid > sweep]
                if len(above):
                    return int(above[0])
            else:
                below = grid[grid < sweep]
                if len(below):
                    return int(below[-1])
        return int(grid[np.argmin(np.abs(grid - sweep))])

    # --- Config serialization ---

    def save_config(self, path):
        """Serialize current params/filters/exclusions to JSON."""
        params_dict = {}
        for side in SIDES:
            params_dict[side] = {}
            for band in BANDS:
                params_dict[side][band] = self.spect_params[side][band].to_config_dict()

        filters_dict = {}
        for side in SIDES:
            filters_dict[side] = {}
            for band in BANDS:
                filters_dict[side][band] = self.filters[side][band].to_config_list()

        exclusions_dict = {}
        for side in SIDES:
            exclusions_dict[side] = [
                excl.to_config_list() for excl in self.frequency_exclusions[side] if excl.enabled
            ]

        masks_dict = {}
        for side in SIDES:
            masks_dict[side] = {}
            for band in BANDS:
                masks_dict[side][band] = [
                    mask.to_config_list() for mask in self.spectrogram_masks[side][band]
                ]


        data = {
            'parameters': params_dict,
            'filters': filters_dict,
            'burst_size': self.detector.burst_size,
            'frequency_exclusions': exclusions_dict,
            'exclusion_filters': exclusions_dict,  # for backward compatibility
            'spectrogram_masks': masks_dict,
            'exclusion_regions': masks_dict,  # for backward compatibility
            'reconstruction_times': {
                'start_time': self.reconstruction_start_time,
                'end_time': self.reconstruction_end_time,
                'time_step': self.reconstruction_time_step,
            },
            'custom_density_cutoff': {
                'custom_density_cutoff': self.custom_density_cutoff, #TODO: best to save the array of times and densities??
                'custom_density_cutoff_value': self.custom_density_cutoff_value,
                'custom_density_cutoff_multiplier': self.custom_density_cutoff_multiplier,
            },
        }

        with open(path, 'w') as f:
            json.dump(data, f, indent=4)

        logger.info("Config saved to %s", path)

    def load_config(self, path):
        """Deserialize params/filters/exclusions from JSON."""
        print("before load:", self.frequency_exclusions)
        with open(path, 'r') as f:
            data = json.load(f)

        self.detector.burst_size = data.get('burst_size', 1)

        params = data.get('parameters', {})
        for side in SIDES:
            for band in BANDS:
                if side in params and band in params[side]:
                    self.spect_params[side][band] = SpectrogramParams.from_config_dict(params[side][band])
                    # if not in config file use burst size
                    if self.spect_params[side][band].background_burst_size is None:
                        self.spect_params[side][band].background_burst_size = self.detector.burst_size

        filters = data.get('filters', {})
        for side in SIDES:
            for band in BANDS:
                if side in filters and band in filters[side]:
                    self.filters[side][band] = FilterRange.from_config_list(filters[side][band])

        # These two were renamed: 'exclusion_filters' -> 'frequency_exclusions' and
        # 'exclusion_regions' -> 'spectrogram_masks'. Fall back to the old key names
        # so configs written before the rename still load.
        try:
            exclusions = data['frequency_exclusions']
        except KeyError:
            exclusions = data.get('exclusion_filters', {})
        for side in SIDES:
            if side in exclusions:
                self.frequency_exclusions[side] = [
                    FrequencyExclusion.from_config_list(e) for e in exclusions[side]
                ]

        try:
            masks = data['spectrogram_masks']
        except KeyError:
            masks = data.get('exclusion_regions', {})
        for side in SIDES:
            for band in BANDS:
                if side in masks and band in masks[side]:
                    self.spectrogram_masks[side][band] = [
                        SpectrogramMask.from_config_list(m) for m in masks[side][band]
                    ]


        # Older config files have no 'reconstruction_times' key; keep current values then.
        recon_times = data.get('reconstruction_times', {})
        self.reconstruction_start_time = recon_times.get('start_time', self.reconstruction_start_time)
        self.reconstruction_end_time = recon_times.get('end_time', self.reconstruction_end_time)
        self.reconstruction_time_step = recon_times.get('time_step', self.reconstruction_time_step)

        # Older config files have no 'custom_density_cutoff' key; keep current values then.
        custom_density_cutoff = data.get('custom_density_cutoff',  {})
        self.custom_density_cutoff = custom_density_cutoff.get('custom_density_cutoff', self.custom_density_cutoff)
        self.custom_density_cutoff_value = custom_density_cutoff.get('custom_density_cutoff_value', self.custom_density_cutoff_value)
        self.custom_density_cutoff_multiplier = custom_density_cutoff.get('custom_density_cutoff_multiplier', self.custom_density_cutoff_multiplier)

        print("after load:", self.frequency_exclusions)