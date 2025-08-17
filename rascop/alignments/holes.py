from __future__ import annotations

import numpy as np
from symusic import Score

from .alignment import Alignment
from ..midi.utils import shift_midi_events, clean_controls_in_interval


def detect_alignment_holes(
        score_midi: Score,
        perf_midi: Score,
        alignment: Alignment,
        score_holes: bool = True,
        threshold: float = 0.75,
        window: int = 31
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    score_notes = score_midi.tracks[0].notes
    score_ticks = score_notes.numpy()["time"]
    pair_to_score, score_to_pair = alignment.match_with_midi(score_midi, is_score_midi=True)

    perf_notes = perf_midi.to("second").tracks[0].notes
    perf_times = perf_notes.numpy()["time"]
    pair_to_perf, perf_to_pair = alignment.match_with_midi(perf_midi, is_score_midi=False)

    if score_holes:
        is_missing = (pair_to_perf == -1)[score_to_pair]
    else:
        is_missing = (pair_to_score == -1)[perf_to_pair]

    note_missing_ratios = np.convolve(is_missing, np.ones(window), mode="same") / window

    start_ids = np.where(note_missing_ratios >= threshold)[0]
    end_ids = []
    for idx in start_ids:
        normal_ids = np.where(note_missing_ratios[idx:] < threshold * 0.8)[0]
        end_ids.append(normal_ids[0] + idx if len(normal_ids) > 0 else len(pair_to_score))
    end_ids = np.array(end_ids)

    hole_note_ranges = np.array([(start_ids[end_ids == end].min(), end) for end in np.unique(end_ids)])

    if score_holes:
        data_times, other_times = score_ticks, perf_times
        pair_to_data, data_to_pair = pair_to_score, score_to_pair
        pair_to_other, other_to_pair = pair_to_perf, perf_to_pair
    else:
        data_times, other_times = perf_times, score_ticks
        pair_to_data, data_to_pair = pair_to_perf, perf_to_pair
        pair_to_other, other_to_pair = pair_to_score, score_to_pair

    hole_data_times = np.array([
        (data_times[start], data_times[end])
        for start, end in hole_note_ranges
    ])

    inside_hole = np.zeros_like(data_times, dtype=bool)
    for start, end in hole_data_times:
        inside_hole = inside_hole | (data_times >= start) & (data_times <= end)

    # compute hole performance times
    if len(hole_data_times) > 0:
        hole_other_times = []
        data_to_other = pair_to_other[data_to_pair]

        for hole_start, hole_end in hole_data_times:
            left = np.where((data_times < hole_start) & (data_to_pair != -1) & (data_to_other != -1))[0]
            left = left[-1] if len(left) else None

            right = np.where((data_times > hole_end) & (data_to_pair != -1) & (data_to_other != -1))[0]
            right = right[0] if len(right) else None

            hole_other_times.append((
                other_times[pair_to_other[data_to_pair[left]]] if left is not None else 0.,
                other_times[pair_to_other[data_to_pair[right]]] if right is not None else other_times.max(),
            ))

        hole_other_times = np.array(hole_other_times)
    else:
        hole_data_times, hole_other_times = np.empty((0, 2)), np.empty((0, 2))

    if score_holes:
        hole_ticks, hole_times = hole_data_times, hole_other_times
    else:
        hole_ticks, hole_times = hole_other_times, hole_data_times

    return hole_ticks, hole_times, note_missing_ratios, inside_hole


class AlignmentHoleProcessor:
    def __init__(
            self,
            score_midi: Score,
            perf_midi: Score,
            alignment: Alignment,
    ):
        self.score_midi = score_midi
        self.perf_midi = perf_midi
        self.alignment = alignment

    def __call__(
            self,
            score_threshold: float = 0.75,
            performance_threshold: float = 0.75,
            window: int = 31,
            detect_score_holes: bool = True,
            detect_performance_holes: bool = False,
            tune_hole_time_lengths: bool = False,
            delete_notes_in_holes: bool = False
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        hole_ticks, hole_times = np.empty((0, 2)), np.empty((0, 2))
        hole_time_shifts = np.empty((0, 1))
        note_missing_ratios = np.empty((0))

        if detect_score_holes:
            score_hole_ticks, score_hole_times, score_note_missing_ratios, _ = detect_alignment_holes(
                score_midi=self.score_midi, perf_midi=self.perf_midi, alignment=self.alignment,
                score_holes=True, threshold=score_threshold, window=window
            )

            hole_ticks = np.concatenate([hole_ticks, score_hole_ticks]).astype(int)
            hole_times = np.concatenate([hole_times, score_hole_times])
            note_missing_ratios = np.concatenate([note_missing_ratios, score_note_missing_ratios])

        if detect_performance_holes:
            perf_hole_ticks, perf_hole_times, perf_note_missing_ratios, _ = detect_alignment_holes(
                score_midi=self.score_midi, perf_midi=self.perf_midi, alignment=self.alignment,
                score_holes=False, threshold=performance_threshold, window=window
            )
            if len(perf_hole_ticks) > 0:
                tempos = (np.diff(perf_hole_ticks) / np.diff(perf_hole_times)).reshape(
                    -1) / self.perf_midi.ticks_per_quarter * 60
                mask = (tempos < 15) | (tempos > 480)
                perf_hole_ticks, perf_hole_times = perf_hole_ticks[mask], perf_hole_times[mask]

            hole_ticks = np.concatenate([hole_ticks, perf_hole_ticks]).astype(int)
            hole_times = np.concatenate([hole_times, perf_hole_times])
            note_missing_ratios = np.concatenate([note_missing_ratios, perf_note_missing_ratios])

        if len(hole_ticks) > 0:
            if tune_hole_time_lengths:
                hole_time_shifts = self.tune_hole_time_lengths(hole_ticks=hole_ticks)
            else:
                hole_time_shifts = np.zeros(len(hole_ticks))

            if delete_notes_in_holes:
                self.delete_notes_in_holes(hole_ticks=hole_ticks)
                self.delete_notes_in_time_holes(hole_times=hole_times)

        return hole_ticks, hole_times, note_missing_ratios, hole_time_shifts

    def tune_hole_time_lengths(self, hole_ticks: np.ndarray) -> np.ndarray:
        if len(hole_ticks) == 0:
            return np.array([])

        score_midi, perf_midi, alignment = self.score_midi, self.perf_midi, self.alignment
        score_notes = score_midi.tracks[0].notes
        score_ticks = score_notes.numpy()["time"]
        ticks_per_quarter = score_midi.ticks_per_quarter

        pair_to_score, _ = alignment.match_with_midi(score_midi, is_score_midi=True)
        pair_to_perf, _ = alignment.match_with_midi(perf_midi, is_score_midi=False)

        pair_to_score[pair_to_perf == -1] = -1
        score_to_pair = np.full(len(score_notes), fill_value=-1)
        mask = pair_to_score != -1
        score_to_pair[pair_to_score[mask]] = np.arange(len(pair_to_score))[mask]

        score_to_pair0 = np.array(score_to_pair)
        for hole_start, hole_end in hole_ticks:
            score_to_pair[np.logical_and(score_ticks >= hole_start, score_ticks <= hole_end)] = -1

        hole_time_shifts = []
        for hole_start, hole_end in hole_ticks:
            # find two left and right known performed notes
            pre_left = post_right = None

            left = np.where(np.logical_and(score_ticks < hole_start, score_to_pair0 != -1))[0]
            left = left[-1] if len(left) else None
            if left is not None:
                pre_left = np.where(np.logical_and(
                    score_ticks < score_notes[left].start - 4 * ticks_per_quarter,
                    score_to_pair != -1
                ))[0]
                pre_left = pre_left[-1] if len(pre_left) else None

            right = np.where(np.logical_and(score_ticks > hole_end, score_to_pair0 != -1))[0]
            right = right[0] if len(right) else None
            if right is not None:
                post_right = np.where(np.logical_and(
                    score_ticks > score_notes[right].start + 4 * ticks_per_quarter,
                    score_to_pair != -1
                ))[0]
                post_right = post_right[0] if len(post_right) else None

            if any((x is None for x in [pre_left, left, right, post_right])) \
                    or pre_left == left or right == post_right:  # need to think
                hole_time_shifts.append(0.)
                continue

            left, pre_left = map(lambda x: max(0, x), (left, pre_left))
            right, post_right = map(lambda x: min(len(score_notes) - 1, x), (right, post_right))

            def _compute_tick_time_shifts(_left, _right):
                _tick_shift = score_notes[_right].start - score_notes[_left].start
                _time_shift = alignment.pairs[score_to_pair0[_right]].perf_note.start \
                              - alignment.pairs[score_to_pair0[_left]].perf_note.start
                return _tick_shift, _time_shift

            # compute expected tempo for the hole region
            pre_tick_shift, pre_time_shift = _compute_tick_time_shifts(pre_left, left)
            post_tick_shift, post_time_shift = _compute_tick_time_shifts(right, post_right)
            pre_tempo = pre_tick_shift / pre_time_shift
            post_tempo = post_tick_shift / post_time_shift
            expected_tempo = (pre_tempo + post_tempo) / 2

            # compute the expected time and its deviation from real performed time
            tick_shift, time_shift = _compute_tick_time_shifts(left, right)
            expected_time_shift = tick_shift / expected_tempo
            required_time_shift = (expected_time_shift - time_shift)
            hole_time_shifts.append(required_time_shift)

            if required_time_shift > 0.:  # shift all notes if hole time length is not enough
                start_offset = alignment.pairs[score_to_pair[left]].perf_note.start - 1e-5
                _, shifted_indices = shift_midi_events(
                    perf_midi, time_shift=required_time_shift, offset=start_offset,
                    inplace=True, return_shifted_indices=True
                )
                sort_ids = np.argsort(pair_to_perf)
                shift_ids = sort_ids[np.searchsorted(pair_to_perf[sort_ids], shifted_indices["note"][0][1])]
                alignment.shift_notes(
                    time_shift=required_time_shift, offset=start_offset,
                    score_notes=False, shift_indices=shift_ids
                )

        return np.array(hole_time_shifts)

    def delete_notes_in_holes(self, hole_ticks: np.ndarray) -> tuple[Score, Alignment]:
        score_midi, perf_midi, alignment = self.score_midi, self.perf_midi, self.alignment

        score_notes = score_midi.tracks[0].notes
        _, score_to_pair = alignment.match_with_midi(score_midi, is_score_midi=True)

        perf_notes = perf_midi.tracks[0].notes
        pair_to_perf, _ = alignment.match_with_midi(perf_midi, is_score_midi=False)

        for hole_start, hole_end in hole_ticks:
            hole_start_time, hole_end_time = perf_midi.end(), perf_midi.start()
            for i, note in enumerate(score_notes):
                if hole_start <= note.start <= hole_end:
                    pair = alignment.pairs[score_to_pair[i]]

                    if pair.perf_note is not None:
                        perf_note = perf_notes[pair_to_perf[score_to_pair[i]]]
                        hole_start_time = min(perf_note.time, hole_start_time)
                        hole_end_time = max(perf_note.time, hole_end_time)
                        perf_note.time = -1

                        pair.perf_note = None
                elif note.start > hole_end:
                    break

            if hole_start_time > hole_end_time:
                continue

            perf_midi = clean_controls_in_interval(perf_midi, start=hole_start_time, end=hole_end_time)

        perf_midi.tracks[0].notes = list(filter(lambda n: n.time != -1, perf_midi.tracks[0].notes))
        alignment.preprocess_pairs(sort=True, clean_duplicates=False)

        return perf_midi, alignment

    def delete_notes_in_time_holes(
            self,
            hole_times: np.ndarray
    ) -> tuple[Score, Alignment]:
        perf_midi, alignment = self.perf_midi, self.alignment

        perf_notes = perf_midi.tracks[0].notes
        pair_to_perf, _ = alignment.match_with_midi(perf_midi, is_score_midi=False)

        for hole_start_time, hole_end_time in hole_times:
            for i, pair in enumerate(alignment.pairs):
                if pair.perf_note is not None:
                    if hole_start_time <= pair.perf_note.start <= hole_end_time:
                        perf_notes[pair_to_perf[i]].time = -1
                        pair.perf_note = None

            perf_midi = clean_controls_in_interval(perf_midi, start=hole_start_time, end=hole_end_time)

        perf_midi.tracks[0].notes = list(filter(lambda n: n.time != -1, perf_midi.tracks[0].notes))
        alignment.preprocess_pairs(sort=True, clean_duplicates=False)

        return perf_midi, alignment
