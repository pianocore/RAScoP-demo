from __future__ import annotations

import copy

import numpy as np
from symusic import Score, TextMeta
from symusic.core import Tick

from .alignment import PositionPair, Alignment
from ..midi.timing import MIDITimeMapper
from ..midi.utils import shift_midi_events, clean_controls_in_interval


def get_mean_onset_time(
        chord_notes: list[PositionPair],
        prev_onset_time: float | None = None,
        proj_time: float | None = None,
        min_deviation: float = 0.02,
        max_deviation: float = 0.25,
        num_deviations: int = 2,
        max_tempo_change: float = 0.5,
        min_time_shift: float | None = None,
        max_time_shift: float | None = None
):
    original_notes = chord_notes
    original_perf_times = np.array([note.perf_time for note in original_notes])

    included_indices = list(range(len(original_notes)))
    current_perf_times = original_perf_times
    mean_onset_time = current_perf_times.mean()

    time_diff = None
    if prev_onset_time is not None and proj_time is not None:
        time_diff = proj_time - prev_onset_time
        min_time_shift = time_diff / (1 + max_tempo_change) if min_time_shift is None else min_time_shift
        max_time_shift = time_diff * (1 + max_tempo_change) if max_time_shift is None else max_time_shift

    while True:
        if not included_indices:
            break

        # check for onset outliers
        is_onset_outlier = False
        if len(included_indices) > 1:
            abs_deviations = np.abs(current_perf_times - mean_onset_time)
            sigma = np.sqrt((abs_deviations ** 2).mean())
            threshold_onset = min(max_deviation, max(min_deviation, num_deviations * sigma))
            is_onset_outlier = abs_deviations.max() > threshold_onset

        # check for tempo outliers
        is_tempo_outlier, abs_proj_deviations = False, None
        if time_diff is not None:
            min_proj_time = prev_onset_time + min_time_shift
            max_proj_shift = prev_onset_time + max_time_shift
            is_tempo_outlier = (current_perf_times < min_proj_time) | (current_perf_times > max_proj_shift)

        if not (is_onset_outlier or np.any(is_tempo_outlier)):
            break

        if np.any(is_tempo_outlier):
            remove_index = np.where(is_tempo_outlier)[0][0]
        elif is_onset_outlier:
            if len(included_indices) == 2:
                included_indices = []
                break
            else:
                remove_index = np.argmax(abs_deviations)
        else:
            break

        try:
            del included_indices[remove_index]
        except IndexError:
            raise

        if len(included_indices) == 0:
            break

        current_perf_times = original_perf_times[included_indices]
        mean_onset_time = current_perf_times.mean()

    final_chord_notes = [original_notes[i] for i in included_indices]
    if not final_chord_notes:
        return [], np.nan

    if len(included_indices) < len(original_notes):
        mean_onset_time = original_perf_times[included_indices].mean()

    return final_chord_notes, mean_onset_time


def compute_local_tempo(
        end_tick,
        end_time,
        candidate_ticks,
        candidate_times,
        tempo_time_window,
        tempo_tick_window,
        min_window_onsets: int = 8,
        min_tempo: int = 15,
        max_tempo: int = 480,
        ticks_per_quarter: int = 480
):
    if len(candidate_ticks) == 0:
        return None

    # extract candidate ticks and times
    candidate_ticks, candidate_times = np.array(candidate_ticks), np.array(candidate_times)
    tick_diff = end_tick - candidate_ticks
    time_diff = end_time - candidate_times

    # build masks according to the criteria
    cond1 = (tick_diff >= tempo_tick_window[0]) & (tick_diff <= tempo_tick_window[1]) \
            & (time_diff >= tempo_time_window[0]) & (time_diff <= tempo_time_window[1])
    mask = cond1

    # check extended criteria for extra window
    if mask.sum() < min_window_onsets:
        cond2 = (time_diff >= tempo_time_window[0]) & (time_diff <= 2 * tempo_time_window[1])
        mask = cond1 | cond2
        k = min(len(mask), min_window_onsets)
        mask[np.argpartition(tick_diff, -k)[:-k]] = False

    # if we have too few valid candidates, return None
    if mask.sum() == 0:
        return None

    valid_tick_diff = tick_diff[mask]
    valid_time_diff = time_diff[mask]

    # compute local tempos in beats per minute:
    # (tick_diff / time_diff) gives ticks/second; converting to bpm:
    local_tempos = valid_tick_diff / valid_time_diff * 60 / ticks_per_quarter

    # use weights that favor smaller time differences
    weights = 1 - valid_time_diff / (valid_time_diff.max() + 0.01)
    weights /= weights.sum()
    tempo = (weights * local_tempos).sum()

    # clamp tempo between min_tempo and max_tempo
    tempo = min(max_tempo, max(min_tempo, tempo))

    # return the seconds-per-tick value
    return 60 / (tempo * ticks_per_quarter)


def compute_cleaned_onset_pairs(
        position_pairs: list[PositionPair],
        min_tempo: int = 15,
        max_tempo: int = 480,
        max_onset_delay: float = -1.,
        max_break: float = 10.,
        min_time_diff: float = 1e-2,
        shift_note_breaks: bool = False,
        leave_on_break: bool = False,
        tempo_time_window: tuple[float, float] = (0.5, 8.),
        tempo_quarter_window: tuple[float, float] = (0.5, 16.),
        min_window_onsets: int = 8,
        verbose: bool = False
):
    def process_chord_notes():
        if len(chord_notes) == 0:
            return 0

        onset_pair = copy.copy(chord_notes[0])

        onset_tick = onset_pair.score_tick
        if len(cleaned_asc_ticks) > 0:
            prev_onset_tick = cleaned_asc_ticks[cleaned_asc_num - 1]
            prev_onset_time = cleaned_asc_times[cleaned_asc_num - 1]
            min_time_shift = (onset_tick - prev_onset_tick) / onset_pair.ticks_per_quarter * min_beat_time
            if onset_tick - prev_onset_tick <= onset_pair.ticks_per_quarter:
                min_time_shift *= max_onset_delay
            max_time_shift = (onset_tick - prev_onset_tick) / onset_pair.ticks_per_quarter * max_beat_time
        else:
            prev_onset_time = min_time_shift = 0
            max_time_shift = float("Inf")

        chord_notes_cleaned, onset_pair.perf_time = get_mean_onset_time(chord_notes)

        if len(chord_notes_cleaned) == 0:
            for note in chord_notes:
                mismatched_ids.add(note.idx)
            return 0

        onset_time = onset_pair.perf_time

        # check potential breaks and jumps in alignment
        onset_time_shift = onset_time - prev_onset_time
        if (cleaned_asc_num > 0
                and (0 < onset_time_shift < min_time_shift or onset_time_shift > min(max_break, max_time_shift))):
            if shift_note_breaks:
                j, tempo_spt = cleaned_asc_num[0] - 1, None
                _prev_tick, _prev_time = cleaned_asc_ticks[j], cleaned_asc_times[j]
                while j > max(0, cleaned_asc_num[0] - 10) and tempo_spt is None:
                    tempo_spt = compute_local_tempo(
                        cleaned_asc_ticks[j], cleaned_asc_times[j],
                        candidate_ticks=cleaned_asc_ticks[max(0, j - 100):j],
                        candidate_times=cleaned_asc_times[max(0, j - 100):j],
                        tempo_time_window=tempo_time_window,
                        tempo_tick_window=tempo_tick_window,
                        min_window_onsets=min_window_onsets,
                        min_tempo=min_tempo,
                        max_tempo=max_tempo,
                        ticks_per_quarter=ticks_per_quarter
                    )

                    j -= 1

                tempo_spt = 1 / (2 * pos_pair.ticks_per_quarter) if tempo_spt is None else tempo_spt

                # projected time of the pair
                proj_time = _prev_time + tempo_spt * (onset_tick - _prev_tick)
                shift_time = proj_time - onset_time

                # shift current and all succeeding pairs in time
                offset = min(break_pos_pair.perf_time for break_pos_pair in chord_notes_cleaned)
                for j, break_pos_pair in enumerate(position_pairs[i_chord:]):
                    if break_pos_pair.perf_time < offset:
                        offset = break_pos_pair.perf_time
                    break_pos_pair.perf_time += shift_time

                onset_pair.perf_time += shift_time
                onset_time = onset_pair.perf_time

                # save shift to update alignment later
                shifts.append((position_pairs[i_chord].idx, offset - 1e-3, shift_time))
            elif leave_on_break:
                if verbose:
                    print(f"OnsetCleaner: found a break at ({prev_tick}, {prev_time}) -> ({tick}, {time}), leaving")
                # add all remaining pairs for removal
                for break_pos_pair in position_pairs[i:]:
                    mismatched_ids.add(break_pos_pair.idx)
                return 1

        tempo_spt2 = compute_local_tempo(
            onset_tick, onset_time,
            candidate_ticks=cleaned_asc_ticks[max(0, cleaned_asc_num[0] - 100):cleaned_asc_num[0]],
            candidate_times=cleaned_asc_times[max(0, cleaned_asc_num[0] - 100):cleaned_asc_num[0]],
            tempo_time_window=tempo_time_window,
            tempo_tick_window=tempo_tick_window,
            min_window_onsets=min_window_onsets,
            min_tempo=min_tempo,
            max_tempo=max_tempo,
            ticks_per_quarter=ticks_per_quarter,
        )

        # projected time of the pair
        proj_time = prev_onset_time + tempo_spt2 * (onset_tick - prev_tick) if tempo_spt2 is not None else None

        chord_notes_cleaned, onset_pair.perf_time = get_mean_onset_time(
            chord_notes_cleaned, prev_onset_time=prev_onset_time, proj_time=proj_time,
            min_time_shift=min_time_shift, max_time_shift=max_time_shift
        )

        if len(chord_notes_cleaned) == 0:
            for note in chord_notes:
                mismatched_ids.add(note.idx)
            return 0

        onset_time = onset_pair.perf_time
        onset_time_shift = onset_time - prev_onset_time

        _min_time_diff = min(min_time_diff, (onset_tick - prev_onset_tick) / ticks_per_quarter * 60 / max_tempo)

        if (len(cleaned_pairs) == 0
                or (min_time_shift < onset_time_shift < max_time_shift and abs(onset_time_shift) > _min_time_diff)):
            if cleaned_asc_num == 0 or onset_time > cleaned_asc_times[cleaned_asc_num - 1]:
                cleaned_asc_ticks[cleaned_asc_num] = onset_pair.score_tick
                cleaned_asc_times[cleaned_asc_num] = onset_pair.perf_time
                cleaned_asc_num[:] += 1

            cleaned_pairs.append(onset_pair)

            for note in chord_notes:
                if note not in chord_notes_cleaned:  # note is far from other notes in the chord
                    mismatched_ids.add(note.idx)
        else:  # onset is too close or too far from the previous onset
            for note in chord_notes:
                mismatched_ids.add(note.idx)

        return 0

    ticks_per_quarter = position_pairs[0].ticks_per_quarter

    tempo_tick_window = (
        ticks_per_quarter * tempo_quarter_window[0],
        ticks_per_quarter * tempo_quarter_window[1],
    )

    prev_tick = prev_pair_tick = min(map(lambda p: p.score_tick, position_pairs[:20]))
    prev_time = min(map(lambda p: p.perf_time, position_pairs[:20]))
    min_beat_time, max_beat_time = 60 / max_tempo, 60 / min_tempo

    i_chord = 0
    cleaned_pairs = []
    cleaned_asc_num = np.zeros(1).astype(int)
    cleaned_asc_ticks, cleaned_asc_times = np.zeros(len(position_pairs)), np.zeros(len(position_pairs))
    chord_notes, mismatched_ids, shifts = [], set(), []
    for i, pos_pair in enumerate(position_pairs):
        tick, time = pos_pair.score_tick, pos_pair.perf_time

        status = 0
        if tick == prev_pair_tick:
            chord_notes.append(pos_pair)
        elif tick > prev_pair_tick:
            old_time = cleaned_asc_times[-1] if len(cleaned_asc_times) > 0 else 0
            status = process_chord_notes()  # process collected notes
            new_time = cleaned_pairs[-1].perf_time if len(cleaned_pairs) > 0 else 0
            prev_pair_tick = tick
            if new_time > old_time:  # do not rely on delayed chords
                prev_tick, prev_time = cleaned_pairs[-1].score_tick, cleaned_pairs[-1].perf_time
            chord_notes = [pos_pair]
            i_chord = i
        else:
            mismatched_ids.add(pos_pair.idx)

        if leave_on_break and status == 1:
            break

    process_chord_notes()  # process last position pair notes

    return cleaned_pairs, mismatched_ids, shifts


def compute_onset_position_pairs(
        alignment: Alignment,
        score_midi: Score,
        perf_midi: Score,
        shift_note_breaks: bool = False,
        update_alignment_and_midi: bool = False,
        verbose: bool = False
):
    assert not shift_note_breaks or update_alignment_and_midi, \
        "Note breaks can be shifted only together with notes in Alignment and performance MIDI"

    position_pairs = alignment.build_position_pairs(score_midi)
    onset_pairs, mismatched_ids, shifts = compute_cleaned_onset_pairs(
        position_pairs, shift_note_breaks=shift_note_breaks, verbose=verbose
    )

    if update_alignment_and_midi:
        pair_to_perf, perf_to_pair = alignment.match_with_midi(perf_midi, is_score_midi=False)
        perf_notes = perf_midi.tracks[0].notes
        time_mapper = MIDITimeMapper(perf_midi) if isinstance(perf_midi, Tick) else None

        for idx in mismatched_ids:
            alignment.pairs[idx].perf_note = None

        ttype = "tick" if isinstance(perf_midi.ttype, Tick) else "second"
        all_shifted_indices = []
        for pos_idx, offset, time_shift in shifts:
            if time_shift < 0.:
                perf_midi = clean_controls_in_interval(perf_midi, start=offset + time_shift, end=offset)

            perf_note_ids = pair_to_perf[pos_idx:]
            perf_note_ids = perf_note_ids[perf_note_ids != -1]

            _, shifted_indices = shift_midi_events(
                perf_midi, time_shift=time_shift,
                offset=offset,
                note_indices=perf_note_ids,
                inplace=True, return_shifted_indices=True
            )
            perf_midi.markers.append(
                TextMeta(time=0, text=f"ShiftOnset_{-time_shift:.6f}_{offset + time_shift:.6f}", ttype=ttype)
            )

            all_shifted_indices.append(shifted_indices["note"][0][1])

        if all_shifted_indices:
            for idx in np.unique(np.concatenate(all_shifted_indices).astype(int)):
                pair_idx = perf_to_pair[idx]
                pair_note = alignment.pairs[pair_idx].perf_note
                if pair_idx != -1 and pair_note is not None:
                    note = perf_notes[idx]
                    pair_note.start = time_mapper.t2s(note.start) if time_mapper is not None else note.start
                    pair_note.end = time_mapper.t2s(note.end) if time_mapper is not None else note.end

        alignment.preprocess_pairs(sort=False, clean_duplicates=False)

    return onset_pairs, shifts
