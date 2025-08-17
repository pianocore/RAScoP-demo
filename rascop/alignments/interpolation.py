from collections import defaultdict

import numpy as np
from symusic import Score, Note, TextMeta
from symusic.core import Tick

from .alignment import Alignment, AlignmentNote
from ..midi.timing import MIDITimeMapper
from ..midi.utils import shift_midi_events, sort_notes, cut_overlapping_notes
from ..utils import find_closest


def interpolate_missing_notes(
        score_midi: Score,
        perf_midi: Score,
        alignment: Alignment,
        reuse_new_notes: bool = False,
        save_markers: bool = True,
        min_inter_interval: tuple[float, float] = (0.5, 0.1),  # (tick, time)
        min_extra_interval: tuple[float, float] = (1, 0.5),
        local_window: tuple[int, int] = (-3, 3),
        min_local_pairs: int = 8,
        min_duration: float = 0.02,
        prefilter: bool = False,
        min_time_shift: float = 0.03  # for overlapping notes, used during `prefilter`
):
    # alignment.preprocess_pairs(sort=True, clean_duplicates=False)  # move outside

    pair_to_score, score_to_pair = alignment.match_with_midi(score_midi, is_score_midi=True)
    pair_to_perf, perf_to_pair = alignment.match_with_midi(perf_midi, is_score_midi=False)

    is_performed = np.array([pair.perf_note is not None for pair in alignment.pairs])
    is_performed *= pair_to_perf != -1  # why are they not the same in the first place though?
    if np.all(is_performed):
        return perf_midi, alignment, 0, 0

    performed_indices = np.where(is_performed)[0]
    is_performed_score = is_performed[score_to_pair]
    new_pair_to_perf = pair_to_perf.copy()

    score_notes = score_midi.tracks[0].notes
    score_note_soa = score_notes.numpy()
    score_ticks, score_pitches = score_note_soa["time"], score_note_soa["pitch"]
    score_durations = score_note_soa["duration"]
    performed_score_ticks = score_ticks[is_performed_score]
    closest_performed_ticks = performed_score_ticks[find_closest(performed_score_ticks, score_ticks)]
    score_end_tick = score_ticks.max()

    perf_notes = perf_midi.tracks[0].notes
    perf_note_soa = perf_notes.numpy()
    perf_pitches, perf_velocities = perf_note_soa["pitch"], perf_note_soa["velocity"]
    perf_note_soa_s = perf_midi.to("second").tracks[0].notes.numpy()
    perf_times, perf_time_durations = perf_note_soa_s["time"], perf_note_soa_s["duration"]

    pair_pitches = perf_pitches[pair_to_perf]

    ticks_per_quarter = score_midi.ticks_per_quarter
    time_mapper = MIDITimeMapper(perf_midi) if isinstance(perf_midi.ttype, Tick) else None
    ttype = "tick" if isinstance(perf_midi.ttype, Tick) else "second"

    # precompute score tick to indices mapping
    score_tick_to_indices = defaultdict(list)
    for idx, tick in enumerate(score_ticks):
        score_tick_to_indices[tick].append(idx)
    score_tick_to_indices = {tick: np.array(ids) for tick, ids in score_tick_to_indices.items()}

    pitch_indices = {}
    for pitch in np.unique(pair_pitches):
        pitch_indices[pitch] = np.where((pair_pitches == pitch) & is_performed)[0]

    new_notes, num_remove_notes, perf_shift = 0, 0, 0.
    for i, pair in enumerate(alignment.pairs):
        if pair.perf_note is not None:
            continue

        new_notes += 1

        pitch = pair.score_note.pitch
        score_note = score_notes[pair_to_score[i]]

        if prefilter and pitch not in pitch_indices:
            continue

        # find all performed notes in the same chord
        chord_ids = score_to_pair[score_tick_to_indices[score_note.start]]
        chord_ids = chord_ids[is_performed[chord_ids]]

        note_off, weights = None, None
        if len(chord_ids) > 0:
            # use average onset time
            note_on = perf_times[pair_to_perf[chord_ids]].mean()
        else:
            # find known left and right notes to interpolate position
            left = -1
            if performed_indices[0] < i:
                left = performed_indices[np.searchsorted(performed_indices, i, side="left") - 1]

            if left < 0:
                left = len(pair_to_perf)
                if performed_indices[-1] > i:
                    left = performed_indices[np.searchsorted(performed_indices, i, side="right")]

            tick_interval, time_interval = min_inter_interval if left < i else min_extra_interval
            tick_interval = tick_interval * ticks_per_quarter
            right = max(i + 1, left + 1)
            left_score_note = score_notes[pair_to_score[left]]
            while right < len(pair_to_perf) and (
                    not is_performed[right]
                    or alignment[left].perf_note.start > alignment[right].perf_note.start - time_interval
                    or left_score_note.start > score_notes[pair_to_score[right]].start - tick_interval
                    or left_score_note.start == score_notes[pair_to_score[right]].start
            ):
                right += 1

            if right == len(pair_to_perf):
                tick_interval, time_interval = min_extra_interval
                tick_interval = tick_interval * ticks_per_quarter
                left, right = left - 1, left
                right_score_note = score_notes[pair_to_score[right]]
                while left > 0 and (
                        not is_performed[left]
                        or alignment[left].perf_note.start > alignment[right].perf_note.start - time_interval
                        or score_notes[pair_to_score[left]].start > right_score_note.start - tick_interval
                        or score_notes[pair_to_score[left]].start == right_score_note.start
                ):
                    left -= 1

            left_tick, right_tick = score_notes[pair_to_score[left]].start, score_notes[pair_to_score[right]].start

            left_chord_ids = score_to_pair[score_tick_to_indices[left_tick]]
            left_chord_ids = left_chord_ids[is_performed[left_chord_ids]]

            right_chord_ids = score_to_pair[score_tick_to_indices[right_tick]]
            right_chord_ids = right_chord_ids[is_performed[right_chord_ids]]

            left_time = perf_times[pair_to_perf[left_chord_ids]].mean()
            right_time = perf_times[pair_to_perf[right_chord_ids]].mean()

            tick_shift, time_shift = right_tick - left_tick, right_time - left_time

            note_on = left_time + time_shift * (score_note.start - left_tick) / tick_shift

        if prefilter:
            # find the previous and next notes with the same pitch and check if the new note overlaps with it
            candidates = pitch_indices[pitch]

            def _remove_note(note_idx):
                perf_notes[pair_to_perf[note_idx]].time = -1
                alignment.pairs[note_idx].perf_note = None
                pair_to_perf[note_idx] = -1
                is_performed[note_idx] = False

            cur = i
            while True:
                prev_idx = -1
                if len(candidates) > 0 and candidates[0] < cur:
                    prev_idx = candidates[np.searchsorted(candidates, cur, side="left") - 1]

                if (prev_idx >= 0 and perf_notes[pair_to_perf[prev_idx]].pitch == pitch
                        and abs(note_on - perf_notes[pair_to_perf[prev_idx]].start) < min_time_shift):
                    _remove_note(prev_idx)
                    performed_indices = performed_indices[performed_indices != prev_idx]
                    num_remove_notes += 1
                    cur = prev_idx
                else:
                    break

            cur = i
            while True:
                next_idx = len(pair_to_perf)
                if len(candidates) > 0 and candidates[-1] > cur:
                    next_idx = candidates[np.searchsorted(candidates, cur, side="right")]

                if (next_idx < len(pair_to_perf) and perf_notes[pair_to_perf[next_idx]].pitch == pitch
                        and abs(perf_notes[pair_to_perf[next_idx]].start - note_on) < min_time_shift):
                    _remove_note(next_idx)
                    performed_indices = performed_indices[performed_indices != next_idx]
                    num_remove_notes += 1
                    cur = next_idx
                else:
                    break

            continue

        # collect performed notes in the local window to compute velocity and articulation
        local_ids = []
        closest_score_tick = closest_performed_ticks[pair_to_score[i]]
        extra_windows = abs(closest_score_tick - score_note.start) // ticks_per_quarter
        extra_windows = max(0, extra_windows - min(abs(local_window[0]), abs(local_window[1])))
        left_offset = (local_window[0] - extra_windows) * ticks_per_quarter
        right_offset = (local_window[1] + extra_windows) * ticks_per_quarter
        while len(local_ids) < min_local_pairs and (
                len(local_ids) == 0 or (left_offset >= 0 or right_offset <= score_end_tick)
        ):
            left_idx = np.searchsorted(score_ticks, score_note.start + left_offset, side="left")
            right_idx = np.searchsorted(score_ticks, score_note.start + right_offset, side="right")
            local_ids = np.arange(left_idx, right_idx)[is_performed_score[left_idx:right_idx]]

            left_offset -= ticks_per_quarter
            right_offset += ticks_per_quarter

        distances = np.abs(score_note.start - score_ticks[local_ids]) / ticks_per_quarter

        # duplicate (increase weight of) notes with the same pitch
        same_pitch = (score_pitches[local_ids] == pitch)
        local_same_pitch_ids = local_ids[same_pitch]
        if len(local_same_pitch_ids) > 0:
            distances = np.concatenate([distances, distances[same_pitch]])
            local_ids = np.concatenate([local_ids, local_same_pitch_ids])

        weights = 1 - distances / (distances.max() + 1)
        weights /= weights.sum()

        local_pair_ids = score_to_pair[local_ids]

        if note_on < 0.:  # slow but faster than to think
            # shift all notes
            perf_shift -= note_on
            shift_midi_events(perf_midi, time_shift=-note_on, inplace=True)
            alignment.shift_notes(time_shift=-note_on, score_notes=False)
            perf_times -= note_on
            if note_off is not None:
                note_off += -note_on
            note_on = 0.
            time_mapper = MIDITimeMapper(perf_midi) if isinstance(perf_midi.ttype, Tick) else None

        weights = 1 / len(local_ids) if weights is None else weights

        # use weighted velocity and articulation
        velocities = perf_velocities[pair_to_perf[local_pair_ids]]
        velocity = int((velocities * weights).sum())

        if note_off is None:
            articulations = perf_time_durations[pair_to_perf[local_pair_ids]] / score_durations[local_ids]

            # add more weight to the notes having a similar score duration
            duration_ratios = score_durations[local_ids] / score_note.duration
            duration_ratios[duration_ratios > 1] **= -1

            weights *= duration_ratios
            weights /= weights.sum()

            articulation = (articulations * weights).sum()

            note_off = note_on + articulation * score_note.duration

        note_off = float(max(note_off, note_on + min_duration))

        # map times to performance ticks
        if time_mapper is None:
            start, end = note_on, note_off
        else:
            start = time_mapper.s2t(note_on)
            end = max(start + 1, time_mapper.s2t(note_off))

        # add new note and update alignment pair
        perf_notes.append(
            Note(time=start, duration=end - start, pitch=pitch, velocity=velocity, ttype=ttype)
        )
        alignment.pairs[i].perf_note = AlignmentNote(
            idx=-1, pitch=pitch,
            start=max(0., round(note_on, 6)),
            end=max(0., round(note_off, 6)),
        )
        if reuse_new_notes:
            pair_to_perf[i] = len(perf_notes) - 1
            is_performed[i] = True

        new_pair_to_perf[i] = len(perf_notes) - 1

    if prefilter:
        if num_remove_notes > 0:
            perf_midi.tracks[0].notes = list(filter(lambda n: n.time != -1, perf_notes))
            alignment.preprocess_pairs(sort=True, clean_duplicates=False)
        return perf_midi, alignment, new_notes, num_remove_notes

    if new_notes == 0:
        return perf_midi, alignment, new_notes, num_remove_notes

    perf_notes, sort_ids = sort_notes(perf_notes, order="time")
    # min_shift = perf_midi.ticks_per_quarter if ttype == "tick" else min_time_shift
    perf_midi.tracks[0].notes = perf_notes = cut_overlapping_notes(perf_notes)  # , min_shift=min_shift)

    unsort_ids = np.argsort(sort_ids)
    for idx in np.arange(len(perf_notes)):
        note = perf_notes[unsort_ids[new_pair_to_perf[idx]]]
        alignment.pairs[idx].perf_note.start = time_mapper.t2s(note.start) if time_mapper is not None else note.start
        alignment.pairs[idx].perf_note.end = time_mapper.t2s(note.end) if time_mapper is not None else note.end

    alignment.preprocess_pairs(sort=True, clean_duplicates=False)

    if save_markers:
        markers = []
        for idx in np.argsort(sort_ids)[-new_notes:]:
            note = perf_notes[idx]
            start = time_mapper.t2s(note.start) if time_mapper is not None else note.start
            duration = time_mapper.t2s(note.end) - start if time_mapper is not None else note.duration
            markers.append(TextMeta(
                time=note.start,
                text=f"NoteI_{note.pitch}_{start:.6f}_{duration:.6f}",
                ttype=ttype
            ))

        perf_midi.markers.extend(markers)

    perf_midi.markers.insert(0, TextMeta(time=0, text=f"ShiftInterp_{perf_shift:.6f}", ttype=ttype))

    return perf_midi, alignment, new_notes, num_remove_notes
