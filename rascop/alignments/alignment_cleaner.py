from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from symusic import Score, TextMeta
from symusic.core import Tick

from .alignment import Alignment, AlignmentNote
from .holes import AlignmentHoleProcessor
from .interpolation import interpolate_missing_notes
from .onsets import compute_onset_position_pairs
from ..midi.preprocess import preprocess_midi
from ..midi.sync import sync_performance_midi
from ..midi.timing import MIDITimeMapper

TICKS_PER_QUARTER = 480


@dataclass
class AlignmentStages:
    aligner: float | None = None
    hole_pre: float | None = None
    onset_cleaner: float | None = None
    hole_post: float | None = None
    cleaner: float | None = None


@dataclass
class AlignmentMetrics:
    recall: AlignmentStages
    precision: AlignmentStages


class AlignmentCleaner:
    def __init__(
            self,
            score_midi: str | Score,
            perf_midi: str | Score,
            alignment: str | Alignment | None = None
    ):
        self.score_midi = preprocess_midi(
            Score(score_midi) if isinstance(score_midi, str) else score_midi,
            target_ticks_per_quarter=TICKS_PER_QUARTER
        )
        self.perf_midi = preprocess_midi(
            Score(perf_midi) if isinstance(perf_midi, str) else perf_midi,
            target_ticks_per_quarter=TICKS_PER_QUARTER
        )

        self.alignment = None
        if alignment is not None:
            self.alignment = Alignment(alignment) if not isinstance(alignment, Alignment) else alignment

        self.onset_pairs = None

    def check_alignment_notes(
            self,
            alignment: str | Alignment | None = None,
            partial_alignment: bool = False,
            match_alignment_midi_ids: bool = True,
            verbose: bool = False
    ):
        """ Preprocesses alignment by matching pair notes with MIDI notes and filling missing score notes."""

        alignment = alignment or self.alignment
        assert alignment is not None, "Alignment should be provided or be present inside Cleaner"
        alignment = Alignment(alignment) if not isinstance(alignment, Alignment) else alignment

        score_midi, perf_midi = self.score_midi, self.perf_midi

        if match_alignment_midi_ids:
            alignment.update_pair_note_ids(midi=self.score_midi, is_score_midi=True)
            alignment.update_pair_note_ids(midi=self.perf_midi, is_score_midi=False)

        alignment.compare_notes_with_midi(
            score_midi=score_midi, perf_midi=perf_midi,
            clean_unmatched=True, fill_note_attributes=True
        )
        if verbose:
            print(f"  CoN -> pairs={len(alignment)}, full_pairs={alignment.num_full_pairs}")

        if partial_alignment:
            alignment.fill_missing_score_notes(
                score_midi,
                start_idx=alignment.start_index,
                end_idx=alignment.end_index
            )
        else:
            alignment.fill_missing_score_notes(score_midi)
        if verbose:
            print(f"  FMP -> pairs={len(alignment)}, full_pairs={alignment.num_full_pairs}")

        return alignment

    @staticmethod
    def empty_metrics_dict() -> AlignmentMetrics:
        return AlignmentMetrics(recall=AlignmentStages(), precision=AlignmentStages())

    @staticmethod
    def compute_metrics(num_matched_notes: int, num_score_notes: int, num_perf_notes: int) -> tuple[float, float]:
        alignment_recall = num_matched_notes / num_score_notes
        alignment_precision = num_matched_notes / num_perf_notes if num_perf_notes > 0 else 0.

        return alignment_recall, alignment_precision

    def clean_alignment(
            self,
            alignment: str | Alignment | None = None,
            partial_alignment: bool = False,
            check_notes: bool = True,
            clean_deviating_onsets: bool = True,
            clean_score_midi: bool = False,
            clean_performance_midi: bool = True,
            match_alignment_midi_ids: bool = True,
            process_score_holes: bool = False,
            process_performance_holes: bool = False,
            interpolate_performance_notes: bool = False,
            shift_performance_to_zero_onset: bool = False,
            synchronize_performance_midi: bool = False,
            min_recall: float = 0.8,
            num_runs: int = 1,
            verbose: bool = False
    ) -> tuple[Alignment, AlignmentMetrics]:
        """ Cleans alignment and performance MIDI from noisy notes, computes onset position pairs. """
        alignment = alignment or self.alignment
        assert alignment is not None, "Alignment should be provided or be present inside Cleaner"
        alignment = Alignment(alignment) if not isinstance(alignment, Alignment) else alignment

        self.perf_midi = self.perf_midi.to("second")
        alignment.preprocess_pairs(sort=True, score_first=True, clean_duplicates=False)

        score_midi, perf_midi = self.score_midi, self.perf_midi
        num_score_notes_all = score_midi.note_num()
        num_score_notes = alignment.end_index - alignment.start_index + 1 if partial_alignment else num_score_notes_all
        num_perf_notes = perf_midi.note_num()
        num_full_pairs = alignment.num_full_pairs

        metrics = self.empty_metrics_dict()
        metrics.recall.aligner, metrics.precision.aligner = self.compute_metrics(
            num_matched_notes=num_full_pairs, num_score_notes=num_score_notes, num_perf_notes=num_perf_notes
        )

        if verbose:
            print(f"alignment:\n"
                  f"  INIT   pairs={len(alignment)}, full_pairs={num_full_pairs},"
                  f" score={num_score_notes} ({num_score_notes_all}),"
                  f" (m:{metrics.recall.aligner:.3f}, {metrics.precision.aligner:.3f})")

        def _halt_computation(recall, precision):
            if (
                    recall == 0. or recall < min_recall
                    or self.perf_midi.note_num() < 2 or self.alignment.num_full_pairs == 0
            ):
                if verbose:
                    print(f"  Alignment match ratio is less than {min_recall} or equal to 0., halting computation")
                self.perf_midi = self.perf_midi.to("tick")
                metrics.recall.cleaner, metrics.precision.cleaner = recall, precision
                return True
            return False

        if _halt_computation(metrics.recall.aligner, metrics.precision.aligner):
            return alignment, metrics

        if check_notes:
            alignment = self.check_alignment_notes(
                alignment,
                partial_alignment=partial_alignment,
                match_alignment_midi_ids=match_alignment_midi_ids,
                verbose=verbose
            )
            if partial_alignment:
                num_score_notes = alignment.end_index - alignment.start_index + 1

        for run in range(num_runs):
            if verbose and num_runs > 1:
                print(f" RUN-{run + 1}")
            if process_score_holes or process_performance_holes:
                num_perf_notes_0 = perf_midi.note_num()
                hole_processor = AlignmentHoleProcessor(
                    score_midi=self.score_midi,
                    perf_midi=self.perf_midi,
                    alignment=alignment
                )
                hole_beat_ticks, hole_times, _, hole_time_shifts = hole_processor(
                    detect_score_holes=process_score_holes,
                    detect_performance_holes=process_performance_holes,
                    tune_hole_time_lengths=False, delete_notes_in_holes=True
                )
                num_perf_notes = perf_midi.note_num()
                num_full_pairs = alignment.num_full_pairs
                if run == 0:
                    metrics.recall.hole_pre, metrics.precision.hole_pre = self.compute_metrics(
                        num_matched_notes=num_full_pairs, num_score_notes=num_score_notes, num_perf_notes=num_perf_notes
                    )
                if verbose:
                    print(f"  HP0 -> perf={num_perf_notes_0} -> perf={num_perf_notes}"
                          f" ({num_full_pairs / num_score_notes:.3f}), full_pairs={num_full_pairs},"
                          f" (m:{metrics.recall.hole_pre:.3f}, {metrics.precision.hole_pre:.3f})")
                    if len(hole_beat_ticks) > 0:
                        _data = list(zip(hole_beat_ticks.tolist(), hole_times.tolist(), hole_time_shifts.tolist()))
                        print(" " * 9 + f"holes: {_data}")

                alignment.delete_empty_pairs(no_score_note=clean_performance_midi, no_perf_note=clean_score_midi)
                if verbose:
                    print(f"  DE0 -> pairs={len(alignment)}, full_pairs={alignment.num_full_pairs}")

                if _halt_computation(metrics.recall.hole_pre, metrics.precision.hole_pre):
                    return alignment, metrics

            if clean_deviating_onsets:
                self.onset_pairs, shifts = compute_onset_position_pairs(
                    alignment, score_midi, perf_midi,
                    update_alignment_and_midi=True, shift_note_breaks=True, verbose=verbose
                )
                num_full_pairs = alignment.num_full_pairs
                if run == 0:
                    metrics.recall.onset_cleaner, metrics.precision.onset_cleaner = self.compute_metrics(
                        num_matched_notes=num_full_pairs, num_score_notes=num_score_notes, num_perf_notes=num_perf_notes
                    )
                if verbose:
                    print(f"  OnP -> pairs={len(alignment)}, full_pairs={num_full_pairs},"
                          f" (m:{metrics.recall.onset_cleaner:.3f}, {metrics.precision.onset_cleaner:.3f})"
                          f" onset_pairs={len(self.onset_pairs)}")
                    if len(shifts) > 0:
                        print(" " * 9 + f"shifts: {shifts}")

            if process_score_holes or process_performance_holes or clean_deviating_onsets:
                alignment = self.check_alignment_notes(
                    alignment,
                    partial_alignment=partial_alignment,
                    match_alignment_midi_ids=match_alignment_midi_ids,
                    verbose=verbose
                )

            if clean_deviating_onsets:
                if _halt_computation(metrics.recall.onset_cleaner, metrics.precision.onset_cleaner):
                    return alignment, metrics

            if clean_score_midi:
                num_score_notes_0 = score_midi.note_num()
                alignment.clean_midi(score_midi, is_score_midi=True)
                num_score_notes_1 = score_midi.note_num()
                if verbose:
                    print(f"  CS1 -> score={num_score_notes_0} -> score={num_score_notes_1}")
                self.score_midi = preprocess_midi(score_midi, sort_events=False)

            if clean_performance_midi:
                num_perf_notes_0 = perf_midi.note_num()
                alignment.clean_midi(perf_midi, is_score_midi=False)
                num_perf_notes = perf_midi.note_num()
                if verbose:
                    print(f"  CP1 -> perf={num_perf_notes_0} -> perf={num_perf_notes} "
                          f"({num_perf_notes / num_score_notes:.3f})")
                self.perf_midi = preprocess_midi(perf_midi, sort_events=False)

            alignment.delete_empty_pairs(no_score_note=clean_performance_midi, no_perf_note=clean_score_midi)
            if verbose:
                print(f"  DE1 -> pairs={len(alignment)}, full_pairs={alignment.num_full_pairs}")

            if process_score_holes:
                num_perf_notes_0 = perf_midi.note_num()
                hole_processor = AlignmentHoleProcessor(
                    score_midi=self.score_midi,
                    perf_midi=self.perf_midi,
                    alignment=alignment
                )
                hole_beat_ticks, hole_times, _, hole_time_shifts = hole_processor(
                    tune_hole_time_lengths=False, delete_notes_in_holes=True
                )
                num_perf_notes = perf_midi.note_num()
                metrics.recall.hole_post, metrics.precision.hole_post = self.compute_metrics(
                    num_matched_notes=num_perf_notes, num_score_notes=num_score_notes, num_perf_notes=num_perf_notes
                )
                if verbose:
                    print(f"  HP1 -> perf={num_perf_notes_0} -> perf={num_perf_notes}"
                          f" ({num_perf_notes / num_score_notes:.3f}), full_pairs={alignment.num_full_pairs},"
                          f" (m:{metrics.recall.hole_post:.3f}, {metrics.precision.hole_post:.3f})")
                    if len(hole_beat_ticks) > 0:
                        _data = list(zip(hole_beat_ticks.tolist(), hole_times.tolist(), hole_time_shifts.tolist()))
                        print(" " * 9 + f"holes: {_data}")

            num_perf_notes = perf_midi.note_num()
            if run == 0:
                metrics.recall.cleaner, metrics.precision.cleaner = self.compute_metrics(
                    num_matched_notes=num_perf_notes, num_score_notes=num_score_notes, num_perf_notes=num_perf_notes
                )

            if _halt_computation(metrics.recall.cleaner, metrics.precision.cleaner):
                return alignment, metrics

            if interpolate_performance_notes:
                num_perf_notes_0 = perf_midi.note_num()
                self.interpolate_performance_notes(prefilter=True, verbose=verbose)
                num_perf_notes = perf_midi.note_num()
                if verbose:
                    print(f"  InN -> perf={num_perf_notes_0} -> perf={num_perf_notes},"
                          f" full_pairs={alignment.num_full_pairs},"
                          f" (m:{metrics.recall.cleaner:.3f}, {metrics.precision.cleaner:.3f}),"
                          f" onset_pairs={len(self.onset_pairs)}")

        if shift_performance_to_zero_onset or synchronize_performance_midi:
            self.sync_midi(
                bar_sync=shift_performance_to_zero_onset and not synchronize_performance_midi,
                sync_to_score_grid=synchronize_performance_midi,
                verbose=verbose
            )
        else:
            self.perf_midi = self.perf_midi.to("tick")

        # sort after quantization to ticks
        self.score_midi = preprocess_midi(self.score_midi, sort_events=True, clean_duplicates=False)
        self.perf_midi = preprocess_midi(self.perf_midi, sort_events=True, clean_duplicates=False)

        if match_alignment_midi_ids:
            self.alignment.update_pair_note_ids(midi=self.score_midi, is_score_midi=True)
            self.alignment.update_pair_note_ids(midi=self.perf_midi, is_score_midi=False)

        return alignment, metrics

    def interpolate_performance_notes(
            self,
            alignment: Alignment | None = None,
            prefilter: bool = False,
            prefilter_max_steps: int = 5,
            verbose: bool = False
    ):
        alignment = alignment or self.alignment
        assert alignment is not None, "Alignment should be provided or be present inside Cleaner"
        alignment = Alignment(alignment) if not isinstance(alignment, Alignment) else alignment

        alignment.preprocess_pairs(sort=True, clean_duplicates=False)

        if prefilter:
            for _ in range(prefilter_max_steps):
                num_perf_notes_0 = self.perf_midi.note_num()
                _, alignment, new_notes, num_remove_notes = interpolate_missing_notes(
                    score_midi=self.score_midi,
                    perf_midi=self.perf_midi,
                    alignment=alignment,
                    prefilter=True
                )
                num_perf_notes = self.perf_midi.note_num()

                if verbose:
                    print(f"  InN:Pre -> perf={num_perf_notes_0} -> perf={num_perf_notes},"
                          f" full_pairs={alignment.num_full_pairs}, "
                          f" onset_pairs={len(self.onset_pairs or [])}")

                if num_remove_notes > 0:
                    alignment = self.check_alignment_notes(
                        alignment,
                        partial_alignment=False,
                        match_alignment_midi_ids=True,
                        verbose=verbose
                    )
                else:
                    break

        _, _, new_notes, num_remove_notes = interpolate_missing_notes(
            score_midi=self.score_midi,
            perf_midi=self.perf_midi,
            alignment=alignment,
            save_markers=True
        )

        if new_notes > 0:
            # update onset pairs
            self.onset_pairs, _ = compute_onset_position_pairs(
                alignment, self.score_midi, self.perf_midi,
                update_alignment_and_midi=False, verbose=False
            )

    def sync_midi(
            self,
            alignment: Alignment | None = None,
            ticks_per_quarter: int = 480,
            sync_to_score_grid: bool = False,
            bar_sync: bool = True,
            inplace: bool = True,
            save_path: str | None = None,
            verbose: bool = False
    ):
        """
        Synchronizes performance MIDI with score MIDI through the alignment.

        Also adds silent (unperformed) performance notes as special markers.
        """
        alignment = alignment or self.alignment
        assert alignment is not None, "Alignment should be provided or be present inside Cleaner"
        alignment = Alignment(alignment) if not isinstance(alignment, Alignment) else alignment

        if self.onset_pairs is None:
            self.onset_pairs, _ = compute_onset_position_pairs(
                alignment, self.score_midi, self.perf_midi,
                update_alignment_and_midi=False, verbose=False
            )

        onset_pairs = np.array([(p.score_tick, p.perf_time) for p in self.onset_pairs])
        pair_to_perf, _ = alignment.match_with_midi(self.perf_midi, is_score_midi=False)

        midi = sync_performance_midi(
            score_midi=self.score_midi,
            perf_midi=self.perf_midi,
            onset_pairs=onset_pairs,
            ticks_per_quarter=ticks_per_quarter,
            sync_to_score_grid=sync_to_score_grid,
            bar_sync=bar_sync,
            inplace=inplace,
            verbose=verbose
        )

        if inplace:
            self.perf_midi = midi

            time_mapper = MIDITimeMapper(midi)
            perf_notes = midi.tracks[0].notes

            for idx in pair_to_perf:
                if idx == -1 or alignment.pairs[idx].perf_note is None:
                    continue
                note = perf_notes[pair_to_perf[idx]]
                alignment.pairs[idx].perf_note.start = time_mapper.t2s(note.start)
                alignment.pairs[idx].perf_note.end = time_mapper.t2s(note.end)

            alignment.preprocess_pairs(sort=True, clean_duplicates=False)

            self.process_silent_notes(alignment=alignment)

        if save_path is not None:
            midi.dump_midi(save_path)

        return midi

    def process_silent_notes(
            self,
            alignment: Alignment | None = None,
    ):
        """
        Add silent (unperformed) performance notes as special markers
        and shift performance notes in the alignment after synchronization.
        """
        alignment = alignment or self.alignment
        assert alignment is not None, "Alignment should be provided or be present inside Cleaner"
        alignment = Alignment(alignment) if not isinstance(alignment, Alignment) else alignment

        ttype = "tick" if isinstance(self.perf_midi.ttype, Tick) else "second"
        time_mapper = MIDITimeMapper(self.perf_midi)
        perf_score_tick_ratio = self.perf_midi.ticks_per_quarter / self.score_midi.ticks_per_quarter

        # insert missing performance notes into alignment
        pair_to_score, _ = alignment.match_with_midi(self.score_midi)
        note_soa = self.score_midi.tracks[0].notes.numpy()
        score_start_ticks = (note_soa["time"][pair_to_score] * perf_score_tick_ratio).astype(int)
        score_end_ticks = (score_start_ticks + note_soa["duration"][pair_to_score] * perf_score_tick_ratio).astype(int)
        for i, pair in enumerate(alignment.pairs):
            if pair.perf_note is None:
                pitch = pair.score_note.pitch
                start, end = map(
                    lambda t: float(round(time_mapper.t2s(t), 6)),
                    (score_start_ticks[i], score_end_ticks[i])
                )
                self.perf_midi.markers.append(
                    TextMeta(
                        time=int(start) if ttype == "tick" else start,
                        text=f"NoteS_{pitch}_{start:.6f}_{end - start:.6f}", ttype=ttype)
                )

                alignment.pairs[i].perf_note = AlignmentNote(
                    idx=-1, pitch=pitch,
                    start=start, end=end
                )

        alignment.preprocess_pairs(sort=False, clean_duplicates=False)
