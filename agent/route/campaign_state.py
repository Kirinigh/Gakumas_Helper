"""One active Produce report across opening, non-battle actions and exam returns.

The record is the existing result-*.json document. Views and strategy consumers
share the same object. Saving a checkpoint never synthesizes an input receipt.
"""

from . import ownership


class CampaignState:
    def __init__(self, runtime, report, *, context, log, hif, arena):
        self.report = report
        self.path = runtime / f"result-{report['run_id']}.json"
        self.context = context
        self.log = log
        self.hif = hif
        self.arena = arena
        self._on_exam_result = None

    def persist(self):
        ownership.write_hif_record(self.path, self.report)

    def begin(self, *, on_exam_result=None):
        # Only the owning entry creates a file, once the previous save and
        # its inherited strategy have been resolved. Preview never reaches here.
        self._on_exam_result = on_exam_result
        ownership.write_hif_record(self.path, self.report, create=True)

    def receipts(self, device):
        from .cultivation_dispatch import RouteReceipts

        return RouteReceipts(device, self.report, self.persist)

    def accept_opening(self, starts, *, costs, formation, inherited_starts):
        report = self.report
        report['starts'] = starts
        plan = report.get('formation_plan') or {}
        selected = plan.get('main_attr') or report.get('main_attr') or formation.get('main_attr')
        source = 'formation_plan' if plan else report.get('main_attr_source', 'settings')
        if selected in ('Vo', 'Da', 'Vi'):
            for segment, receipt in starts.items():
                if (segment in costs and receipt is not inherited_starts.get(segment) and receipt.get('sdk_success') is True
                        and 'main_attr' not in receipt
                        and type(receipt.get('job_id')) is int and receipt['job_id'] > 0):
                    receipt.update(main_attr=selected, main_attr_source=source)
        self.persist()

    def observe(self, data):
        report = self.report
        if data['event'] in ('hif_rental_view', 'hif_memory_view') or (
                data['event'] == 'hif_preselect' and data.get('page') in ('step2', 'step3')):
            # Calibration logs the first white point. Formation selection may
            # happen minutes later. Record its own exposure, never the pixels.
            from .hif_hdr import DisplayController

            controller = self.context.tasker.controller
            if isinstance(controller, DisplayController) and controller.latest is not None:
                data = dict(data, capture_white=controller.latest.white, capture_number=controller.counter)
        if data['event'] == 'hiro_exam_deck':
            # Count the rows actually written before admission, independently
            # of the sequence IDs for frames and nested observations.
            data = dict(data, through_event=sum(row['segment'] == data['segment'] for row in report['events']))
            if self.arena and data['label'] == 'qualify-3' and data['segment'] == 'qualify':
                report['arena_training']['last_exam_deck'] = data['cards']
                self.persist()
        self.log(data)
        if data['event'] == 'hif_window_capture':
            report['window_capture'] = data
        elif data['event'] == 'hif_preselect':
            report.setdefault('selection', []).append(data)
        elif data['event'] == 'hif_preselect_view':
            history = report.setdefault('selection_views', [])
            history.append(data)
            del history[:-32]
        elif data['event'] == 'hif_rental':
            report.setdefault('rental_events', []).append(data)
            if data['state'] in ('verified', 'observed'):
                report['rental'] = {k: data[k] for k in ('mode', 'support_id', 'level', 'breaks')}
        elif data['event'] == 'hif_rental_view':
            history = report.setdefault('rental_views', [])
            history.append(data)
            del history[:-48]
        elif data['event'] == 'hif_memory_view':
            history = report.setdefault('memory_views', [])
            history.append(data)
            del history[:-48]
        if data['event'] == 'hiro_live_performance_action':
            report.setdefault('live_performance_actions', []).append(data['action'])
        if data['event'] in ('cultivation_exam_result', 'finals_round_result',
                             'hiro_hif_selected_qualifier_memory', 'hiro_exam_deck', 'hiro_formal_hif_attempt',
                             'exam_retry'):
            report['exams'].append(data)
        elif data['event'] == 'hiro_hif_resume_segment':
            report['resume_segment'] = data['segment']
            self.persist()
        elif data['event'] == 'hiro_hif_finals_skipped':
            report['finals_skipped'] = data['reason']
        elif self.hif and data['event'] == 'exam_failed':
            report['defeat'] = {'exam': data.get('exam')}
            self.persist()
        elif data['event'] == 'hiro_hif_segment_stopped':
            report['reason'] = data['reason']
        elif data['event'] == 'hiro_cultivation_events':
            report['events'].append(data)
        elif data['event'] in ('hiro_maa_input', 'idol_road_maa_input'):
            report['inputs'].append(data)
        if data['event'] == 'hiro_hif_selected_qualifier_memory':
            # Keep the observation in exams, without manufacturing a future selection target.
            self.persist()
        if self._on_exam_result is not None and data['event'] == 'cultivation_exam_result':
            self._on_exam_result(data)
