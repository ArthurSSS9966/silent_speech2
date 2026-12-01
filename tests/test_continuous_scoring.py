"""Gate failures must remain failures even when browser execution completed."""

import json
import copy
from pathlib import Path
import tempfile
import unittest

from scripts.score_continuous_e2e import summarize


class ContinuousScoringTests(unittest.TestCase):
    def fixture(self, root: Path) -> None:
        (root/'observations').mkdir()
        protocol = {'duration_seconds':.1, 'partial_p95_seconds':.5, 'final_p95_seconds':1.5,
                    'audio_output_p95_seconds':2.5, 'producer_lateness_seconds':.25,
                    'max_pending_packets':8, 'max_playback_queue':8}
        manifest = {'protocol':protocol, 'protected':{},
                    'records':[{'id':'dev-only','raw_samples':8,'expected_text':'WORD'}]}
        final = {'type':'final','text':'WORD','session':'s','phrase_id':0,'received_ms':40}
        audio = {'type':'audio','session':'s','phrase_id':0,'received_ms':60}
        painted = {**final,'visible_ms':50,'text_matches_dom':True,'in_viewport':True,'visibility':'visible'}
        observation = {'errors':[], 'events':[final,audio], 'text_paints':[
            {**painted,'type':'partial','buffered_samples':8,'visible_ms':30}, painted],
            'playbacks':[{'session':'s','phrase_id':0,'output_estimate_ms':100,'ended':True,
                'current_time':1,'muted':False,'volume':1,'context_state':'running','first_pcm_frame':1}],
            'packets':[{'start':0,'count':8,'seq':0,'sent_ms':7,'source_end_ms':7}],
            'acks':[{'command':'samples','seq':0},{'command':'finalize','seq':0}],
            'started_ms':0,'logical_endpoint_ms':7,'raw_samples':8,'server_start_sample':0,
            'recording_index':0,'session':'s'}
        run = {'complete':True,'errors':[],'records':1,'saved':1,'started_ms':0,
               'input_finished_ms':1000,'finished_ms':1100,'pending_commands':0,
               'gauges':[{'pending_packets':1,'playback_queue':0,'visibility':'visible'}]}
        for path,value in [('manifest.json',manifest),('run.json',run),('observations/0000.json',observation)]:
            (root/path).write_text(json.dumps(value))

    def test_valid_measurements_pass(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); self.fixture(root)
            self.assertTrue(summarize(root)['passed'])

    def test_missing_ack_wrong_text_and_duplicate_audio_fail(self) -> None:
        for kind in ['ack','text','audio']:
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as directory:
                root=Path(directory); self.fixture(root)
                path=root/'observations/0000.json'; obs=json.loads(path.read_text())
                if kind=='ack': obs['acks']=obs['acks'][1:]
                if kind=='text': obs['text_paints'][1]['text']='WRONG'
                if kind=='audio': obs['events'].append(obs['events'][1])
                path.write_text(json.dumps(obs))
                self.assertFalse(summarize(root)['passed'])

    def test_short_duration_and_hidden_page_fail(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); self.fixture(root)
            path=root/'run.json'; run=json.loads(path.read_text())
            run['input_finished_ms']=1; run['gauges'][0]['visibility']='hidden'
            path.write_text(json.dumps(run))
            result=summarize(root)
            self.assertFalse(result['gates']['duration'])
            self.assertFalse(result['gates']['page_visible'])

    def test_only_newer_final_can_authorize_interruption(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); self.fixture(root)
            manifest=json.loads((root/'manifest.json').read_text())
            manifest['protocol']['speech_policy']='latest'
            (root/'manifest.json').write_text(json.dumps(manifest))
            path=root/'observations/0000.json'; first=json.loads(path.read_text())
            second=copy.deepcopy(first)
            second.update(started_ms=200,logical_endpoint_ms=207,server_start_sample=8)
            for event in second['events']+second['text_paints']:
                event['phrase_id']=1; event['received_ms']+=200
                if 'visible_ms' in event: event['visible_ms']+=200
            second['playbacks'][0].update(phrase_id=1,output_estimate_ms=300)
            second['packets'][0].update(seq=1,sent_ms=207,source_end_ms=207)
            for ack in second['acks']: ack['seq']=1
            first['playbacks'][0].update(ended=False,current_time=.14,interrupted_ms=240.4,
                interruption={'reason':'superseded','next_session':'s','next_phrase_id':1})
            path.write_text(json.dumps(first))
            (root/'observations/0001.json').write_text(json.dumps(second))
            run=json.loads((root/'run.json').read_text());run.update(records=2,saved=2)
            (root/'run.json').write_text(json.dumps(run))
            result=summarize(root)
            self.assertTrue(result['passed'])
            self.assertEqual(result['interrupted_playbacks'],1)
            first['playbacks'][0]['interruption']['reason']='cancelled'
            path.write_text(json.dumps(first))
            self.assertFalse(summarize(root)['gates']['authorized_interruptions'])


if __name__ == '__main__':
    unittest.main()
