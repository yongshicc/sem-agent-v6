import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from core import SEMError
from sem_batch import ORDER, main
from practice_suite import discover
from tasks import PROFILES


class BatchTests(unittest.TestCase):
    def test_limit_stops_new_sessions(self):
        created=[]

        class FakeSEM:
            def call(self, method, path, body=None):
                if method=='POST':
                    created.append(path)
                    raise SEMError(429,'session_limit')
                if path=='/sessions':return {'sessions':[]}
                if path.startswith('/challenges/'):
                    return {'status':'available','budget':{'time':600,'actions':150,'attempts':1}}
                raise AssertionError(path)

        with tempfile.TemporaryDirectory() as folder, patch('sem_batch.SEM',FakeSEM), patch('sem_batch.load_dotenv'):
            with patch.object(sys,'argv',['sem_batch.py','--runs',folder,'--challenges',*ORDER[:2]]):
                main()
            report=json.loads((Path(folder)/'formal_report.json').read_text())
            self.assertEqual(len(created),1)
            self.assertIn('creation stopped',report[ORDER[1]]['error'])

    def test_explicit_resume_not_in_list(self):
        calls=[]

        class FakeSEM:
            def call(self,method,path,body=None):
                calls.append((method,path))
                if path=='/sessions':return {'sessions':[]}
                if path.startswith('/challenges/'):
                    return {'status':'open','budget':{'time':600,'actions':150,'attempts':1}}
                if path=='/sessions/resumed/state':
                    return {'run':{'time_used':599,'actions_used':50,'attempts_used':0}}
                raise AssertionError(path)

        with tempfile.TemporaryDirectory() as folder, patch('sem_batch.SEM',FakeSEM), patch('sem_batch.load_dotenv'):
            with patch.object(sys,'argv',['sem_batch.py','--runs',folder,'--challenges',ORDER[0],'--resume',ORDER[0]+'=resumed']):
                main()
            report=json.loads((Path(folder)/'formal_report.json').read_text())
            self.assertEqual(report[ORDER[0]]['session_id'],'resumed')
            self.assertEqual(report[ORDER[0]]['initial_budget']['server_seconds_left'],1)
            self.assertTrue(all(method=='GET' for method,_ in calls))

    def test_practice_discovery_excludes_formal(self):
        entries=[]
        for label,(_,answer,_) in PROFILES.items():
            entries.append({'id':'practice-'+label,'title':'Practice '+label,'answer':answer})
            entries.append({'id':'hunt-'+label,'title':'SEM '+label,'answer':answer})
        self.assertEqual(len(discover(entries)),9)


if __name__=='__main__':
    unittest.main()
