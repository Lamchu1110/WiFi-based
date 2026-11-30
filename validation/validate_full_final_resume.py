"""Retain a synthetic final-stage interruption/resume suite for audit."""
from pathlib import Path
from datetime import datetime
import json
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from test_full_proposal import fixture
from run_full_proposal import main

if __name__=='__main__':
    root=ROOT/'validation'/('full_final_resume_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    root.mkdir();data=root/'fixture';data.mkdir();fixture(data)
    args=['--dataset-root',str(data),'--mode','train','--stage','final','--epochs','2',
          '--seeds','0','--window','4','--batch-size','2','--eval-batch-size','2',
          '--warmup-epochs','1','--device','cpu','--cache','mmap','--cache-dir',str(root/'cache'),
          '--output',str(root/'runs'),'--max-steps','1']
    assert main(args)==0
    suite=next((root/'runs').iterdir())
    assert json.loads((suite/'status.json').read_text())['status']=='interrupted'
    assert main(['--resume-suite',str(suite)])==0
    result=json.loads((suite/'comparison.json').read_text())
    assert result['status']=='complete' and len(result['rows'])==2
    assert all(r['selected_epoch']==2 and r['evaluation_split']=='test' for r in result['rows'])
    assert len(list(suite.rglob('test_metrics.json')))==2
    assert not list(suite.rglob('validation_metrics.json'))
    (root/'result.json').write_text(json.dumps({'status':'PASS','type':'synthetic final/resume smoke',
        'suite':str(suite),'real_accuracy_evaluated':False},indent=2),encoding='utf-8')
    print('FINAL/RESUME PASS',root)
