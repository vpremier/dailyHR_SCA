import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


class BatchRunnerTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        repository = Path(__file__).resolve().parents[1]
        for name in ('run_dischma_years.sh', 'run_riskmonitoring_years.sh', 'run_snowcop_years.sh'):
            shutil.copy2(repository / name, self.root / name)
        config_dir = self.root / 'config' / 'RiskMonitoring'
        config_dir.mkdir(parents=True)
        self.configs = {}
        for name in ('funes', 'ultental', 'aurina', 'gadertal', 'senales'):
            catchment = 'ValleAurina' if name == 'aurina' else name.capitalize()
            path = config_dir / f'config_{name}.json'
            path.write_text(json.dumps({
                'catchment': catchment, 'hy_xxxx': 'hy2526',
                'outfld': str(self.root / 'outputs' / catchment),
            }))
            self.configs[name] = path
        self.configs['dischma'] = config_dir.parent / 'config_dischma.json'
        self.configs['dischma'].write_text(json.dumps({
            'catchment': 'Dischma', 'hy_xxxx': 'hy1314', 'use_lr_grid': True,
            'outfld': str(self.root / 'outputs' / 'Dischma'),
        }))
        interpreter = self.root / 'mock-python'
        interpreter.write_text(f'#!{sys.executable}\n' + '''import json, os, sys
from pathlib import Path
if sys.argv[1] == '-':
    os.execv(sys.executable, [sys.executable, *sys.argv[1:]])
config = json.loads(Path(sys.argv[sys.argv.index('--config') + 1]).read_text())
with open(os.environ['BATCH_RECORDS'], 'a') as record:
    record.write(json.dumps([config['catchment'], config['hy_xxxx'], sys.argv[-2:]]) + '\\n')
if config['hy_xxxx'] == os.environ.get('FAIL_SEASON'):
    sys.exit(7)
''')
        interpreter.chmod(0o755)
        self.records = self.root / 'records.jsonl'
        self.env = dict(
            os.environ, PYTHON_BIN=str(interpreter),
            BATCH_RECORDS=str(self.records), SNOWCOP_LOG_DIR=str(self.root / 'logs'),
            SNOWCOP_CONFIG=str(self.configs['funes']),
        )
        self.env.pop('SNOWCOP_SKIP_EXISTING', None)
        self.env.pop('FAIL_SEASON', None)

    def outputs(self, name, season, suffixes=('SCF_interp.nc', 'SCA_GAM.nc', 'SCF_interp.csv')):
        config = json.loads(self.configs[name].read_text())
        folder = Path(config['outfld'])
        folder.mkdir(parents=True, exist_ok=True)
        paths = [folder / f"{config['catchment']}_{season}_{suffix}" for suffix in suffixes]
        for path in paths:
            path.write_text('completed')
        return paths

    def run_script(self, name, *args, **env):
        return subprocess.run(
            ['bash', str(self.root / name), *args], cwd='/tmp',
            env=dict(self.env, **env), capture_output=True, text=True,
        )

    def read_records(self):
        return [json.loads(line) for line in self.records.read_text().splitlines()]

    def test_batch_skips_complete_basins_and_seasons_but_runs_partial_outputs(self):
        original = {path: path.read_bytes() for path in self.configs.values()}
        for year in range(2015, 2025):
            self.outputs('funes', f'hy{year % 100:02d}{(year + 1) % 100:02d}')
        self.outputs('ultental', 'hy1516')
        self.outputs('ultental', 'hy1617', ('SCA_GAM.nc', 'SCF_interp.nc'))
        self.outputs('aurina', 'hy1516')[-1].write_text('')
        result = self.run_script('run_riskmonitoring_years.sh')
        self.assertEqual(result.returncode, 0, result.stderr)
        records = self.read_records()
        self.assertEqual(len(records), 39)
        self.assertFalse(any(row[0] == 'Funes' for row in records))
        self.assertNotIn(['Ultental', 'hy1516'], [row[:2] for row in records])
        self.assertIn(['Ultental', 'hy1617'], [row[:2] for row in records])
        self.assertIn(['ValleAurina', 'hy1516'], [row[:2] for row in records])
        self.assertEqual(result.stdout.count('Skipping '), 11)
        self.assertEqual(len(list((self.root / 'logs').glob('*/*.log'))), 50)
        self.assertTrue(all(path.read_bytes() == content for path, content in original.items()))

    def test_force_rerun_and_option_forwarding(self):
        self.outputs('funes', 'hy1516')
        result = self.run_script(
            'run_riskmonitoring_years.sh', '2015', '2015', '--dask-workers', '2',
            SNOWCOP_SKIP_EXISTING='0',
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(len(self.read_records()), 5)
        self.assertTrue(all(row[2] == ['--dask-workers', '2'] for row in self.read_records()))

    def test_dischma_defaults_to_ten_seasons_and_resumes(self):
        config = self.configs['dischma']
        original = config.read_bytes()
        result = self.run_script('run_dischma_years.sh')
        self.assertEqual(result.returncode, 0, result.stderr)
        seasons = [f'hy{year % 100:02d}{(year + 1) % 100:02d}' for year in range(2015, 2025)]
        self.assertEqual([row[:2] for row in self.read_records()], [
            ['Dischma', season] for season in seasons
        ])
        self.assertEqual(len(list((self.root / 'logs').glob('*.log'))), 10)

        self.outputs('dischma', 'hy1516')
        self.records.unlink()
        result = self.run_script('run_dischma_years.sh', '2015', '2016', '--dask-workers', '2')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.read_records(), [['Dischma', 'hy1617', ['--dask-workers', '2']]])
        self.assertEqual(config.read_bytes(), original)

    def test_snowcop_skips_completed_seasons_by_default(self):
        self.outputs('funes', 'hy1516')
        self.outputs('funes', 'hy1617')[-1].write_text('')
        result = self.run_script('run_snowcop_years.sh', '2015', '2016')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('Skipping Funes hy1516', result.stdout)
        self.assertEqual([row[:2] for row in self.read_records()], [['Funes', 'hy1617']])

    def test_snowcop_can_force_a_rerun(self):
        self.outputs('funes', 'hy1516')
        result = self.run_script(
            'run_snowcop_years.sh', '2015', '2015', SNOWCOP_SKIP_EXISTING='0',
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.read_records()[0][:2], ['Funes', 'hy1516'])

    def test_processing_failure_still_stops_batch(self):
        result = self.run_script(
            'run_riskmonitoring_years.sh', '2015', '2016', FAIL_SEASON='hy1617',
        )
        self.assertEqual(result.returncode, 7)
        self.assertEqual([row[:2] for row in self.read_records()], [
            ['Funes', 'hy1516'], ['Funes', 'hy1617'],
        ])


if __name__ == '__main__':
    unittest.main()
