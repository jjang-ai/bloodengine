"""Deterministic opt-in physical-test harness contract checks; no model or GPU required."""
import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch, Mock

import vulkan_gguf_qwen2_q4km_cli as cli
import vulkan_gguf_qwen2_q4km_live as live
import vulkan_gguf_qwen2_q4km_contract as contract

BANNER = 'BloodEngine Vulkan: qwen2, GGUF Q4_K_M (affine repack) on AMD Radeon RX 6950 XT (RADV NAVI21), context 1024, FP32 chat memory, 0.77 GiB in device memory\n'
SOFTWARE_WARNING = 'BloodEngine Vulkan: warning: no graphics card found, so this runs on the processor (SwiftShader Device) and is very slow\n'
TOKENS = list(range(16))


class HarnessContract(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.model = self.root / 'model.gguf'
        self.model.write_bytes(b'test')
        self.lib = self.root / 'libbloodengine_vulkan.so'
        self.lib.write_bytes(b'not an actual library')
        self.ref = self.root / 'reference.json'
        self.ref.write_text(json.dumps([{'ids': live.DECODE_PROMPT, 'reference': {'tokens': TOKENS}}]))
        self.args = ['test', '--model', str(self.model), '--library', str(self.lib), '--reference', str(self.ref), '--variant', '0.5b']

    def cli_run(self, warning='', preflight=True):
        calls = []
        def run(cmd, **kwargs):
            calls.append((cmd, kwargs['env']))
            return subprocess.CompletedProcess(cmd, 0, 'TOKENS='+','.join(map(str,TOKENS))+'\n', BANNER+warning)
        with contextlib.ExitStack() as s:
            s.enter_context(patch.object(sys,'argv',self.args+['--cli', str(self.root/'bloodengine')]))
            digest=s.enter_context(patch.object(cli.hashlib,'file_digest'))
            digest.return_value.hexdigest.return_value=live.SHA256['0.5b']
            if preflight:s.enter_context(patch.object(cli,'validate_library',return_value=self.lib,create=True))
            s.enter_context(patch.object(cli.subprocess,'run',side_effect=run))
            s.enter_context(contextlib.redirect_stdout(io.StringIO()))
            cli.main()
        return calls

    def test_cli_rejects_swiftshader_warning(self):
        with self.assertRaisesRegex(RuntimeError,'actual GPU'):
            self.cli_run(SOFTWARE_WARNING)

    def test_cli_pins_candidate_over_inherited_environment(self):
        with patch.dict(os.environ,{'BLOODENGINE_ENGINE_LIB':'other-vulkan.so','BLOODENGINE_VULKAN_LIB':'third-vulkan.so'}):
            calls=self.cli_run()
        for cmd,env in calls:
            self.assertEqual(env['BLOODENGINE_ENGINE_LIB'],str(self.lib))
            self.assertEqual(env['BLOODENGINE_VULKAN_LIB'],str(self.lib))
            if 'run' in cmd:self.assertEqual(cmd[cmd.index('--engine-lib')+1],str(self.lib))

    def test_cli_missing_candidate_fails_before_running(self):
        self.lib.unlink()
        with self.assertRaisesRegex(RuntimeError,'candidate library.*not a file'):
            self.cli_run(preflight=False)

    def test_cli_invalid_candidate_fails_before_running(self):
        with self.assertRaisesRegex(RuntimeError,'candidate library.*load'):
            self.cli_run(preflight=False)

    def test_live_rejects_swiftshader_worker(self):
        args=self.args+['--fp64-logits',str(self.root/'unused.npy')]
        with patch.object(sys,'argv',args), patch.object(live,'validate_library',return_value=self.lib,create=True), patch('subprocess.run',return_value=subprocess.CompletedProcess(args,0,'worker success',BANNER+SOFTWARE_WARNING)),contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaisesRegex(RuntimeError,'actual GPU'):
                live.main()

    def test_native_banner_count_and_software_warning(self):
        contract.require_physical_gpu(BANNER)
        contract.require_physical_gpu(BANNER * 2, expected_loads=2)
        for bad in ("", "driver says success", BANNER + SOFTWARE_WARNING):
            with self.assertRaisesRegex(RuntimeError, 'actual GPU'):
                contract.require_physical_gpu(bad)
        with self.assertRaisesRegex(RuntimeError, 'actual GPU'):
            contract.require_physical_gpu(BANNER, expected_loads=2)

    def test_library_abi_version_and_symbols(self):
        lib = Mock()
        lib.be_engine_v2_abi_version.return_value = 1
        with patch.object(contract.C, 'CDLL', return_value=lib):
            with self.assertRaisesRegex(RuntimeError, 'ABI version is not 2'):
                contract.validate_library(self.lib)
            lib.be_engine_v2_abi_version.return_value = 2
            self.assertEqual(contract.validate_library(self.lib), self.lib.resolve())
        with patch.object(contract.C, 'CDLL', return_value=object()):
            with self.assertRaisesRegex(RuntimeError, 'cannot load the required native ABI'):
                contract.validate_library(self.lib)


if __name__=='__main__':unittest.main()
