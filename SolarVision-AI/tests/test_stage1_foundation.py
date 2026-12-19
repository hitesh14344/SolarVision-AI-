"""Stage 1 Foundation Tests: Project (.svai), LayerManager, TaskManager, MemoryManager, Config."""

from __future__ import annotations

import tempfile
import time
import unittest
from pathlib import Path

from application.configuration import AppConfig
from core.layer_manager import LayerManager
from core.memory_manager import MemoryManager
from core.project_manager import ProjectManager
from core.task_manager import TaskManager, TaskStatus


class TestStage1Foundation(unittest.TestCase):
    def test_project_save_open_autosave_and_recovery(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dummy_raster = root / "ortho.tif"
            dummy_raster.write_bytes(b"placeholder")

            lm = LayerManager()
            pm = ProjectManager(lm, config_dir=root / "cfg")
            svai_path = root / "site_a.svai"
            pm.new_project("Gujarat Solar Park", save_path=svai_path, crs_epsg="EPSG:4326")
            lyr = lm.add_layer("Thermal Ortho", "raster", str(dummy_raster), epsg_code="EPSG:4326", project_dir=root)
            pm.record_processing("raster_statistics", {"band": 1}, {"mean": 42.5})
            pm.save_project()

            # Autosave snapshot
            snap = pm.autosave()
            self.assertIsNotNone(snap)
            self.assertTrue(snap.exists())

            # Reopen project in fresh manager
            lm2 = LayerManager()
            pm2 = ProjectManager(lm2, config_dir=root / "cfg")
            res = pm2.open_project(svai_path)
            self.assertEqual(res["project_name"], "Gujarat Solar Park")
            self.assertEqual(res["layer_count"], 1)
            self.assertEqual(len(res["missing_layers"]), 0)
            self.assertEqual(len(pm2.get_processing_history()), 1)

            # Missing file recovery
            dummy_raster.unlink()
            lm3 = LayerManager()
            pm3 = ProjectManager(lm3, config_dir=root / "cfg")
            res3 = pm3.open_project(svai_path)
            self.assertEqual(res3["missing_layers"], ["Thermal Ortho"])
            repaired = root / "ortho_relocated.tif"
            repaired.write_bytes(b"restored")
            self.assertTrue(lm3.repair_layer_source(lyr.layer_id, str(repaired)))
            self.assertEqual(len(lm3.missing_layers()), 0)

    def test_task_manager_and_cancellation(self) -> None:
        tm = TaskManager(max_workers=2)
        try:
            def _fast(ctx):
                ctx.report_progress(50, "Halfway")
                return 42

            tid = tm.submit("Fast Job", _fast)
            rec = tm.wait(tid, timeout=5)
            self.assertIsNotNone(rec)
            self.assertEqual(rec.status, TaskStatus.COMPLETED)
            self.assertEqual(rec.result, 42)

            def _cancellable(ctx):
                for i in range(50):
                    if ctx.is_cancelled:
                        return None
                    time.sleep(0.01)
                return "done"

            cid = tm.submit("Slow Job", _cancellable)
            time.sleep(0.03)
            self.assertTrue(tm.cancel(cid))
            crec = tm.wait(cid, timeout=5)
            self.assertEqual(crec.status, TaskStatus.CANCELLED)
        finally:
            tm.shutdown(wait=True)

    def test_memory_and_config(self) -> None:
        mm = MemoryManager()
        prof = mm.get_hardware_profile()
        self.assertGreater(prof.total_ram_gb, 0)
        self.assertIn(prof.recommended_tile_size, (512, 640, 1024))

        with tempfile.TemporaryDirectory() as tmp:
            cfg_p = Path(tmp) / "cfg.json"
            cfg = AppConfig(default_colormap="inferno")
            cfg.save(cfg_p)
            loaded = AppConfig.load(cfg_p)
            self.assertEqual(loaded.default_colormap, "inferno")


if __name__ == "__main__":
    unittest.main()
