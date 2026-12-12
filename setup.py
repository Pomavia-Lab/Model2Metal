"""为 pip 和 uvx 的独立安装生成只含公开指标与系统兼容性约束的硬件匹配索引。"""
import json
import shutil
import sys
from pathlib import Path

from setuptools import setup
from setuptools.command.build_py import build_py


class BuildWithCatalog(build_py):
    def run(self):
        super().run()
        repo_root = Path(__file__).resolve().parent
        if str(repo_root) not in sys.path:
            sys.path.insert(0, str(repo_root))
        from model2metal.registry import build_public_catalog
        from model2metal.runners import SCRIPTS

        records = build_public_catalog(repo_root)
        if not records:
            raise RuntimeError("构建缺少模型目录，无法生成公开索引。")
        target = Path(self.build_lib) / "model2metal" / "catalog.json"
        target.write_text(json.dumps(records, ensure_ascii=False, default=str), encoding="utf-8")
        # Only the whitelisted runner code belongs in the wheel, not the profile tree.
        for source, module in SCRIPTS.items():
            shutil.copyfile(repo_root / source, target.parent / "runners" / f"{module}.py")


setup(cmdclass={"build_py": BuildWithCatalog})
