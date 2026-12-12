"""为 pip 和 uvx 的独立安装生成只含公开指标的硬件匹配索引。"""
import json
from pathlib import Path

from setuptools import setup
from setuptools.command.build_py import build_py


class BuildWithCatalog(build_py):
    def run(self):
        super().run()
        import yaml

        fields = {
            "profile_id", "chip", "ram_gb", "min_ram_gb", "disk_gb", "metrics", "mode",
            "recommended", "tier_recommended", "role_tag", "baseline", "verified_date",
            "verified_by", "contributor",
        }
        records = []
        for meta in sorted(Path("models").glob("*/*/meta.yaml")):
            profiles = []
            for path in sorted((meta.parent / "profiles").glob("*.yaml")):
                profile = yaml.safe_load(path.read_text(encoding="utf-8"))
                profiles.append({k: v for k, v in profile.items() if k in fields})
            records.append({
                "slug": meta.parent.name,
                "category": meta.parent.parent.name,
                "meta": yaml.safe_load(meta.read_text(encoding="utf-8")),
                "profiles": profiles,
            })
        if not records:
            raise RuntimeError("构建缺少模型目录，无法生成公开索引。")
        target = Path(self.build_lib) / "model2metal" / "catalog.json"
        target.write_text(json.dumps(records, ensure_ascii=False, default=str), encoding="utf-8")


setup(cmdclass={"build_py": BuildWithCatalog})
