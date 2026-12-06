import shutil
from pathlib import Path

from setuptools import setup

import versioneer

RUNTIME_MEDIA = (
    Path("media/muspan_logo.png"),
    Path("media/templates/templates.json"),
    Path("media/templates/grass_puzzle.png"),
    Path("media/templates/maze_puzzle.png"),
    Path("media/templates/santa_farm.png"),
    Path("media/surveys/santa_farm/drone_photo_1.jpg"),
    Path("media/surveys/santa_farm/drone_photo_2.jpg"),
    Path("media/surveys/santa_farm/drone_photo_3.jpg"),
)

cmdclass = versioneer.get_cmdclass()
_VersioneerBuildPy = cmdclass["build_py"]


class BuildPyWithRuntimeMedia(_VersioneerBuildPy):
    """Place runtime media inside the installed package.

    The source tree intentionally keeps the media corpus outside ``wcmbot``;
    copying only the four app assets at build time makes wheels relocatable
    without bundling evaluation photos.
    """

    def run(self):
        super().run()
        package_root = Path(self.build_lib) / "wcmbot" / "_runtime"
        for source in RUNTIME_MEDIA:
            target = package_root / source
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)


cmdclass["build_py"] = BuildPyWithRuntimeMedia

setup(
    version=versioneer.get_version(),
    cmdclass=cmdclass,
)
