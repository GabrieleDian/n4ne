"""Builds the native code (native/Makefile: g++ with OpenMP) into the package. Everything else is in pyproject.toml."""
import subprocess
from pathlib import Path

from setuptools import setup
from setuptools.command.build_py import build_py
from setuptools.dist import Distribution


class Build(build_py):
    def run(self):
        super().run()
        if not self.editable_mode:
            out = Path(self.build_lib).resolve() / "n4ne" / "bin"
            subprocess.check_call(["make", "-C", "native", f"OUT={out}", "cpu"])
        else:
            subprocess.check_call(["make", "-C", "native", "cpu"])


class Binary(Distribution):                                             # the wheel is specific to the platform
    def has_ext_modules(self):
        return True


setup(cmdclass={"build_py": Build}, distclass=Binary)
