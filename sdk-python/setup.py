from pathlib import Path
from setuptools import Distribution, setup

_PKG_DIR = Path(__file__).resolve().parent
_BUNDLED_LIBS = list((_PKG_DIR / "_pocketrt_lib").glob("libpocketrt.*"))
_HAS_BUNDLED_NATIVE = any(p.suffix in (".dylib", ".so") for p in _BUNDLED_LIBS)


class _PocketRTDist(Distribution):
    def has_ext_modules(self) -> bool:
        return _HAS_BUNDLED_NATIVE


_CMDCLASS = {}
if _HAS_BUNDLED_NATIVE:
    try:
        from wheel.bdist_wheel import bdist_wheel as _bdist_wheel

        class _CTypesPlatformWheel(_bdist_wheel):
            def finalize_options(self) -> None:
                super().finalize_options()
                self.root_is_pure = False

            def get_tag(self):
                _py, _abi, plat = super().get_tag()
                return "py3", "none", plat

        _CMDCLASS["bdist_wheel"] = _CTypesPlatformWheel
    except ImportError:
        pass


setup(
    name="pocketrt",
    version="0.3.1",
    description="Zero-dependency Python ctypes SDK for PocketRT",
    license="MIT",
    python_requires=">=3.9",
    py_modules=["pocketrt"],
    packages=["_pocketrt_lib"],
    package_data={"_pocketrt_lib": ["libpocketrt.dylib", "libpocketrt.so", "*.dylib", "*.so"]},
    include_package_data=True,
    distclass=_PocketRTDist,
    cmdclass=_CMDCLASS,
)
