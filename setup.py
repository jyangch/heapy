from pathlib import Path

from setuptools import find_packages, setup

_info_ = {}
root = Path(__file__).resolve().parent
exec((root / 'heapy' / '__info__.py').read_text(encoding='utf-8'), _info_)


readme_path = root / 'README.md'
long_description = readme_path.read_text(encoding='utf-8')


setup(
    name='heapyx',
    version=_info_['__version__'],
    description='High-energy (X-ray and gamma-ray) astronomical data analysis tools',
    long_description=long_description,
    long_description_content_type='text/markdown',
    author='Jun Yang',
    author_email='jyang@smail.nju.edu.cn',
    url='https://github.com/jyangch/heapy',
    license='GPLv3',
    classifiers=[
        'Programming Language :: Python :: 3',
        'License :: OSI Approved :: GNU General Public License v3 (GPLv3)',
        'Operating System :: POSIX :: Linux',
        'Operating System :: MacOS',
        'Topic :: Scientific/Engineering :: Astronomy',
    ],
    python_requires='>=3.10',
    install_requires=[
        'numpy>=1.20.4',
        'scipy>=1.8.0',
        'astropy>=5.2.2',
        'matplotlib>=3.5.0',
        'tqdm>=4.64.1',
        'plotly>=5.22.0',
        'pybaselines>=1.1.0',
        'scikit-learn>=1.0',
        'healpy>=1.16',
        'cartopy>=0.21',
    ],
    packages=find_packages(exclude=['examples*', 'tests*']),
    include_package_data=True,
    package_data={
        'heapy': [
            'refs/mcilwain_l/*.npy',
            'refs/psf_model/*.cod',
            'refs/psf_model/*.dat',
            'refs/swift/grb_obsids.json',
        ],
        'heapy.region': [
            'ui/*.html',
            'ui/*.css',
            'ui/*.js',
        ],
    },
    entry_points={
        'console_scripts': [
            'heapy-region=heapy.region.__main__:main',
        ]
    },
    project_urls={'Source Code': 'https://github.com/jyangch/heapy'},
)
